"""C3 projection and residual swaps. Hooks last for exactly one model call."""
from contextlib import contextmanager, ExitStack

from experiments.phase3c import engine as e, boundary as c1
from experiments.phase3c.bubbles import design as d

torch = e.torch


@contextmanager
def install(jobs):
    seen = set()
    def before(ix, callback):
        def replace(module, args):
            assert ix not in seen and len(args) == 1
            seen.add(ix)
            return (callback(args[0]),)
        return replace

    def after(ix, callback):
        def replace(module, args, value):
            assert ix not in seen
            seen.add(ix)
            return callback(value)
        return replace

    with ExitStack() as stack:
        for i, (module, mode, action) in enumerate(jobs):
            if mode == "before":
                handle = module.register_forward_pre_hook(before(i, action))
            else:
                assert mode == "after"
                handle = module.register_forward_hook(after(i, action))
            stack.callback(handle.remove)
        yield
        assert seen == set(range(len(jobs)))


def group(arms, key):
    j = arms.index(key)*2
    return slice(j, j+2)


def exchange(a, name, x):
    y = x.clone()
    y[group(a, name), -1] = x[:2, -1].flip(0)
    return y


def scan_jobs(layer, spec):
    arms = spec["arms"]

    def patch(x):
        assert tuple(x.shape) == (74, 1, 4096)
        y = exchange(arms, "attention", x)
        y[group(arms, "self")] = x[:2]
        for j in range(32):
            h = slice(j*128, (j+1)*128)
            y[group(arms, "h"+str(j)), -1, h] = x[:2, -1, h].flip(0)
        return y

    return [(layer.self_attn.o_proj, "before", patch),
            (layer.mlp, "after", lambda x: exchange(arms, "mlp", x)),
            (layer, "after", lambda x: exchange(arms, "block", x))]


def lens_jobs(layers, snapshots):
    def collect(layer, name):
        def stamp(x):
            snapshots[layer, name] = x[:2, -1].clone()
            return x
        return stamp
    # input_layernorm sees the input residual. post_attention_layernorm sees
    # its actual rounded sum with attention. The block output adds the MLP.
    for i, block in enumerate(layers):
        yield block.input_layernorm, "before", collect(i, "in")
        yield block.post_attention_layernorm, "before", collect(i, "attn")
        yield block, "after", collect(i, "out")


def source_jobs(layers, spec, chosen):
    arms = spec["arms"]
    noun = spec["noun"]
    for i, layer in enumerate(layers):
        slot = i//4
        if spec["stage"] == "window":
            use = {"all", "only"+str(slot)} | {"omit"+str(j) for j in range(8) if j != slot}
        else:
            assert spec["stage"] == "transfer"
            use = {"all"}
            if slot == chosen["D"]:
                use.update(name for name in arms if name.startswith("D"))
            else:
                use.add("omit")

        def clamp(x, use=use):
            assert tuple(x.shape) == (len(arms)*2, spec["width"], 1024)
            src = x[:2, noun].clone()
            dst = src.flip(0)
            y = x.clone()
            for name in arms[1:]:
                # All noun sites are pinned, even outside the treated window.
                y[group(arms, name), noun] = dst if name in use else src
            return y

        yield layer.self_attn.k_proj, "after", clamp
        yield layer.self_attn.v_proj, "after", clamp
        if spec["stage"] == "transfer":
            heads = [(name, h) for name in ("H", "control", "H4", "control4")
                     for l, h in chosen[name] if l == i]
            if not heads:
                continue

            def intervene(x, heads=heads):
                assert tuple(x.shape) == (len(arms)*2, spec["width"], 4096)
                y = x.clone()
                for key, index in heads:
                    h = slice(index*128, (index+1)*128)
                    y[group(arms, key), -1, h] = x[:2, -1, h].flip(0)
                    y[group(arms, "D_keep_"+key), -1, h] = x[:2, -1, h]
                    y[group(arms, "self"), -1, h] = x[:2, -1, h]
                return y

            yield layer.self_attn.o_proj, "before", intervene


def input_jobs(layer, index, spec):
    """Use the original SDPA kernel for H, then restore all other head outputs.

    Q/K/V are copied before rotation, at the same positions. Other query heads
    in the GQA group can see changed K/V internally. Restore them before o_proj.
    This diagnostic must run without a cache, for the current logits only.
    """
    arms, position = spec["arms"], spec["spans"]
    h = slice(index*128, (index+1)*128)
    g = slice((index//4)*128, (index//4+1)*128)

    def inputs(which):
        def mix(x):
            assert x.size(0) == 40 and x.size(1) == len(position)
            y = x.clone()
            if which == "q":
                for name in ("q", "rebuild"):
                    y[group(arms, name), -1, h] = x[:2, -1, h].flip(0)
            else:
                for name in ("kv", which, "rebuild"):
                    y[group(arms, name), :, g] = x[:2, :, g].flip(0)
                for span in d.SPANS:
                    only = [j for j, p in enumerate(position) if p == span]
                    rest = [j for j, p in enumerate(position) if p != span]
                    assert only and rest
                    for mode, ids in (("only_", only), ("omit_", rest)):
                        y[group(arms, mode+span), ids, g] = x[:2, ids, g].flip(0)
            return y
        return mix

    def restore(x):
        assert x.size(-1) == 4096
        # The input residuals of the touched layer have not yet been edited.
        y = x[:2].repeat(len(arms), 1, 1)
        y[:, -1, h] = x[:, -1, h]
        y[group(arms, "self"), -1, h] = x[:2, -1, h]
        y[group(arms, "H"), -1, h] = x[:2, -1, h].flip(0)
        assert torch.equal(y[:2], x[:2])
        return y

    a = layer.self_attn
    return [(a.q_proj, "after", inputs("q")), (a.k_proj, "after", inputs("k")),
            (a.v_proj, "after", inputs("v")), (a.o_proj, "before", restore)]


def hooks(model, spec, chosen):
    layers = e.lab.get_decoder_layers(model)
    stage = spec["stage"]
    if stage == "payload":
        return e.install(layers, c1.Boundary(spec))
    if stage == "read":
        (i, h), = chosen["H"]
        return install(input_jobs(layers[i], h, spec))
    if stage == "story":
        return install([])
    return install(list(source_jobs(layers, spec, chosen)))
