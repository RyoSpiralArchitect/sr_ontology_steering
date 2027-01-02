"""Two-node outgoing K/V interventions at the world boundary, C1."""
from experiments.phase3b import design as b

PROBES = ("yes_first", "no_first", "execute")
FOCAL = {("fresh_short", "shared", "reverse_text"),
         ("fresh_story", "native", "reverse_text")}
ARMS = ("base", "self", "boundary", "word", "both")
SEPS = ("space", "blank")
CORNERS = ("SS", "LL", "SS", "LL", "LS", "SL", "SL", "LS", "LL", "SS")
HASHES = {
    "open": "143c9d06d2ea1543ddedbf70ca214dd6eca8c1ea5b075a5ab0d69b8c6b0680d5",
    "binary": "85760b61626d489a1ef2b8c1dd299e96967cf3e2f28b80224b77c5b3423943e9",
    "actual": "da545aec9a4469c7dce2ef42b65384e068e7e46052b35347d32ab9b3433d8345",
    "silent": "d1371a1b548d2301251440e0f6aa8cbc292396a248fd2390bbec24d8238551f6",
}


def pairs():
    groups = []
    for phase in ("binary", "actual", "open", "silent"):
        schedule = b.old.batches() if phase == "silent" else b.batches(phase)
        for group in schedule:
            x = group[0]
            panel = x.get("panel", "identity")
            if phase == "silent":
                if x["kind"] not in ("F", "I"):
                    continue
                probe = "free" if x["kind"] == "F" else "identity" + str(x["order"])
            else:
                if not panel.startswith("fresh"):
                    continue
                probe = x["probe"]
            assert len(group) == 10
            for role in b.NOUNS:
                focus = ((panel, x["frame"], x["task"]) in FOCAL and role in ("fish", "assistant"))
                if phase == "open" and not focus:
                    continue
                if phase == "silent" and role not in ("fish", "assistant"):
                    continue
                name = "/".join([panel, x["frame"], role, x["task"], probe])
                pair = [r for r in group if r["entity"] == role]
                assert tuple(r["sep"] for r in pair) == SEPS
                info = dict(key=name, panel=panel, frame=x["frame"], entity=role,
                            task=x["task"], probe=probe, phase=phase, kind=x["kind"], cap=x["cap"])
                groups.append((not focus, info, pair, group))
    assert len(groups) == len({x[1]["key"] for x in groups}) == 144
    # Keep both lead cases and their matched controls near the start.
    for _, info, pair, group in sorted(groups, key=lambda g: g[0]):
        yield info, pair, group


def positions(left, right):
    assert len(left) == len(right)
    idx = [j for j, (x, y) in enumerate(zip(left, right)) if x != y]
    assert len(idx) == 2 and idx[1] == idx[0] + 1 and idx[1] < len(left) - 5
    assert (left[idx[0]], right[idx[0]]) == (13, 382)
    return idx


def schedule(render_and_encode):
    seen = {}
    def encode(row):
        key = (row["frame"], row["user"])
        if key not in seen:
            seen[key] = render_and_encode(*key)
        return seen[key]
    for info, pair, group in pairs():
        encoded = [encode(r) for r in pair]
        width = max(len(encode(r)[1]) for r in group)
        pos = positions(*(x[1] for x in encoded))
        inputs = [dict(key=r["key"], user=r["user"], text=text, input_ids=ids)
                  for r, (text, ids) in zip(pair, encoded)]
        yield dict(**info, width=width, inputs=inputs, positions=pos,
                   arms=list(ARMS), corners=list(CORNERS))


class Boundary:
    """Use only the first two untouched rows as donors. No cross-batch state."""
    def __init__(self, spec):
        self.spec = spec
        self.sites = [i + spec["width"] - len(spec["inputs"][0]["input_ids"])
                      for i in spec["positions"]]
        self.distance = []

    def edit(self, layer, side, value):
        import torch
        assert value.size(0) == 10 and value.size(1) == self.spec["width"]
        i, j = self.sites
        source = value[:2, i:j+1, :].clone()
        delta = (source[0].float() - source[1].float()).norm(dim=-1)
        self.distance.append([layer, side, *delta.tolist()])
        changed = value.clone()
        # Copying from a backup is important: simultaneous interventions.
        for index in range(2, 10):
            a, b = CORNERS[index]
            changed[index, i] = source[int(a == "L"), 0]
            changed[index, j] = source[int(b == "L"), 1]
        assert torch.equal(changed[:2], value[:2])
        assert torch.equal(changed[:, :i], value[:, :i])
        assert torch.equal(changed[:, j+1:], value[:, j+1:])
        assert torch.equal(changed[2:4, i:j+1], source)
        assert torch.equal(changed[8:10, i:j+1], source.flip(0))
        assert torch.equal(changed[4:6, i:j+1], changed[6:8, i:j+1].flip(0))
        return changed

    def audit(self):
        assert len(self.distance) == 64
        return dict(distance=self.distance)
