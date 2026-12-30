"""Post-scan diagnostics comparing probability readout and actual swaps at the final position."""
from collections import Counter


def summarize(scan):
    rows, counts = [], {}
    for point in "ASBG":
        records = [r for r in scan if r["spec"]["point"] == point]
        assert [x["spec"]["layer"] for x in records] == list(range(32))
        logits = records[0]["lens"]
        top = records[0]["replies"]
        target = records[0]["spec"]["target"]
        base = [x["top"] for x in top[:2]]
        fish, clock = Counter(), Counter()
        for i, record in enumerate(records):
            out = record["replies"]
            lens = logits[i+1]["scores"]
            assert logits[i+1]["layer"] == i
            first = Counter(x["top"] for x in out[10::2])
            second = Counter(x["top"] for x in out[11::2])
            fish.update(first)
            clock.update(second)
            reciprocal = sum([a["top"], b["top"]] == base[::-1] and base[0] != base[1]
                             for a, b in zip(out[10::2], out[11::2]))
            rows.append(dict(point=point, layer=i, target=target,
                             fish_lens_rank=lens[0]["rank"], clock_lens_rank=lens[1]["rank"],
                             fish_lens_probability=lens[0]["p"], clock_lens_probability=lens[1]["p"],
                             fish_lens_top=lens[0]["top"], clock_lens_top=lens[1]["top"],
                             heads_changing_fish=32-first[base[0]], heads_changing_clock=32-second[base[1]],
                             heads_both=reciprocal,
                             swapped_attention_fish=out[4]["top"], swapped_attention_clock=out[5]["top"],
                             swapped_mlp_fish=out[6]["top"], swapped_mlp_clock=out[7]["top"],
                             swapped_residual_fish=out[8]["top"], swapped_residual_clock=out[9]["top"],
                             swapped_residual_both=[out[8]["top"], out[9]["top"]] == base[::-1]
                                                   and base[0] != base[1]))
        block = rows[-32:]
        counts[point] = dict(fish_top=base[0], clock_top=base[1], head_exchange_fish=dict(fish),
                             head_exchange_clock=dict(clock), heads_both=sum(x["heads_both"] for x in block),
                             post_block_both=[x["layer"] for x in block if x["swapped_residual_both"]],
                             lens_first_top=next((x["layer"] for x in block if x["fish_lens_top"] == target), None))
    return rows, counts
