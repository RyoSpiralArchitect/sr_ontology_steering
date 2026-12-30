"""Independent check of the C3 head selection and short-world gate."""
import json
import math
from pathlib import Path
import sys


def run(folder):
    raw = folder/"raw/c3"
    tables = folder/"tables/c3"
    summary = json.loads((tables/"summary.json").read_text())
    def records(key):
        for line in (raw/(key+".jsonl")).read_text().splitlines():
            yield json.loads(line)

    def difference(rows, arm):
        pair = [r for r in rows if r["arm"] == arm]
        # Check log odds independently from normalized probability where invertible.
        for r in pair:
            if 0 < r["p"] < 1-1e-6:
                delta = math.log(r["p"])-math.log1p(-r["p"])
                assert abs(delta-r["odds"]) < 1e-7
        return [r["odds"] for r in pair]

    def response(record, arm):
        own, other = difference(record["replies"], "base")
        new_own, new_other = difference(record["replies"], arm)
        return min(own-new_own, new_other-other), own-new_own+new_other-other

    scores = []
    for line in records("scan"):
        spec = line["spec"]
        if spec["point"] != "B":
            continue
        assert spec["prefix"] == "My reply would contain a series of"
        assert spec["target"] == 44783 and spec["inputs"][0]["input_ids"][-1] == 315
        for j in range(32):
            scores.append((*response(line, "h"+str(j)), -spec["layer"], -j))
    assert len(scores) == 1024
    chosen = [[-i, -j] for _, _, i, j in sorted(scores, reverse=True)[:4]]
    assert chosen == summary["chosen"]["H4"] and chosen[:1] == summary["chosen"]["H"]
    window, = [line for line in records("window") if line["spec"]["point"] == "B"]
    winner = max(range(8), key=lambda k: response(window, "only"+str(k)))
    assert winner == summary["chosen"]["D"]

    totals = {"B": 0, "W": 0}
    tested = {"B": 0, "W": 0}
    swapped = {"B": 0, "W": 0}
    for line in records("transfer"):
        s = line["spec"]
        point = s["point"]
        if point not in totals or s["key"] == "transfer/native/blank/reverse_text/B":
            continue
        rows = line["replies"]
        same = all(rows[i]["logit_sha"] == rows[j]["logit_sha"] and
                   rows[i]["output_ids"] == rows[j]["output_ids"] for i, j in
                   [(0, 2), (1, 3), (0, 5), (1, 4)])
        ordering = rows[0]["odds"] > rows[1]["odds"]
        reliable = (summary["primary"]["discovery_valid"] and same and
                    all(x["tied"] == 1 for x in rows if x["arm"] in ("base", "H", "control")))
        shift = response(line, "H")[0]
        tested[point] += 1
        totals[point] += int(reliable and ordering and shift >= .5 and shift > response(line, "control")[0])
        tokens = [x["output_ids"][0] == 44783 for x in rows if x["arm"] in ("base", "H")]
        swapped[point] += int(reliable and tokens == [True, False, False, True])
    assert tested == {"B": 7, "W": 8}
    for p in totals:
        primary = summary["primary"]["H_"+p]
        assert totals[p] == primary["passed"] and swapped[p] == primary["both_greedy"]
    assert summary["primary"]["passed"] == (min(totals.values()) >= 6)
    print("C3 recomputed", chosen[0], "directional pairs", totals, "greedy pairs", swapped)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]/"target/phase3c")
