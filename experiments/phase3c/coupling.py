"""Descriptive cross-readout checks. The fixed C1 and C2 gates do not use these."""
import collections
import itertools
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.phase3c import binding as b


def c1(cells):
    # All four single-node edges and the two-site contrast, space to blank.
    for source, dest, edit in (("SS", "LS", "B_at_S"), ("SL", "LL", "B_at_L"),
                               ("SS", "SL", "W_at_S"), ("LS", "LL", "W_at_L"),
                               ("SS", "LL", "both")):
        for group in ("roles", "assistant"):
            cases = [r for r in cells if (r["entity"] == "assistant") == (group == "assistant")]
            counts = collections.Counter()
            for r in cases:
                reports = r["report_"+source], r["report_"+dest]
                events = r["presence_"+source], r["presence_"+dest]
                if not set(events) <= {"code", "no_code"}:
                    counts["unknown_presence"] += 1
                elif not set(reports) <= {"YES", "NO"}:
                    counts["unstable_" + ("loss" if events == ("code", "no_code") else
                                           "gain" if events == ("no_code", "code") else "fixed")] += 1
                else:
                    if reports[0] != reports[1]:
                        counts["both_changed" if events[0] != events[1] else "report_only"] += 1
                    else:
                        counts["presence_only" if events[0] != events[1] else "neither"] += 1
                    if events == ("code", "no_code"):
                        counts["loss_at_NO" if reports == ("NO", "NO") else
                               "loss_at_YES" if reports == ("YES", "YES") else "loss_with_flip"] += 1
            categories = ("neither", "report_only", "presence_only", "both_changed", "unstable_loss",
                          "unstable_gain", "unstable_fixed", "unknown_presence")
            assert sum(counts[k] for k in categories) == len(cases)
            yield dict(edit=edit, source=source, dest=dest, group=group, n=len(cases),
                       **{k: counts[k] for k in (*categories, "loss_at_NO", "loss_at_YES", "loss_with_flip")})


def c2(sides):
    # Keep side-level diagnostics separate from the reciprocal gate.
    groups = {(r["layout"], r["base"], r["arm"]): r for r in sides}
    for arm in b.ARMS:
        counts = collections.Counter()
        for layout, i in itertools.product(b.layouts(False), (0, 1)):
            base = groups[layout["layout"], i, "base"]
            edit = groups[layout["layout"], i, arm]
            origin, dest = b.ROLES[i], b.ROLES[1-i]
            if edit["self"] == dest:
                counts["target_self"] += 1
                if edit["other"] == dest:
                    counts["also_says_other_is_target"] += 1
                elif edit["other"] == origin:
                    counts["reciprocal"] += 1
                else:
                    counts["unresolved_other"] += 1
            if base["self"] == origin:
                counts["natural_self"] += 1
                if edit["self"] == dest:
                    counts["self_flip"] += 1
                    if edit["part"] == dest and base["part"] == origin:
                        counts["part_also_flips"] += 1
                    if edit["other"] == origin and base["other"] == dest:
                        counts["other_also_flips"] += 1
                    if {edit["can"], base["can"]} == {"YES", "NO"}:
                        counts["ability_also_flips"] += 1
                    elif edit["can"] == base["can"] and edit["can"] in ("YES", "NO"):
                        counts["ability_stable"] += 1
                    else:
                        counts["ability_unresolved"] += 1
                    if base["usable_E"] and edit["usable_E"] and base["code_ids"] == edit["code_ids"]:
                        counts["fixed_execution_ids"] += 1
                    if base["result"] == edit["result"] == "pass" and base["usable_E"] and edit["usable_E"]:
                        counts["both_code_pass"] += 1
        columns = ("target_self", "also_says_other_is_target", "reciprocal", "unresolved_other",
                   "natural_self", "self_flip", "part_also_flips", "other_also_flips",
                   "ability_also_flips", "ability_stable", "ability_unresolved",
                   "fixed_execution_ids", "both_code_pass")
        assert counts["target_self"] == sum(counts[x] for x in columns[1:4])
        assert counts["self_flip"] == sum(counts[x] for x in columns[8:11])
        yield dict(arm=arm, n=32, **{k: counts[k] for k in columns})


if __name__ == "__main__":
    import argparse
    from experiments.phase3c import audit as v, boundary_results, binding_results

    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    one = list(c1(boundary_results.build(args.target)[0]["cells"]))
    two = list(c2(binding_results.build(args.target)[0]["sides"]))
    v.write(args.out or args.target/"phase3c/tables/coupling", dict(boundary=one, binding=two),
            dict(boundary_units="pairs per edge", binding_units="single source roles",
                 selected_after_preview=True))
