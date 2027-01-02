"""Independently check each donated and pinned element of both D4 panels on fake projections."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.phase3d.compact import masks as m, intervene as patch

torch = patch.torch


def main():
    torch.set_num_threads(1)
    torch.manual_seed(80412)
    edges = dict(mid4=(4, 16), mid8=(8, 16), band4=(4, 8), band8=(8, 12), band12=(12, 16),
                 from4=(4, 32), from8=(8, 32), from12=(12, 32), from16=(16, 32))
    for stage, arms in m.ARMS.items():
        spec = dict(start=2, end=32, width=34, arms=list(arms))
        edit = patch.Clamp(spec)
        raw = torch.randn(len(arms)*2, 34, 1024).half()
        src = raw.clone()
        for layer, side in patch.KEYS:
            out = edit.edit(layer, side, raw)
            assert torch.equal(raw, src)
            assert torch.equal(out[:, :2], raw[:, :2]) and torch.equal(out[:, 32:], raw[:, 32:])
            for k, arm in enumerate(arms):
                for i in range(2):
                    row = 2*k+i
                    target = raw[row, 2:32].clone()
                    if arm == "sham":
                        target = raw[i, 2:32]
                    elif arm == "both":
                        target = raw[1-i, 2:32]
                    elif arm != "base":
                        low, high = edges[arm]
                        target[0] = raw[1-i if low <= layer < high else i, 2]
                    assert torch.equal(target, out[row, 2:32]), (stage, layer, side, arm, i)
        log = edit.audit()
        assert len(log["natural"]) == 64
        assert log["applied"]["base"] == log["applied"]["sham"] == [[0, 0], [0, 0]]
        assert log["applied"]["mid8"][0][0] < log["applied"]["mid4"][0][0]
        print(stage, len(arms), "arms, 64 projections, both recipients independently matched")


if __name__ == "__main__":
    main()
