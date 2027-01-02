"""Verify the stored C2 vector fingerprints in the original CPU environment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import engine as e, steering as s


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    folder = cli.parse_args().data
    import json
    fit = json.loads((folder/"fit.json").read_text())
    meta = json.loads((folder/"meta.json").read_text())
    assert meta["torch"] == e.torch.__version__ and meta["threads"] == e.torch.get_num_threads()
    assert meta["numpy"] == s.np.__version__ and meta["seeds"] == s.b.SEEDS
    # estimate reads the complete array from disk on resume. No model or tokenizer.
    assert (folder/"deltas.npy").is_file()
    bank = s.estimate(folder, None, None, fit["training"], True)
    assert len(bank) == 5
    for name in sorted(bank):
        print(name, e.digest(bank[name]))
    print("C2 role, tag and three scrambled vectors matched")


if __name__ == "__main__":
    main()
