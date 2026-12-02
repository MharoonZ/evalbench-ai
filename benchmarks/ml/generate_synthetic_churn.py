"""Regenerate ``synthetic_churn.csv`` (original, synthetic data - no real customers).

    uv run python benchmarks/ml/generate_synthetic_churn.py [--check]

The generator lives in ``eval_engine.classical_ml.synthetic`` so the engine can fall back to it when the
CSV is not shipped; this script only writes its output next to itself. ``--check`` exits non-zero when
the checked-in file differs from what the generator produces.
"""

from __future__ import annotations

import sys
from pathlib import Path

from eval_engine.classical_ml.synthetic import synthetic_churn_csv

OUTPUT = Path(__file__).resolve().parent / "synthetic_churn.csv"


def main(argv: list[str]) -> int:
    text = synthetic_churn_csv()
    if "--check" in argv:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != text:
            print(f"{OUTPUT} is out of date; run this script without --check")
            return 1
        print(f"{OUTPUT} is up to date")
        return 0
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(text.splitlines()) - 1} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
