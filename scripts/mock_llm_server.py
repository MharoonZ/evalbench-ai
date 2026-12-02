#!/usr/bin/env python
"""Standalone launcher for the deterministic mock LLM server (a synthetic target, not a model).

    python scripts/mock_llm_server.py --port 18100 --ttft-ms 30 --per-token-delay-ms 5

Equivalent to ``python -m eval_engine.inference.mock_server``; see ``--help`` for all options.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_engine.inference.mock_server import main

if __name__ == "__main__":
    main()
