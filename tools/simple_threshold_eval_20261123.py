#!/usr/bin/env python
"""Run Simple_Env/eval.py with the threshold-belief BPG variants registered (2026-11-23).

Same arguments as Simple_Env/eval.py; additionally accepts buyer variants
``bpgT_dt`` and ``bpgT_dt_costfloor`` (Simple_Env/buyer/bpg_threshold_20261123.py).
The environment, seller and scoring are untouched.  Needs model servers (GPU): run only
after the user has approved the specific run.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Simple_Env.buyer.bpg_threshold_20261123 import register  # noqa: E402
from Simple_Env.buyer.bpg_concession_20261124 import register as register_concession  # noqa: E402

register()
register_concession()          # bpgCZ / bpgCF (2026-11-24)

import Simple_Env.eval as simple_eval  # noqa: E402

if __name__ == "__main__":
    simple_eval.main()
