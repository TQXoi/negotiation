#!/usr/bin/env python
"""Run Simple_Env/eval.py with the threshold, concession and prompting-method baselines registered (2026-11-26).

Same arguments as Simple_Env/eval.py (and as tools/simple_threshold_eval_20261123.py); additionally accepts the buyer
variants ``icl_aif`` and ``procot`` (Simple_Env/buyer/prompt_method_baselines_20261126.py).  Environment, seller and
scoring are untouched.  Needs model servers (GPU): run only after the user has approved the run.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Simple_Env.buyer.bpg_threshold_20261123 import register  # noqa: E402
from Simple_Env.buyer.bpg_concession_20261124 import register as register_concession  # noqa: E402
from Simple_Env.buyer.prompt_method_baselines_20261126 import register as register_prompt_methods  # noqa: E402

register()
register_concession()
register_prompt_methods()

import Simple_Env.eval as simple_eval  # noqa: E402

if __name__ == '__main__':
    simple_eval.main()
