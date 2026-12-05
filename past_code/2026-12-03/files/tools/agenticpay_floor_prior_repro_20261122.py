"""Same official task runner, cache and narrator; installs the 2026-11-22 floor-prior policy.

Mirrors tools/agenticpay_closure_control_repro_20261121.py. Only the installed
policy differs. AP_ADAPTIVE_CONFIG points to a JSON config, for example

  {"id": "floor_scenario", "kind": "floor_prior", "base": "og", "margin": 0.15,
   "floor_table": {"only_multi_seller/Task13_s9_luxury_watch_negotiation": 0.7158, ...},
   "artifact_sha256": "<sha of runs/ap_floor_prior_20261122/fit_r0/prior.json>"}

  {"id": "rising_only", "kind": "base", "base": "rising"}      # option A, training-free
  {"id": "og", "kind": "base", "base": "og"}                   # matched OG

`floor_table` must come from tools/fit_floor_prior_20261122.py (tables.scenario
or tables.pooled), never from a task's own minimum. Requires AP_RESPONSE_CACHE
and BPG_AP_DECISIONS like the earlier wrappers; use a NEW output directory and
a NEW cache/audit path, never those of a completed campaign.

NOT RUN YET: no campaign has used this wrapper (2026-11-22).
"""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline


def main():
    config = json.loads(Path(os.environ['AP_ADAPTIVE_CONFIG']).read_text())
    original = baseline.child

    def child():
        s = original()
        anchor = 'import threading as _threading'
        assert s.count(anchor) == 1
        insert = ('sys.path.insert(0, repo_root)\n'
                  'from framework.ap_request_cache_20261111 import install as install_cache\n'
                  'install_cache(os.environ["AP_RESPONSE_CACHE"])\n'
                  'from framework.ap_floor_prior_20261122 import install\n'+f'install({config!r})\n')
        return s.replace(anchor, insert+anchor)
    baseline.child = child
    baseline.main()


if __name__ == '__main__':
    main()
