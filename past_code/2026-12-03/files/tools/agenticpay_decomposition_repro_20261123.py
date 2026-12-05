"""Official task runner for the oracle-gap decomposition of 2026-11-23.

Non-decomposition arms (og, uniform_online) run exactly the child source of
tools/agenticpay_family_extension_repro_20261123.py. Decomposition arms (config module
"decomp") use the same child source with the policy module
framework.ap_decomposition_20261123 and the hooks of framework.ap_oracle_rollout_20261123
(they only record the live seller, so the true-minimum arms can read it). No file used by
runs/ap_oracle_ceiling_20261123/r2 is edited.
"""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline
import agenticpay_family_extension_repro_20261123 as fxw
import agenticpay_oracle_repro_20261123 as orw

DECOMP_IMPORT = 'from framework.ap_decomposition_20261123 import install\n'


def child_source(original, config, guard):
    if config['module'] != 'decomp':
        return fxw.child_source(original, config, guard)
    s = fxw.child_source(original, dict(config, module='closure'), guard)
    assert s.count(orw.CLOSURE_IMPORT) == 1
    s = s.replace(orw.CLOSURE_IMPORT, DECOMP_IMPORT)
    assert s.count(fxw.SELLER_ANCHOR) == 1
    return s.replace(fxw.SELLER_ANCHOR, orw.HOOKS+fxw.SELLER_ANCHOR)


def main():
    config = json.loads(Path(os.environ['AP_ADAPTIVE_CONFIG']).read_text())
    guard = {'on': True, 'off': False}[os.environ['AP_SELLER_GUARD']]
    original = baseline.child

    def child():
        return child_source(original(), config, guard)
    baseline.child = child
    baseline.main()


if __name__ == '__main__':
    main()
