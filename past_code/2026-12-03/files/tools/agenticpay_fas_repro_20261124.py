"""Official task runner for the floor-anchored seller (FAS, fitting level L1) online run of 2026-11-24.

og / uniform_online: exactly the child source of tools/agenticpay_family_extension_repro_20261123.py.
Arms with config module "fas": the same child source with the policy module
framework.ap_floor_anchored_seller_20261124 (no seller-recording hooks: no arm reads hidden information).
"""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline
import agenticpay_family_extension_repro_20261123 as fxw
import agenticpay_oracle_repro_20261123 as orw

FAS_IMPORT = 'from framework.ap_floor_anchored_seller_20261124 import install\n'


def child_source(original, config, guard):
    if config['module'] != 'fas':
        return fxw.child_source(original, config, guard)
    s = fxw.child_source(original, dict(config, module='closure'), guard)
    assert s.count(orw.CLOSURE_IMPORT) == 1
    return s.replace(orw.CLOSURE_IMPORT, FAS_IMPORT)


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
