"""Official task runner for the accept-rule fix of 2026-11-23.

og / uniform_online: exactly the child source of tools/agenticpay_family_extension_repro_20261123.py.
Arms with config module "acceptfix": the same child source with the policy module
framework.ap_accept_fix_20261123 and the seller-recording hooks of
framework.ap_oracle_rollout_20261123 (used only by the true-minimum arm).
"""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline
import agenticpay_family_extension_repro_20261123 as fxw
import agenticpay_oracle_repro_20261123 as orw

ACCEPTFIX_IMPORT = 'from framework.ap_accept_fix_20261123 import install\n'


def child_source(original, config, guard):
    if config['module'] != 'acceptfix':
        return fxw.child_source(original, config, guard)
    s = fxw.child_source(original, dict(config, module='closure'), guard)
    assert s.count(orw.CLOSURE_IMPORT) == 1 and s.count(fxw.SELLER_ANCHOR) == 1
    s = s.replace(orw.CLOSURE_IMPORT, ACCEPTFIX_IMPORT)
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
