"""Official task runner for the oracle-ceiling campaign of 2026-11-23.

Every non-oracle arm runs exactly the child source of
tools/agenticpay_family_extension_repro_20261123.py (same policy modules, cache,
optional seller guard with reset, unique result directories). The oracle arm
(config module "oracle") uses the same child source with two changes:
  - the policy module is framework.ap_oracle_rollout_20261123;
  - its hooks are installed after the seller guard and reset and before the trace
    wrapper captures the seller, so rollouts call the seller exactly as the live
    episode does (guard included) without writing to the trace.
"""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline
import agenticpay_family_extension_repro_20261123 as fxw

CLOSURE_IMPORT = 'from framework.ap_closure_control_20261121 import install\n'
ORACLE_IMPORT = 'from framework.ap_oracle_rollout_20261123 import install\n'
HOOKS = ('import agenticpay as _agenticpay_pkg\n'
         'from framework.ap_oracle_rollout_20261123 import install_hooks as install_oracle_hooks\n'
         'install_oracle_hooks(_agenticpay_pkg, _sa, _role)\n')


def child_source(original, config, guard):
    if config['module'] != 'oracle':
        return fxw.child_source(original, config, guard)
    s = fxw.child_source(original, dict(config, module='closure'), guard)
    assert s.count(CLOSURE_IMPORT) == 1
    s = s.replace(CLOSURE_IMPORT, ORACLE_IMPORT)
    assert s.count(fxw.SELLER_ANCHOR) == 1
    return s.replace(fxw.SELLER_ANCHOR, HOOKS+fxw.SELLER_ANCHOR)


def main():
    config = json.loads(Path(os.environ['AP_ADAPTIVE_CONFIG']).read_text())
    guard = {'on': True, 'off': False}[os.environ['AP_SELLER_GUARD']]
    if guard:
        assert os.environ.get('AP_SELLER_GUARD_LOG'), 'AP_SELLER_GUARD_LOG is required when the guard is on'
    original = baseline.child

    def child():
        return child_source(original(), config, guard)
    baseline.child = child
    baseline.main()


if __name__ == '__main__':
    main()
