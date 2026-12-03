"""Official task runner for the family extension of 2026-11-23.

Identical to tools/agenticpay_seller_condition_repro_20261122.py (same buyer
policy modules, same response cache, same optional seller guard), plus one
addition when the guard is on: framework.ap_seller_guard_reset_20261123 clears
the guard's remembered ask whenever a seller is (re)initialized, because
only_multi_products/Task1 runs two negotiations with one seller object.

Requires the same environment variables as the 11/22 wrapper.
"""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline
import agenticpay_seller_condition_repro_20261122 as seller_condition

SELLER_ANCHOR = '_orig_seller = _sa.SellerAgent.respond'
# The official examples save to results/<family>/<buyer model>/batch_evaluation_<second>_<task>; two tracks
# running the same task in the same second wrote to ONE directory and read each other's summary (found in
# smoke of runs/ap_family_extension_20261123/r0). The process id makes the name unique among live processes.
STAMP = 'def strftime(self, fmt): return self.t.strftime(fmt) + "_" + stem'
UNIQUE_STAMP = 'def strftime(self, fmt): return self.t.strftime(fmt) + "_" + stem + "_pid" + str(os.getpid())'


def child_source(original, config, guard):
    s = seller_condition.child_source(original, config, guard)
    assert s.count(STAMP) == 1
    s = s.replace(STAMP, UNIQUE_STAMP)
    if guard:
        assert s.count(SELLER_ANCHOR) == 1
        s = s.replace(SELLER_ANCHOR, 'from framework.ap_seller_guard_reset_20261123 import install as install_guard_reset\n'
                                     'install_guard_reset(_sa)\n'+SELLER_ANCHOR)
    return s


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
