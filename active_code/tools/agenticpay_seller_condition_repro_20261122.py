"""Official task runner with a chosen buyer policy and an optional constrained seller (2026-11-22).

One wrapper for the seller-condition campaign (tools/run_seller_condition_20261122.py).
It installs exactly what each earlier wrapper installed, chosen by the config's
`module` field, so every buyer arm runs the same code as in its original campaign:

  closure      framework.ap_closure_control_20261121   (tools/agenticpay_closure_control_repro_20261121.py)
  information  framework.ap_information_ablation_20261119 (tools/agenticpay_information_repro_20261119.py)
  repair       framework.ap_action_repair_20261120     (tools/agenticpay_action_repair_repro_20261120.py)

With AP_SELLER_GUARD=on, framework.ap_seller_guard_20261122 is installed on the
official seller inside the child process (track 1; a modified benchmark). With
AP_SELLER_GUARD=off nothing about the seller changes. The official files are
never edited.

Requires AP_ADAPTIVE_CONFIG, AP_RESPONSE_CACHE, BPG_AP_DECISIONS, AP_SELLER_GUARD
and, when the guard is on, AP_SELLER_GUARD_LOG.
"""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline

MODULES = dict(closure='framework.ap_closure_control_20261121', information='framework.ap_information_ablation_20261119',
               repair='framework.ap_action_repair_20261120')


def child_source(original, config, guard):
    s = original
    anchor = 'import threading as _threading'
    assert s.count(anchor) == 1
    policy = {k: v for k, v in config.items() if k != 'module'}
    insert = ('sys.path.insert(0, repo_root)\n'
              'from framework.ap_request_cache_20261111 import install as install_cache\n'
              'install_cache(os.environ["AP_RESPONSE_CACHE"])\n'
              f'from {MODULES[config["module"]]} import install\n'+f'install({policy!r})\n')
    s = s.replace(anchor, insert+anchor)
    if guard:
        seller_anchor = '_orig_seller = _sa.SellerAgent.respond'
        assert s.count(seller_anchor) == 1
        s = s.replace(seller_anchor, 'from framework.ap_seller_guard_20261122 import install as install_seller_guard\n'
                                     'install_seller_guard(_sa, cl, _role, os.environ["AP_SELLER_GUARD_LOG"])\n'+seller_anchor)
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
