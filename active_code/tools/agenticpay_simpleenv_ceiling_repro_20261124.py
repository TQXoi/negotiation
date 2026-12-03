"""Official task runner for the SimpleEnv-seller ceiling campaign (2026-11-24). A MODIFIED BENCHMARK.

Every arm runs the child source of tools/agenticpay_oracle_repro_20261123.py (non-oracle arms: the
family-extension child; oracle arm: oracle policy + oracle hooks) with the guard OFF, plus the
SimpleEnv-style seller (framework/ap_simpleenv_seller_20261124) installed

  * before the oracle hooks, so the hooks record the SimpleEnv respond function and every oracle
    rollout plays the same seller (same prompt, persona, checks and walk-away) as the live episode;
  * before the runner's trace wrapper captures SellerAgent.respond, so seller calls still go to the
    seller endpoint and are traced.

Environment variables: those of tools/agenticpay_oracle_repro_20261123.py with AP_SELLER_GUARD=off, plus
  AP_SIMPLEENV_SELLER  JSON {"persona", "temperature", "max_tokens", "accept_closes_deal", "log"}.
"""
import json
import os
from pathlib import Path

import agenticpay_baseline_repro as baseline
import agenticpay_oracle_repro_20261123 as oracle_wrapper

INSTALL = ('from framework.ap_simpleenv_seller_20261124 import install as install_simpleenv_seller\n'
           'install_simpleenv_seller(_sa, {seller!r})\n')


def child_source(original, config, seller):
    s = oracle_wrapper.child_source(original, config, False)
    anchor = oracle_wrapper.HOOKS if config['module'] == 'oracle' else oracle_wrapper.fxw.SELLER_ANCHOR
    assert s.count(anchor) == 1, anchor
    assert s.count(oracle_wrapper.fxw.SELLER_ANCHOR) == 1
    return s.replace(anchor, INSTALL.format(seller=seller)+anchor)


def main():
    config = json.loads(Path(os.environ['AP_ADAPTIVE_CONFIG']).read_text())
    if os.environ.get('AP_SELLER_GUARD', 'off') != 'off':
        raise SystemExit('the SimpleEnv seller has its own checks; run with AP_SELLER_GUARD=off')
    seller = json.loads(os.environ['AP_SIMPLEENV_SELLER'])
    assert seller.get('log'), 'AP_SIMPLEENV_SELLER needs a "log" path'
    original = baseline.child

    def child():
        return child_source(original(), config, seller)
    baseline.child = child
    baseline.main()


if __name__ == '__main__':
    main()
