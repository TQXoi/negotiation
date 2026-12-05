"""Official task runner with the SimpleEnv-style seller (framework/ap_simpleenv_seller_20261124). NOT RUN YET.

Same as tools/agenticpay_family_extension_repro_20261123.py with the guard OFF (unique result
directories, same buyer policy modules and response cache), plus: the official SellerAgent's
prompt and protocol are replaced by the SimpleEnv seller before the runner wraps the seller
(so seller requests still go to the seller endpoint and are traced), and the environments end
a negotiation as FAILED when that seller quits.

Environment variables: those of the 11/22 wrapper (AP_ADAPTIVE_CONFIG, AP_RESPONSE_CACHE, ...),
AP_SELLER_GUARD must be "off", and
  AP_SIMPLEENV_SELLER  JSON: {"persona": neutral|begging|insulting|unyielding, "temperature": float,
                              "max_tokens": int, "accept_closes_deal": bool, "log": path}
A MODIFIED BENCHMARK: label results "AgenticPay tasks with the SimpleEnv seller (<persona>)".
"""
import json
import os
from pathlib import Path

import agenticpay_baseline_repro as baseline
import agenticpay_family_extension_repro_20261123 as family

SELLER_ANCHOR = '_orig_seller = _sa.SellerAgent.respond'


def child_source(original, config, seller):
    s = family.child_source(original, config, False)
    assert s.count(SELLER_ANCHOR) == 1
    return s.replace(SELLER_ANCHOR, 'from framework.ap_simpleenv_seller_20261124 import install as install_simpleenv_seller\n'
                                    f'install_simpleenv_seller(_sa, {seller!r})\n'+SELLER_ANCHOR)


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
