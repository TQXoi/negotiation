"""Versioned dispatch for the OG-anchored campaign; one arm per process."""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline


def main():
    config = json.loads(Path(os.environ['AP_OG_ANCHOR_CONFIG']).read_text())
    module = 'framework.ap_public_portfolio_20261110' if config['kind'] == 'public' else 'framework.ap_og_residual_20261111_r1'
    original = baseline.child
    def child():
        s = original()
        anchor = 'import threading as _threading'
        assert s.count(anchor) == 1
        return s.replace(anchor, 'sys.path.insert(0, repo_root)\nfrom '+module+' import install\n'+f'install({config!r})\n'+anchor)
    baseline.child = child
    baseline.main()


if __name__ == '__main__':
    main()
