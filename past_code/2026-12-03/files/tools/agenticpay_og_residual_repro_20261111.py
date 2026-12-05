"""Isolated child-process adapter; requires AP_OG_RESIDUAL_CONFIG."""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline


def main():
    config = json.loads(Path(os.environ['AP_OG_RESIDUAL_CONFIG']).read_text())
    child = baseline.child
    def patched():
        s = child()
        anchor = 'import threading as _threading'
        assert s.count(anchor) == 1
        return s.replace(anchor, 'sys.path.insert(0, repo_root)\nfrom framework.ap_og_residual_20261111 import install\n'+f'install({config!r})\n'+anchor)
    baseline.child = patched
    baseline.main()


if __name__ == '__main__':
    main()
