"""Same audited harness, opt-in isolated research module."""
import hashlib
import json
import os
from pathlib import Path
import sys

import agenticpay_baseline_repro as baseline

ROOT = Path(__file__).resolve().parents[1]


def main():
    variant = os.environ['AP_RESEARCH_VARIANT']
    out = Path(sys.argv[sys.argv.index('--out') + 1]); out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT / 'framework/ap_research_20261103.py']
    opening = os.environ.get('AP_RESEARCH_OPENING')
    if opening:
        sources += sorted(Path(opening).glob('*.json'))
    metadata = {'variant': variant, 'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    p = out / 'research_manifest.json'
    if p.exists():
        assert json.loads(p.read_text()) == metadata, 'Research source changed; use new output path'
    p.write_text(json.dumps(metadata, indent=2))
    old_child = baseline.child
    def child():
        s = old_child()
        anchor = 'import threading as _threading'
        assert s.count(anchor) == 1
        install = ('install_og_context()' if variant == 'og_context' else f'install({variant!r})')
        return s.replace(anchor, f'sys.path.insert(0, repo_root)\nfrom framework.ap_research_20261103 import install, install_og_context\n{install}\n' + anchor)
    baseline.child = child
    baseline.main()


if __name__ == '__main__':
    main()
