"""Load an immutable version specification into the unchanged paper harness."""
import hashlib
import json
import os
from pathlib import Path
import sys
import agenticpay_baseline_repro as baseline

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = Path(os.environ['AP_ITERATIVE_CONFIG']).resolve()
    config = json.loads(spec.read_text())
    out = Path(sys.argv[sys.argv.index('--out')+1]); out.mkdir(parents=True, exist_ok=True)
    files = [spec, Path(__file__), ROOT/'framework/ap_iterative_20261109.py']
    manifest = dict(version=config['id'], config=config,
                    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    target = out/'version_manifest.json'
    if target.exists(): assert json.loads(target.read_text()) == manifest
    else: target.write_text(json.dumps(manifest, indent=2))
    child = baseline.child
    def patched():
        code = child(); anchor = 'import threading as _threading'; assert code.count(anchor) == 1
        return code.replace(anchor, 'sys.path.insert(0, repo_root)\n'
                            'from framework.ap_iterative_20261109 import install\n'
                            f'install({config!r})\n'+anchor)
    baseline.child = patched
    baseline.main()


if __name__ == '__main__': main()
