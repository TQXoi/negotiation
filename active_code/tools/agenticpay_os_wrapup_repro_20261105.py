"""Frozen OS v3 plus the same public context and confirmation adapter as OG."""
import hashlib
import json
from pathlib import Path
import sys
import agenticpay_baseline_repro as baseline

ROOT = Path(__file__).resolve().parents[1]


def main():
    assert sys.argv[sys.argv.index('--buyer-impl') + 1] == 'os_adapted'
    out = Path(sys.argv[sys.argv.index('--out') + 1]); out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), ROOT/'framework/ap_os_protocol_20261105.py',
             ROOT/'framework/ap_os_protocol_20261103.py', ROOT/'framework/ap_refinement_20261104.py',
             ROOT/'framework/ap_research_20261103.py']
    manifest = dict(version='os_v3_context_handshake',
                    changes=['concise candidate JSON', 'shared public context', 'shared exact-price confirmation'],
                    n=5, candidate_temperature=.7, candidate_max_tokens=1024,
                    evaluator_temperature=.2, evaluator_max_tokens=2200, evaluator_repairs=1,
                    sources={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path = out/'protocol_manifest.json'
    if path.exists(): assert json.loads(path.read_text()) == manifest
    else: path.write_text(json.dumps(manifest, indent=2))
    child = baseline.child

    def patched():
        source = child(); anchor = 'import threading as _threading'; assert source.count(anchor) == 1
        return source.replace(anchor, 'sys.path.insert(0, repo_root)\n'
                              'from framework.ap_os_protocol_20261105 import install as install_os\n'
                              'install_os()\n'
                              'from framework.ap_refinement_20261104 import install as install_adapter\n'
                              'install_adapter("og_handshake")\n' + anchor)
    baseline.child = patched
    baseline.main()


if __name__ == '__main__': main()
