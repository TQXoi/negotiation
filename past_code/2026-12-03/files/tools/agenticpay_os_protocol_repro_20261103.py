"""Opt-in OS schema v2 runner; records source hashes and actual model prompts."""
import hashlib
import json
from pathlib import Path
import sys

import agenticpay_baseline_repro as baseline

ROOT = Path(__file__).resolve().parents[1]


def main():
    assert sys.argv[sys.argv.index('--buyer-impl') + 1] == 'os_adapted'
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), ROOT / 'framework/ap_os_protocol_20261103.py']
    metadata = dict(version='os_schema_v2', candidate_policy_changes=False,
                    decoding_budget_changes=False,
                    sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path = out / 'protocol_manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == metadata
    path.write_text(json.dumps(metadata, indent=2))
    child = baseline.child

    def patched_child():
        source = child()
        anchor = 'import threading as _threading'
        assert source.count(anchor) == 1
        return source.replace(anchor, 'sys.path.insert(0, repo_root)\n'
                              'from framework.ap_os_protocol_20261103 import install\n'
                              'install()\n' + anchor)
    baseline.child = patched_child
    baseline.main()


if __name__ == '__main__':
    main()
