"""Audited baseline runner plus an isolated, explicitly hashed probe adapter."""
import hashlib
import json
import os
from pathlib import Path
import sys

import agenticpay_baseline_repro as baseline

ROOT = Path(__file__).resolve().parents[1]


def main():
    rounds = int(os.environ['AP_PROBE_ROUNDS'])
    assert rounds in (1, 2)
    assert sys.argv[sys.argv.index('--buyer-impl') + 1] == 'bpg'
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), ROOT / 'framework/ap_probe_adapter.py']
    metadata = {'probe_rounds': rounds,
                'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    manifest = out / 'adapter_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == metadata, 'Adapter changed; use new run directory'
    manifest.write_text(json.dumps(metadata, indent=2))
    old_child = baseline.child

    def child():
        text = old_child()
        anchor = 'if buyer_impl == "bpg":\n'
        assert text.count(anchor) == 1
        return text.replace(anchor, anchor +
                            '    from framework.ap_probe_adapter import install\n'
                            f'    install({rounds})\n')
    baseline.child = child
    baseline.main()


if __name__ == '__main__':
    main()
