"""Versioned wrapper for archived handshake refinements and fair OG control."""
import hashlib
import json
import os
from pathlib import Path
import sys
import agenticpay_baseline_repro as baseline

ROOT=Path(__file__).resolve().parents[1]


def main():
    variant=os.environ['AP_REFINEMENT_VARIANT']
    out=Path(sys.argv[sys.argv.index('--out')+1]);out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'framework/ap_refinement_20261104.py']
    for key in ['AP_RESEARCH_OPENING','AP_REFINEMENT_MODEL']:
        if os.environ.get(key):files+=sorted(Path(os.environ[key]).glob('*.json'))
    manifest=dict(version=variant,sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    p=out/'version_manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:p.write_text(json.dumps(manifest,indent=2))
    child=baseline.child
    def patched():
        s=child();anchor='import threading as _threading';assert s.count(anchor)==1
        return s.replace(anchor,f'sys.path.insert(0, repo_root)\nfrom framework.ap_refinement_20261104 import install\ninstall({variant!r})\n'+anchor)
    baseline.child=patched;baseline.main()


if __name__=='__main__':main()
