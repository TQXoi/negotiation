"""Opt-in online particle buyer, same audited environment/harness/generator."""
import hashlib
import json
from pathlib import Path
import sys
import agenticpay_baseline_repro as baseline

ROOT=Path(__file__).resolve().parents[1]


def main():
    out=Path(sys.argv[sys.argv.index('--out')+1]);out.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),ROOT/'framework/ap_online_particles_20261103.py',ROOT/'framework/ap_research_20261103.py']
    metadata={'variant':'online_particles','offline_fitted':False,'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    p=out/'online_manifest.json'
    if p.exists():assert json.loads(p.read_text())==metadata
    p.write_text(json.dumps(metadata,indent=2))
    original=baseline.child
    def child():
        s=original();anchor='import threading as _threading';assert s.count(anchor)==1
        return s.replace(anchor,'sys.path.insert(0, repo_root)\nfrom framework.ap_online_particles_20261103 import install\ninstall()\n'+anchor)
    baseline.child=child;baseline.main()


if __name__=='__main__':main()
