"""Versioned adapter for the public-only portfolio experiment."""
import json
import os
from pathlib import Path
import sys
import agenticpay_baseline_repro as baseline

def main():
    config=json.loads(Path(os.environ['AP_PUBLIC_CONFIG']).read_text())
    child=baseline.child
    def patched():
        s=child();anchor='import threading as _threading';assert s.count(anchor)==1
        return s.replace(anchor,'sys.path.insert(0, repo_root)\nfrom framework.ap_public_portfolio_20261110 import install\n'+f'install({config!r})\n'+anchor)
    baseline.child=patched
    baseline.main()

if __name__=='__main__':main()
