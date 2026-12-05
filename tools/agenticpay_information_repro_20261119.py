"""Same official task runner and narrator; versioned matched BPG interventions."""
import json
import os
from pathlib import Path
import agenticpay_baseline_repro as baseline

def main():
    config=json.loads(Path(os.environ['AP_ADAPTIVE_CONFIG']).read_text())
    original=baseline.child
    def child():
        s=original();anchor='import threading as _threading';assert s.count(anchor)==1
        insert=('sys.path.insert(0, repo_root)\n'
                'from framework.ap_request_cache_20261111 import install as install_cache\n'
                'install_cache(os.environ["AP_RESPONSE_CACHE"])\n'
                'from framework.ap_information_ablation_20261119 import install\n'+f'install({config!r})\n')
        return s.replace(anchor,insert+anchor)
    baseline.child=child;baseline.main()

if __name__=='__main__':main()
