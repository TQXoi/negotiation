import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import run_ap_research_20261103 as run


def test_all_prespecified_arms_and_transfer_commands_are_constructible():
    for block in ['primary','single_buyer_multi_product','unseen_seller']:
        for arm in run.ARMS:
            j=run.job('validation',arm,202611039,block)
            argv=j['argv']
            assert j['expected']==14
            assert len(argv[argv.index('--tasks')+1].split(','))==14
            assert argv[argv.index('--seller-served-model')+1]==('Meta-Llama-3.1-8B-Instruct' if block=='unseen_seller' else 'Qwen3-14B')
            if not arm.startswith('og'):
                assert Path(j['env']['BPG_AP_DECISIONS']).parent==Path(j['out'])
