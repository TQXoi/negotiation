"""Prepare/check the existing logged-in subscription route without copying credentials."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.slm_harness.data import atomic_json
from framework.bpg.frontier_smoke_20261128 import SubscriptionClient,MODEL,MAX_CALLS,object_schema


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    auth=Path.home()/'.codex/auth.json';data=json.loads(auth.read_text())
    if data.get('auth_mode')!='chatgpt' or not data.get('tokens'):raise RuntimeError('Current ChatGPT login is unavailable')
    ledger=ROOT/'runs/frontier_smoke_20261128';events=[json.loads(x) for x in (ledger/'calls.jsonl').read_text().splitlines() if x.strip()]
    used=sum(e['event']=='reserved' for e in events)
    proof=ROOT/'runs/model_setup_20261204/gpt_6_1_sol_status.json'
    if args.smoke and proof.exists() and json.loads(proof.read_text()).get('status')=='connectivity_verified':
        parser.error('A successful connectivity check is already recorded; refusing to spend another subscription call')
    report=dict(model=MODEL,transport='existing Codex CLI ChatGPT login',auth_mode='chatgpt',credential_copy=False,
                credential_source='Current local Codex account; secrets omitted',ledger=str(ledger/'calls.jsonl'),max_calls=MAX_CALLS,
                reserved_calls=used,remaining_calls=max(0,MAX_CALLS-used),context_bytes=12000,timeout_seconds=120,
                model_fallback=False,server_side_output_cap=False,automatic_retries=0,status='configured_not_probed',
                checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    if args.smoke:
        result=SubscriptionClient(ledger,timeout=120).one('model_setup_20261204:connectivity',
            'Connectivity check only. Return exactly {"status":"ready"}. Do not use tools or access any files.',
            object_schema({'status':{'type':'string','enum':['ready']}}))
        events=[json.loads(x) for x in (ledger/'calls.jsonl').read_text().splitlines() if x.strip()]
        used=sum(e['event']=='reserved' for e in events)
        report.update(status='connectivity_verified',result=result,reserved_calls=used,remaining_calls=max(0,MAX_CALLS-used))
        atomic_json(proof,report)
    else:
        # A read-only account check must not overwrite the earlier live proof.
        report['previous_connectivity_record']=str(proof) if proof.exists() else None
        atomic_json(proof.with_name('gpt_6_1_sol_account_check.json'),report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
