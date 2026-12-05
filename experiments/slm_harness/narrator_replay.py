"""Read-only replay of archived narrator requests. Never constructs a model client."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from .core import Action
from .formal import FullState, extract_talk, validate_talk
from .data import atomic_json


def replay(archive):
    archive=Path(archive);contexts={};logical=Counter()
    for path in sorted((archive/'episodes').glob('*.json')):
        record=json.loads(path.read_text());ep=record.get('episode',{})
        scenario=ep.get('scenario',{})
        for call in record.get('buyer_calls',[]):
            if call.get('task')=='shared_narrator':
                logical[call['key']]+=1;contexts[call['key']]=scenario
    db=sqlite3.connect(f'file:{(archive/"requests.sqlite").resolve()}?mode=ro',uri=True)
    counts=defaultdict(Counter);unmapped=0;sample_failures=[]
    from Simple_Env.buyer.classical_baselines import _SENT,_QUOTED
    for key,body,response in db.execute("SELECT key,body,response FROM requests WHERE status='done'"):
        body=json.loads(body);prompt=body['messages'][0]['content']
        if '### Now your turn' not in prompt or 'Final Action:' not in prompt:continue
        scenario=contexts.get(key)
        if scenario is None:
            # Startup audit requests can be exact duplicates in content but different seeds.
            match=re.search(r'### Now your turn.*?codename: ([^|]+)',prompt,re.S)
            codename=match.group(1).strip() if match else None
            scenario=next((v for v in contexts.values() if v.get('codename',v['item_id'])==codename or v['item_id']==codename),None)
        if scenario is None:unmapped+=1;continue
        text=json.loads(response)['choices'][0]['message'].get('content') or ''
        action_match=re.findall(r'Final Action: "\[(BUY|DEAL|QUIT)\](?: \$([\d.]+))?',prompt)[-1]
        action=Action({'BUY':'offer','DEAL':'accept','QUIT':'walk'}[action_match[0]],float(action_match[1]) if action_match[1] else None)
        from .formal import scenario_from_row
        # Reconstruct public action prices from the exact prompt, not from any cost label.
        prices=[float(x) for x in re.findall(r'Action: (?:offer|accept) ([\d.]+)',prompt)]
        history=tuple(dict(price=x,role='seller',action='offer',round=1,talk='') for x in prices)
        s=FullState.from_simple(scenario_from_row(scenario),[],1,6)
        from dataclasses import replace
        s=replace(s,history=history)
        old=any(_SENT.search(line.strip()) and _SENT.search(line.strip()).group(1).strip() for line in text.strip().splitlines())
        old=old or len(text.strip().splitlines())==1 and bool(_QUOTED.match(text.strip()))
        talk=extract_talk(text);output,problems=validate_talk(talk,action,s)
        c=counts[body['model']];c['unique_requests']+=1;c['logical_uses']+=logical[key]
        c['old_parse_failures']+=not old;c['new_parse_failures']+=talk is None;c['fallbacks']+=bool(problems)
        for p in problems:c[p]+=1
        # Delivered text (including fallback) must satisfy the same invariant checker.
        c['delivered_validation_failures']+=bool(validate_talk(output,action,s)[1])
        if talk is None and len(sample_failures)<10:sample_failures.append(dict(key=key,model=body['model'],length=len(text)))
    db.close()
    result=dict(models={m:dict(c,new_parse_failure_rate=c['new_parse_failures']/c['unique_requests']) for m,c in counts.items()},
                unmapped_requests=unmapped,parse_failure_samples=sample_failures,gpu_calls=0,
                archive_manifest_sha256=hashlib.sha256((archive/'manifest.json').read_bytes()).hexdigest(),
                denominator='unique physical shared-narrator requests; logical uses reported separately',
                limitation='Guard invariants and adversarial tests, not a semantic proof of all possible natural-language leaks.')
    result['pass']=bool(counts) and unmapped==0 and all(c['new_parse_failures']/c['unique_requests']<.02 and c['delivered_validation_failures']==0 for c in counts.values())
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',default='runs/slm_harness/rlvr_20261204');p.add_argument('--out',required=True);a=p.parse_args()
    result=replay(a.archive);atomic_json(a.out,result);print(json.dumps(result,ensure_ascii=False,indent=2))
    if not result['pass']:raise SystemExit(1)

if __name__=='__main__':main()
