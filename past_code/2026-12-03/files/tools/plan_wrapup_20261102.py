"""Generate a reviewable experiment manifest and command list; NEVER starts experiments."""
import json,sys,hashlib,shlex
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PAPER=Path('/work5/qixint/benchmarks/AgenticPay_paper_1a347cf')
PY='/work5/qixint/miniconda3/envs/research/bin/python'
OUT=ROOT/'configs/wrapup_20261102'
ARMS={a:{'impl':a,'env':{}} for a in ['native','direct_safe','bon_eval','os_adapted','linear','boulware','fixed_cap','og_adapted']}
ARMS.update({k:{'impl':'bpg','env':{'BPG_AP_MODE':v,'BPG_AP_ARTIFACTS':'checkpoints/bpg/agenticpay_paper_v1'}} for k,v in [('bpg_pair','full'),('bpg_joint','joint')]})
CORE=list(ARMS);SHORT=['native','direct_safe','os_adapted','fixed_cap','bpg_pair','bpg_joint']
families=['only_multi_seller','multi_products_multi_seller','multi_buyer_multi_seller','multi_buyer_multi_products_multi_seller']
def tasks(fs):return [str(p.relative_to(PAPER/'agenticpay/examples')) for fam in fs for p in sorted((PAPER/'agenticpay/examples'/fam).glob('Task*.py'))]
pilot=[t for t in tasks(families[:1]) if Path(t).name.startswith(('Task1_','Task2_','Task3_','Task4_'))]
blocks=[{'id':'p0_smoke','tasks':pilot,'arms':CORE,'seeds':[202611020],'seller':'Qwen3-14B','endpoint':'http://127.0.0.1:8006/v1/chat/completions'},
 {'id':'p1_primary','tasks':tasks(families[:1]),'arms':CORE,'seeds':[202611021,202611022,202611023],'seller':'Qwen3-14B','endpoint':'http://127.0.0.1:8006/v1/chat/completions'},
 {'id':'p2_topology','tasks':tasks(families[1:]),'arms':SHORT,'seeds':[202611021,202611022,202611023],'seller':'Qwen3-14B','endpoint':'http://127.0.0.1:8006/v1/chat/completions'},
 {'id':'p3_seller30b','tasks':tasks(families[:1]),'arms':SHORT,'seeds':[202611021,202611022,202611023],'seller':'Qwen3-30B-A3B-Instruct-2507-base','endpoint':'http://127.0.0.1:8017/v1/chat/completions'}]
commands=[]
for b in blocks:
 b['planned_task_episodes']=len(b['tasks'])*len(b['arms'])*len(b['seeds'])
 for seed in b['seeds']:
  for arm in b['arms']:
   spec=ARMS[arm];env={'AP_BASELINE_CAP':'0.615',**spec['env']}
   args=[PY,str(ROOT/'tools/agenticpay_baseline_repro.py'),'--buyer-impl',spec['impl'],'--served-model','Qwen3-14B','--endpoint','http://127.0.0.1:8006/v1/chat/completions','--seller-served-model',b['seller'],'--seller-endpoint',b['endpoint'],'--tasks',','.join(b['tasks']),'--seed',str(seed),'--n','5','--workers','4','--out',str(ROOT/'runs/wrapup_20261102'/b['id']/arm/str(seed))]
   commands.append({'block':b['id'],'arm':arm,'seed':seed,'env':env,'argv':args,'command':shlex.join(['env',*[f'{k}={v}' for k,v in env.items()],*args])})
sources=[ROOT/'framework/bpg/agenticpay_baselines.py',ROOT/'tools/agenticpay_baseline_repro.py',ROOT/'tools/agenticpay_paper_repro.py']
m={'status':'planning_only_not_launched','buyer':'Qwen3-14B','endpoint_status':'placeholders_not_verified_running','arms':ARMS,'blocks':blocks,'task_episodes':sum(b['planned_task_episodes'] for b in blocks),'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
 'gates':['real-model smoke and latency measurement','common public-information audit against BPG','official multi-buyer metric audit; aggregate is not focal reward','freeze BPG and baseline parameters without test-driven selection','API errors and usage/timing instrumentation','narrator fidelity/fallback audit'],
 'extensions_not_ready':[{'id':'p4_unseen_seller_family','episodes':252,'blocked_by':'choose available non-Qwen backbone and endpoint'}, {'id':'p5_focal','episodes':504,'blocked_by':'implement focal-only paper runner and reward extractor'}, {'id':'p6_anl2025','blocked_by':'audit existing harness and implement frozen BPG adapter; structured protocol, not natural language'}]}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'plan.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
(OUT/'commands.json').write_text(json.dumps(commands,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'planned_blocks':[(b['id'],b['planned_task_episodes']) for b in blocks],'total':m['task_episodes'],'commands':len(commands),'launched':False}))
