"""Freeze the reduced user-approved matrix, artifacts, and held-out-seller provenance. Does not launch jobs."""
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from fit_agenticpay_seller_model import load,fit
PAPER=Path('/work5/qixint/benchmarks/AgenticPay_paper_1a347cf')
OUT=ROOT/'configs/wrapup_focus_20261102'; RUN=ROOT/'runs/wrapup_focus_20261102'
PYTHON='/work5/qixint/miniconda3/envs/research/bin/python'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tasks(fam):return [str(p.relative_to(PAPER/'agenticpay/examples')) for p in sorted((PAPER/'agenticpay/examples'/fam).glob('Task*.py'))]
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 dirs=[ROOT/'runs/agenticpay_paper'/d/'traces' for d in ('native_14b_traced','bpg_v0_14b')]
 rows,mins=load([str(d) for d in dirs]);src=ROOT/'checkpoints/bpg/agenticpay_paper_v1'
 checks={}
 for p in sorted(src.glob('*.json')):
  saved=json.loads(p.read_text());g=saved.get('meta',{}).get('held_out_group')
  rebuilt=fit([r for r in rows if r['group']!=g],{k:v for k,v in mins.items() if v[1]!=g}) if g else fit(rows,mins)
  if g:rebuilt['meta']['held_out_group']=g
  checks[p.name]=rebuilt==saved
 assert all(checks.values()),checks
 model_logs={}
 for d in dirs:
  logs=list((d.parent/'logs').glob('*.log'))
  assert logs
  for p in logs:
   text=p.read_text()
   assert 'CustomLLM(model=Qwen3-14B)' in text,p
   model_logs[str(p)]=sha(p)
 frozen=OUT/'artifacts';frozen.mkdir(exist_ok=True)
 for p in src.glob('*.json'):
  q=frozen/p.name
  if q.exists():assert q.read_bytes()==p.read_bytes(),q
  else:shutil.copyfile(p,q)
 provenance={'source_trace_dirs':list(map(str,dirs)),'source_seller_model':'Qwen3-14B','exact_artifact_reconstruction':checks,'training_uses_hidden_minimum_labels':True,'heldout_seller':'Meta-Llama-3.1-8B-Instruct','heldout_seller_in_fitting_data':False,'evidence_scope':'Exact reconstruction from these source traces and their Qwen3-14B task logs; no claim about backbone pretraining data.','source_trace_sha256':{str(p):sha(p) for d in dirs for p in sorted(d.glob('*.jsonl'))},'source_model_log_sha256':model_logs}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 arms={'direct':{'impl':'native'},'os':{'impl':'os_adapted'},'og':{'impl':'og_adapted'},'bpg':{'impl':'bpg','env':{'BPG_AP_MODE':'full','BPG_AP_GEN':'llm','BPG_AP_ARTIFACTS':str(frozen)}},'fixed_cap':{'impl':'fixed_cap'}}
 models={'q14':('Qwen3-14B',8006),'q30':('Qwen3-30B-A3B-Instruct-2507-base',8017),'llama8':('Meta-Llama-3.1-8B-Instruct',8018)}
 mainarms=['direct','os','og','bpg'];small=['direct','os','bpg'];seed=[202611021,202611022,202611023];ts=tasks('only_multi_seller');pilot=[t for t in ts if Path(t).name.startswith(('Task1_','Task2_','Task3_','Task4_'))]
 specs=[('smoke',pilot,mainarms+['fixed_cap'],[202611020],'q14','q14','ready'),('primary',ts,mainarms,seed,'q14','q14','after_smoke'),('cap',ts,['fixed_cap'],seed,'q14','q14','after_smoke'),('unseen_seller',ts,small,seed,'q14','llama8','requires_second_service'),('buyer30b',ts,small,seed,'q30','q14','requires_second_service'),('seller30b',ts,small,seed,'q14','q30','requires_second_service'),('single_buyer_multi_product',tasks('multi_products_multi_seller'),mainarms,seed,'q14','q14','after_primary'),('multi_buyer_deferred',tasks('multi_buyer_multi_seller')+tasks('multi_buyer_multi_products_multi_seller'),mainarms,seed,'q14','q14','after_external_benchmark_review')]
 blocks=[];cmds=[]
 for name,ts,aa,seeds,buyer,seller,gate in specs:
  blocks.append({'id':name,'tasks':ts,'arms':aa,'seeds':seeds,'buyer':buyer,'seller':seller,'gate':gate,'episodes':len(ts)*len(aa)*len(seeds)})
  for s in seeds:
   for a in aa:
    out=RUN/name/a/str(s);env={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','AP_BASELINE_CAP':'0.615',**arms[a].get('env',{})}
    if a=='bpg':env['BPG_AP_DECISIONS']=str(out/'decisions.jsonl')
    argv=[PYTHON,str(ROOT/'tools/agenticpay_baseline_repro.py'),'--buyer-impl',arms[a]['impl'],'--served-model',models[buyer][0],'--endpoint',f'http://127.0.0.1:{models[buyer][1]}/v1/chat/completions','--seller-served-model',models[seller][0],'--seller-endpoint',f'http://127.0.0.1:{models[seller][1]}/v1/chat/completions','--tasks',','.join(ts),'--seed',str(s),'--workers','2','--n','5','--out',str(out)]
    cmds.append({'block':name,'arm':a,'seed':s,'env':env,'argv':argv,'out':str(out),'expected':len(ts)})
 sources=[ROOT/'tools/agenticpay_baseline_repro.py',ROOT/'tools/agenticpay_paper_repro.py',*sorted((ROOT/'framework/bpg').glob('*.py')),*sorted(frozen.glob('*.json')),*sorted((PAPER/'agenticpay').rglob('*.py'))]
 plan={'status':'frozen_before_smoke','bpg_mode':'full','bpg_reason':'Established per-thread BPG; no new-result-based selection. This study does not claim joint planning superiority.','direct':'Official native buyer prompt (not direct_safe).','arms':arms,'blocks':blocks,'sources':{str(p):sha(p) for p in sources},'unseen_seller_rules':['No held-out seller data for fitting, hyperparameter selection, prompt tuning, or checkpoint selection.','Reset per-task state; within-dialogue belief updates allowed; no cross-task fitting.','Infrastructure/protocol smoke only, do not use rewards to select settings.','Reuse Qwen14-trained artifacts for every seller and buyer backbone.','Report failed deals and negative results; transport errors are invalid and replayed.'],'next_external_benchmark':'ANL2025 audit before multi-buyer expansion; sequential multi-deal structured benchmark, not natural-language evidence','historical_seller30b':'Reuse as historical evidence; fresh matched Direct/OS/BPG needed because seeds and instrumentation changed.'}
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');(OUT/'commands.json').write_text(json.dumps(cmds,indent=2)+'\n')
 print(json.dumps({'blocks':[(b['id'],b['episodes']) for b in blocks],'artifact_reconstruction':checks,'commands':len(cmds)},indent=2))
if __name__=='__main__':main()
