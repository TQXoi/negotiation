"""Cluster-level analysis and Chinese report. Never label partial runs as final."""
import json,itertools,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def paired(x,y):
 d=np.asarray(x,float)-np.asarray(y,float);n=len(d)
 if n==0:return None
 rng=np.random.default_rng(20261029)
 bs=d[rng.integers(0,n,size=(10000,n))].mean(axis=1)
 signs=np.array(list(itertools.product([-1,1],repeat=n))) if n<=16 else rng.choice([-1,1],(10000,n))
 p=float(np.mean(np.abs((signs*d).mean(axis=1))>=abs(d.mean())-1e-12))
 return {'delta':float(d.mean()),'lo':float(np.quantile(bs,.025)),'hi':float(np.quantile(bs,.975)),'p_two_sided':p,'n_clusters':n}
def holm(ps):
 order=sorted(ps,key=ps.get);out={};last=0
 for j,k in enumerate(order):last=max(last,min(1,(len(order)-j)*ps[k]));out[k]=last
 return out

def analyze(root,report):
 groups={};table=[];bad=[];episode_count=0;curves={}
 for folder in sorted(root.iterdir()):
  if not folder.is_dir() or folder.name.startswith('smoke'):continue
  config=folder/'config.json'
  if not config.exists():continue
  conf=json.loads(config.read_text())
  phase=conf.get('phase');profile=conf.get('profile')
  if phase not in ['replication','seller_shift']:continue
  for p in folder.glob('*.jsonl'):
   if p.name.endswith('.partial.jsonl') or p.name=='bpg_cache.jsonl':continue
   rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
   if not rows:continue
   if len(rows)!=20 or any(z.get('error') for z in rows) or sorted(z['episode'] for z in rows)!=list(range(1,21)):
    bad.append(str(p));continue
   row=rows[0];key=(phase,profile,row['arm'],row['setting']);run=row['run']
   if run in groups.setdefault(key,{}):raise ValueError('duplicate chain')
   rewards=np.array([z['focal_reward'] for z in rows]);episode_count+=20
   groups[key][run]={'reward':float(rewards.mean()),'early':float(rewards[:5].mean()),'late':float(rewards[-5:].mean()),'agreement':float(np.mean([z['agreement'] for z in rows])),'protocol_failures':sum(bool(z.get('policy_protocol_failure')) for z in rows),'calls':float(np.mean([z.get('focal_model_calls',0) for z in rows]))}
   curves.setdefault('|'.join(key),[]).append(rewards.tolist())
 for key,vals in groups.items():
  table.append(dict(zip(['phase','profile','arm','setting'],key))|{'n_clusters':len(vals),**{m:float(np.mean([v[m] for v in vals.values()])) for m in next(iter(vals.values()))}})
 comparisons={}
 for profile in ['q30_brainstorm','q30_fairness','q30_cunning','q4_brainstorm']:
  for setting in ['R','S']:
   k1=('seller_shift',profile,'bpg',setting);k0=('seller_shift',profile,'os',setting)
   common=sorted(set(groups.get(k1,{}))&set(groups.get(k0,{})))
   if common:comparisons[f'{profile}_{setting}_bpg-os']=paired([groups[k1][i]['reward'] for i in common],[groups[k0][i]['reward'] for i in common])
 for base in ['zero','direct']:
  k1=('replication','q30_brainstorm','os','R');k0=('replication','q30_brainstorm',base,'R')
  common=sorted(set(groups.get(k1,{}))&set(groups.get(k0,{})))
  if common:comparisons[f'replication_os-{base}']=paired([groups[k1][i]['reward'] for i in common],[groups[k0][i]['reward'] for i in common])
 for key,vals in groups.items():
  comparisons['|'.join(key)+'_late-early']=paired([v['late'] for v in vals.values()],[v['early'] for v in vals.values()])
 primary={k:v['p_two_sided'] for k,v in comparisons.items() if k.endswith('_R_bpg-os')}
 adj=holm(primary) if len(primary)==4 and all(comparisons[k]['n_clusters']==10 for k in primary) else {}
 for k,p in adj.items():comparisons[k]['holm_p']=p
 complete=episode_count==3800 and len(table)==19 and all(t['n_clusters']==10 for t in table) and not bad
 result={'complete':complete,'planned_episodes':3800,'completed_episodes':episode_count,'invalid_files':bad,'table':table,'comparisons':comparisons}
 (root/'analysis_reviewed_20261031.json').write_text(json.dumps(result,indent=2))
 lines=['# OS复现与跨卖家比较实验报告','状态：'+('正式计划全部完成。' if complete else f'实验尚未完成：有效完整序列共{episode_count}/3800局。以下只能作为进度，不作最终结论。'),'## 实验范围','10个独立20局序列检验本地OS复现；跨卖家比较固定BPG checkpoint，覆盖两个人设和一种模型规模变化。原论文Gemini对手没有在本实验复现，不能声称原论文数值完全复现。','## 分组结果','| 阶段 | 卖家 | 方法 | 设置 | 完整序列 | 平均收益 | 成交率 | 后5局减前5局 |','|---|---|---|---|---:|---:|---:|---:|']
 for t in table:lines.append(f"| {t['phase']} | {t['profile']} | {t['arm']} | {t['setting']} | {t['n_clusters']} | {t['reward']:.3f} | {t['agreement']:.3f} | {t['late']-t['early']:+.3f} |")
 lines+=['## 配对比较','按完整序列聚类，10000次bootstrap。不同成本、同一LLM仍不等于不同策略。','| 比较 | 序列数 | 平均差 | 95% CI | 双侧sign-flip p | Holm p |','|---|---:|---:|---|---:|---:|']
 for k,v in comparisons.items():
  if '_late-early' in k:continue
  lines.append(f"| {k} | {v['n_clusters']} | {v['delta']:+.3f} | [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['p_two_sided']:.4f} | {v.get('holm_p',float('nan')):.4f} |")
 if complete:
  v=comparisons['replication_os-zero'];w=comparisons['replication|q30_brainstorm|os|R_late-early']
  lines+=['## 对两个问题的回答',f"OS相对zero-shot的本地收益提升：{'通过预设判据' if v['lo']>1e-12 else '未通过预设判据'}。OS跨局进步：{'通过预设判据' if w['lo']>1e-12 else '未通过预设判据'}。两者不是同一结论。"]
  passed=[k for k in primary if comparisons[k]['delta']>0 and comparisons[k].get('holm_p',1)<.05]
  lines.append(f'跨卖家R设置：4个条件中{len(passed)}个通过方向为正且Holm校正显著的判据。'+('本矩阵内支持稳定优势。' if len(passed)==4 else '不能声称所有测试卖家上稳定优于OS。'))
 lines+=['## 复核与运行记录','本版仅修正统计报告的数值判定：95% CI 下界在 1e-12 内视为零，避免把 3.55e-16 的浮点误差称为显著正提升。原分析与冻结实验代码保持不变，bootstrap、种子、样本和预设统计标准未改变。OS 后5局减前5局为 +0.66，CI 约 [0, 1.40]，不支持严格正的跨局进步。','中断恢复后，30B 服务由 A100 TP=1 改为两张 A800 TP=2，4B 使用单独 A800；模型、提示、采样配置及 checkpoint 不变。此硬件变化可能影响浮点数与生成，不能宣称逐位复现；详见 resume_session_20261031.json。','R 保留跨局历史，S 每局重新创建 agent。本实验是不同卖家条件的单卖家谈判，不是同时面对多个卖家的市场实验。BPG 的 calls=0 为计数路径未覆盖，不能解释为零模型调用。','## 解释边界','BPG使用已有Arena训练数据拟合的模型；本轮未重新拟合。OS使用在线模拟，两者训练数据和在线计算成本不同。4B条件只检验同模型族规模变化。10个cluster统计功效有限，未显著不代表等效。','## 供导师讨论','若本地OS提升不稳定，优先核查prompt、模拟预算和协议，不把弱基线上的胜利作为主结论。若BPG仅在部分卖家胜出，明确其适用条件，并研究响应模型失配。候选覆盖与评估器的因果拆分不由本实验单独证明。','设计：2026-10-29_OS复现与跨卖家对比_预注册设计_CN.md。原始数据与代码哈希保存在runs/os_confirmatory_20261029。']
 report.write_text('\n\n'.join(lines[:4])+'\n\n'+'\n'.join(lines[4:])+'\n')
 if curves:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig,axes=plt.subplots(1,2,figsize=(11,4))
  for k,vs in curves.items():
   phase,prof,arm,setting=k.split('|')
   if phase=='replication':axes[0].plot(range(1,21),np.mean(vs,axis=0),label=arm)
  axes[0].set(title='Local OS replication',xlabel='Episode',ylabel='Buyer reward (ZUP)');axes[0].legend()
  ks=[k for k in comparisons if k.endswith('_R_bpg-os')]
  for i,k in enumerate(ks):
   v=comparisons[k];axes[1].errorbar(v['delta'],i,xerr=[[max(0,v['delta']-v['lo'])],[max(0,v['hi']-v['delta'])]],fmt='o')
  axes[1].set_yticks(range(len(ks)),[k.replace('_R_bpg-os','') for k in ks]);axes[1].axvline(0,color='gray');axes[1].set(title='Seller shift, repeated setting',xlabel='BPG minus OS (95% cluster CI)');fig.tight_layout();fig.savefig(root/'results_reviewed_20261031.png',dpi=180);plt.close(fig)
 print(json.dumps({'complete':complete,'completed':episode_count,'report':str(report)}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(ROOT/'runs/os_confirmatory_20261029'));p.add_argument('--report',default=str(ROOT/'docs/shared/2026-10-31_OS复现与跨卖家对比_复核报告_CN.md'));a=p.parse_args();analyze(Path(a.root),Path(a.report))
