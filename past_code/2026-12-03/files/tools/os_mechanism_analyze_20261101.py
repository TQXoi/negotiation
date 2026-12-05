"""Analyze matched-state experiment; one cluster per historical cost/run, not per branch."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from os_confirmatory_analyze_20261029 import paired,holm
ROOT=Path(__file__).resolve().parents[1]
CONTRASTS={
 'evaluator_on_os_pool':('os_bpg','os_os'),
 'generator_under_bpg':('grid_bpg','os_bpg'),
 'evaluator_on_union':('union_bpg','union_os'),
 'generator_under_os':('grid_os','os_os'),
 'evaluator_on_grid':('grid_bpg','grid_os'),
}
def analyze(root):
 m=json.loads((root/'manifest.json').read_text());contexts=json.loads((root/'contexts.json').read_text())
 bad=[];rows=[]
 for c in contexts:
    p=root/f"{c['id']}.json"
    if not p.exists():continue
    r=json.loads(p.read_text());rows.append(r)
    for action,outcome in r['outcomes'].items():
        if len(outcome['replicates'])!=2:bad.append(c['id']+':replicates')
        for rep in outcome['replicates']:
            if action.startswith('offer:'):
                x=int(action.split(':')[1]);path=[int(np.floor(x+(63-x)*.75*k/3+.5)) for k in range(4)]
                if [v['buyer_price'] for v in rep['trace']]!=path[:len(rep['trace'])]:bad.append(c['id']+':policy')
            if not np.isfinite(rep['reward']):bad.append(c['id']+':reward')
 mismatches=[k for k,v in m['source_sha256'].items() if hashlib.sha256((ROOT/k).read_bytes()).hexdigest()!=v]
 complete=len(rows)==len(contexts) and not bad and not mismatches
 comparisons={}
 for profile in ['pooled']+m['profiles']:
    subset=[r for r in rows if profile=='pooled' or r['profile']==profile]
    for name,(hi,lo) in CONTRASTS.items():
        clusters=sorted(set(r['cluster'] for r in subset))
        # During a partial run, only include a cluster if all its planned states are done.
        clusters=[k for k in clusters if len([r for r in subset if r['cluster']==k])==len([c for c in contexts if c['cluster']==k and (profile=='pooled' or c['profile']==profile)])]
        if not clusters:continue
        x=[np.mean([r['selections'][hi]['reward'] for r in subset if r['cluster']==k]) for k in clusters]
        y=[np.mean([r['selections'][lo]['reward'] for r in subset if r['cluster']==k]) for k in clusters]
        comparisons[profile+'/'+name]=paired(x,y)
 primary={k:v['p_two_sided'] for k,v in comparisons.items() if k in ['pooled/evaluator_on_os_pool','pooled/generator_under_bpg']}
 if complete and not m['smoke']:
    for k,p in holm(primary).items():comparisons[k]['holm_p']=p
 means={key:float(np.mean([r['selections'][key]['reward'] for r in rows])) for key in ['os_os','os_bpg','grid_os','grid_bpg','union_os','union_bpg']} if rows else {}
 parse_errors=sum(bool(v['parse_error']) for r in rows for v in r['evaluations']['os_traces'].values())
 actual_branches=sum(len(v['replicates']) for r in rows for k,v in r['outcomes'].items() if k.startswith('offer:'))
 result={'complete':complete,'smoke':m['smoke'],'completed_contexts':len(rows),'planned_contexts':len(contexts),'invalid':bad,'source_mismatches':mismatches,'means':means,'comparisons':comparisons,'os_parse_errors':parse_errors,'actual_offer_branches':actual_branches}
 (root/'analysis.json').write_text(json.dumps(result,indent=2))
 lines=['# OS / BPG 机制拆分：匹配状态实验结果',f"状态：{'全部完成' if complete else '未完成，不能作最终推断'}；{'独立冒烟测试，不并入正式统计' if m['smoke'] else '正式实验'}；{len(rows)}/{len(contexts)} 个状态。",'每个状态的候选生成一次，两种评估器共享；后续四次报价、措辞、终止规则与真实重放完全一致。历史来自已冻结的 OS/BPG 两类轨迹，分析按原始成本/run 聚类。','## 六种选择规则的真实平均收益','| 候选池 | 评估器 | 收益 |','|---|---|---:|']
 for k,v in means.items():g,e=k.split('_');lines.append(f'| {g} | {e} | {v:.3f} |')
 lines+=['## 配对比较','两项 pooled 主检验采用 Holm 校正；按卖家细分和 union 为次要探索分析。95% CI 是未作多重校正的聚类 bootstrap 区间。','| 对比 | 聚类数 | 差值 | 95% CI | p | 主检验 Holm p |','|---|---:|---:|---|---:|---|']
 for k,v in comparisons.items():lines.append(f"| {k} | {v['n_clusters']} | {v['delta']:+.3f} | [{v['lo']:.3f}, {v['hi']:.3f}] | {v['p_two_sided']:.4f} | {v.get('holm_p','—')} |")
 lines+=['## 检查与限制',f'冻结源文件不一致：{mismatches}；数据检查错误：{bad}；OS 评估格式失败：{parse_errors}；真实报价分支：{actual_branches}。','OS evaluator 是锁定买方后续策略后的机制测试变体，非原版 OS。grid 是等预算的结构化价格覆盖，非完整 BPG 搜索器。对两个模块的结论仅适用于这些固定策略和历史状态，不能将差值直接分解为之前完整系统提升的百分比。','BPG 沿用拟合响应模型，在路径评估中固定当前 seller counter 特征；真实卖家可能更新 counter。这是评估器近似误差，不能称真实环境精确积分。当前固定策略从不接受后续还价，故关闭 counter option。','两次真实重放不足以精确估计每个动作价值；不以有限重放的最大值作无偏 oracle。10 个成本/run 聚类，未显著不代表等效。实际语言统一、OS 动作作合法化投影，因此本实验不评估原始措辞的收益。']
 (root/'report_CN.md').write_text('\n\n'.join(lines[:3])+'\n\n'+'\n'.join(lines[3:])+'\n')
 print(json.dumps({k:result[k] for k in ['complete','smoke','completed_contexts','planned_contexts','os_parse_errors','actual_offer_branches']}))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(ROOT/'runs/os_mechanism_20261101/formal'));a=p.parse_args();analyze(Path(a.root))
