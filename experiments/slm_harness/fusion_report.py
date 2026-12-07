"""Result-only AB fusion reporting; canonical deterministic arms occur once."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .agent import FUSION_ARMS,DETERMINISTIC_ARMS
from .data import ROOT,atomic_json
from .metrics import paired_interval


def summarize(out):
    from .report import load,aggregate
    from .fusion_audit import historical_record,archive_index,BASELINE
    manifests,records=load(out);tables=[];intervals=[];diagnostics=[]
    if any(m.get('protocol')!='slm_ab_fusion_v1' for m in manifests.values()):raise ValueError('Mixed result protocols')
    # Historical references are separate comparisons, never counted as new jobs.
    references=[]
    for stage,manifest in manifests.items():
        root=ROOT/manifest['config']['archive'];old,_=archive_index(str(root),stage)
        if set(old['splits'][stage]['selected_ids'])!=set(manifest['splits'][stage]['selected_ids']):raise ValueError('Historical split mismatch')
        for job in manifest['jobs']:
            arm=job['arm']
            if arm not in ('direct_guarded','b_online_v3'):continue
            old_arm='direct' if arm=='direct_guarded' else 'b_repaired_h6'
            model=job['model'] if arm=='direct_guarded' else 'buyer'
            r,_=historical_record(root,stage,old_arm,model,job['item'],job['persona'],job['rollout'])
            if arm=='b_online_v3':
                other,_=historical_record(root,stage,old_arm,'buyer30',job['item'],job['persona'],job['rollout'])
                if r['buyer_calls'] or other['buyer_calls'] or r['episode']['transcript']!=other['episode']['transcript']:
                    raise ValueError('Historical B is not a verified zero-call duplicate')
            r=dict(r,job=dict(r['job'],model=job['model']),historical_reference=True)
            references.append(r)
    for split,stages in [('Dev16',('dev16',)),('Dev62',('dev62',)),('Dev78',('dev16','dev62'))]:
        rows=[r for r in records if r['job']['stage'] in stages]
        if not rows:continue
        expected=[j for s in stages for j in manifests.get(s,{}).get('jobs',[])]
        complete=set(stages)<=set(manifests) and {r['job']['job_id'] for r in rows if r['execution']=='complete'}=={j['job_id'] for j in expected}
        groups=defaultdict(list)
        for r in rows:
            for persona in (r['job']['persona'],'all'):groups[r['job']['arm'],r['job']['model'],persona].append(r)
        for (arm,model,persona),group in sorted(groups.items()):
            stats=aggregate(group);n=stats['completed'];calls=[c for r in group for c in r.get('buyer_calls',[])]
            stats.update(buyer_calls_per_episode=len(calls)/n if n else None,
                physical_buyer_calls=sum(not c.get('cache_hit',False) for c in calls),
                physical_buyer_tokens=sum(c.get('usage',{}).get('prompt_tokens',0)+c.get('usage',{}).get('completion_tokens',0) for c in calls if not c.get('cache_hit',False)),
                reused_episodes=sum('reuse' in r for r in group))
            tables.append(dict(split=split,arm=arm,model=model,persona=persona,matrix_complete=complete,**stats))
        bands=defaultdict(list)
        for r in rows:
            if r['execution']!='complete':continue
            scenario=r['episode']['scenario'];ratio=scenario['seller_cost']/scenario['buyer_budget']
            band='C/B < 0.6' if ratio<.6 else '0.6 <= C/B < 0.85' if ratio<.85 else '0.85 <= C/B <= 1.0' if ratio<=1 else 'C/B > 1.0'
            bands[r['job']['arm'],r['job']['model'],r['job']['persona'],band].append(r)
        for (arm,model,persona,band),group in sorted(bands.items()):
            diagnostics.append(dict(split=split,arm=arm,model=model,persona=persona,cost_band=band,**aggregate(group)))
        if not complete:continue
        combined=rows+[r for r in references if r['job']['stage'] in stages]
        maps=defaultdict(dict)
        for r in combined:
            j=r['job'];maps[j['arm'],j['model']][j['item'],j['persona'],j['rollout']]=r['episode']['reward']
        pairs=[(('b_online_v3','deterministic_buyer'),('b_repaired_h6','deterministic_buyer'),'historical bundled repairs'),
               (('ab_trust_action','deterministic_buyer'),('a_cap','deterministic_buyer'),'action-only AB vs verified historical A-cap'),
               (('ab_trust_action','deterministic_buyer'),('b_online_v3','deterministic_buyer'),'bundled architecture contrast; B also uses regex'),
               (('ab_trust_num','deterministic_buyer'),('ab_trust_action','deterministic_buyer'),'regex price and stance increment')]
        for model in ('buyer','buyer30'):
            pairs += [((a,model),(b,'deterministic_buyer' if b in DETERMINISTIC_ARMS else model),label) for a,b,label in [
                ('direct_guarded','direct','historical Direct'),
                ('ab_slm_read','ab_trust_num','SLM reader replaces regex'),('ab_slm_read_prop','ab_slm_read','proposal increment'),
                ('ab_slm_full','ab_slm_read_prop','generator increment')]]
        for left,right,label in pairs:
            if not maps[left] or set(maps[left])!=set(maps[right]):raise ValueError('Unbalanced paired comparison')
            intervals.append(dict(split=split,left='/'.join(left),right='/'.join(right),comparison=label,
                **paired_interval(maps[left],maps[right],seed=20261206,draws=10000)))
    return dict(tables=tables,paired_intervals=intervals,diagnostics=diagnostics,historical_reference_commit=BASELINE,
        note='Dev62 主比较；Dev78 合并仅作探索。确定性臂只计一次。历史 Direct/B 对照不是本轮重跑；B-v3 包含多项修复，不能单独归因。AB-action vs B-v3 同时改变规划与有无 regex，不是单因素融合消融；AB-num vs AB-action 才隔离 regex 价格+立场。全部 CI 按商品聚类、10,000 次、未做多重比较校正。未完成矩阵不输出配对结论。')


def write(out,destination,pdf=False):
    from .report import export_pdf
    manifest=Path(out)/'dev62/manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()).get('protocol')=='slm_ab_unified_v1':
        from .unified_report import write as write_unified
        return write_unified(out,destination,pdf)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result=summarize(out);dest=Path(destination);dest.mkdir(parents=True,exist_ok=True);atomic_json(dest/'results.json',result)
    lines=['# AB-TrustRegion 开发集实验报告','',result['note'],'','此报告只展示实际落盘记录；不声称已证明通用性，也不自动选定 First128 方案。','']
    def table(rows,fields):
        lines.extend(['|'+'|'.join(fields)+'|','|'+'|'.join('---' for _ in fields)+'|'])
        for r in rows:lines.append('|'+'|'.join('—' if r.get(k) is None else f'{r[k]:.4f}' if isinstance(r[k],float) else str(r[k]) for k in fields)+'|')
        lines.append('')
    fig,axes=plt.subplots(1,2,figsize=(15,6),layout='constrained')
    for ax,split in zip(axes,('Dev62','Dev78')):
        data=[r for r in result['tables'] if r['split']==split and r['persona']=='all' and r.get('reward') is not None]
        ax.barh(range(len(data)),[r['reward'] for r in data]);ax.set_yticks(range(len(data)),[r['arm']+'/'+r['model'] for r in data],fontsize=7);ax.set_title(split+' observed reward');ax.set_xlabel('Reward (check matrix completeness)')
    fig.savefig(dest/'reward.png',dpi=160);plt.close(fig)
    lines+=['![已观测奖励](reward.png)','']
    for split in ('Dev16','Dev62','Dev78'):
        lines+=['## '+split,'']
        rows=[r for r in result['tables'] if r['split']==split]
        table(rows,['model','arm','persona','completed','matrix_complete','reward','deal_rate','deal_conditional_reward'])
        table(rows,['model','arm','persona','raw_low_offer_episode_rate','raw_low_accept_episode_rate','seller_loss_deal_rate','buyer_calls_per_episode','physical_buyer_tokens','input_tokens','output_tokens','reused_episodes'])
    lines+=['## 商品聚类配对区间',''];table(result['paired_intervals'],['split','left','right','comparison','paired_items','item_weighted_mean_delta','ci95'])
    lines+=['## 按真实成本分带（仅评估器可读）',''];table(result['diagnostics'],['split','model','arm','persona','cost_band','completed','reward','deal_rate','raw_low_offer_episode_rate','raw_low_accept_episode_rate','seller_loss_deal_rate'])
    lines+=['## 解释与准入','','原始低价报/接率的分母是完整对局：至少发生一次对应行为的对局占比；最终亏本成交率以成交数为分母。物理 token 仅计本轮 cache miss；复用 A-cap 的本轮物理成本为零，不能因此称卖家推理本来无成本。',
        '读语言的比较是 SLM 替换 regex；提议和表达分别增加调用预算，需同时看收益与成本。Dev62 已被反复观测，开发置信区间不能当作最终测试集性能保证。',
        '只有人工审阅完整 Dev62、配对区间与轨迹后，才能冻结一个主推 AB 和最小消融组进入 First128；本程序不自动作出该推荐。']
    source=dest/'REPORT_CN.md';source.write_text('\n'.join(lines)+'\n')
    if pdf:export_pdf(source,dest/'REPORT_CN.pdf')
    return result
