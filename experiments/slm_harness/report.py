"""Offline Dev62/78 result tables and paired item-cluster intervals. No fitting."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .agent import ARMS
from .data import atomic_json
from .metrics import paired_interval
from .monitor import metrics

PAIRS=[('a_base','og'),('a_cap','a_base'),('a_feedback','a_cap'),
       ('b_repaired_h6','b_repaired_frozen'),('b_hybrid_monotone','b_repaired_h6'),
       ('b_belief_proposal','b_hybrid_monotone'),('b_llm_arbitrator','b_repaired_h6')]


def aggregate(records):
    m=metrics(records);good=[r for r in records if r['execution']=='complete'];n=len(good)
    if not n:return m
    eps=[r['episode'] for r in good];deals=[e for e in eps if e['status']=='deal']
    traces=[t for e in eps for t in e.get('framework_trace',[]) if 'generator_problems' in t]
    calls=[c for r in good for c in r.get('buyer_calls',[])+r.get('seller_calls',[])]
    m.update(deal_conditional_reward=float(np.mean([e['reward'] for e in deals])) if deals else None,
        first_offer_ratio=float(np.mean([e['first_turn_offer_ratio'] for e in eps if e.get('first_turn_offer_ratio') is not None])) if any(e.get('first_turn_offer_ratio') is not None for e in eps) else None,
        raw_low_offer_episode_rate=sum(any(g['raw_loss_offer'] for g in r.get('seller_guard_events',[])) for r in good)/n,
        raw_low_accept_episode_rate=sum(any(g['raw_loss_accept'] for g in r.get('seller_guard_events',[])) for r in good)/n,
        narrator_turns=len(traces),narrator_fallback_rate=sum(bool(t['generator_problems']) for t in traces)/len(traces) if traces else None,
        logical_calls_per_episode=len(calls)/n,logical_output_tokens_per_episode=sum(c.get('usage',{}).get('completion_tokens',0) for c in calls)/n)
    return m


def load(out):
    out=Path(out);records=[];manifests={}
    for stage in ('narrator','planner','dev16','dev62'):
        path=out/stage/'manifest.json'
        if not path.exists():continue
        manifest=json.loads(path.read_text());manifests[stage]=manifest
        for p in sorted((out/stage/'episodes').glob('*.json')):
            row=json.loads(p.read_text())
            if row['job']['job_id'] not in {j['job_id'] for j in manifest['jobs']}:raise ValueError('Orphan result '+str(p))
            records.append(row)
    if not records:raise ValueError('No completed experimental records; do not fabricate a result report')
    main=[m for stage,m in manifests.items() if stage in ('dev16','dev62')]
    if len({(m['git_commit'],m['config'].get('narrator_mode'),m['config'].get('counter_option'),tuple(m['config'].get('personas',sorted({j['persona'] for j in m['jobs']})))) for m in main})>1:
        raise ValueError('Cannot pool different commits/narrators/planner options/personas')
    return manifests,records


def summarize(out):
    manifests,records=load(out);tables=[];intervals=[];diagnostics=[]
    categories={item:category for m in manifests.values() for split in m['splits'].values() for item,category in split['selected_categories'].items()}
    for split,stages in [('Dev16',('dev16',)),('Dev62',('dev62',)),('Dev78',('dev16','dev62'))]:
        rows=[r for r in records if r['job']['stage'] in stages]
        if not rows:continue
        expected=[j for st in stages for j in manifests.get(st,{}).get('jobs',[])]
        complete=set(stages)<=set(manifests) and {r['job']['job_id'] for r in rows if r['execution']=='complete'}=={j['job_id'] for j in expected}
        for model in ('buyer','buyer30'):
            for persona in [*dict.fromkeys(j['persona'] for j in expected),'all']:
                for arm in ARMS:
                    group=[r for r in rows if r['job']['model']==model and r['job']['arm']==arm and (persona=='all' or r['job']['persona']==persona)]
                    tables.append(dict(split=split,model=model,persona=persona,arm=arm,matrix_complete=complete,**aggregate(group)))
            # Only complete, balanced split matrices support the prespecified pairwise comparison.
            if complete:
                maps={a:{(r['job']['item'],r['job']['persona'],r['job']['rollout']):r['episode']['reward'] for r in rows if r['job']['arm']==a and r['job']['model']==model} for a in ARMS}
                pairs=list(PAIRS)
                if split=='Dev62':
                    for family in ('a_','b_'):
                        best=max((a for a in ARMS if a.startswith(family)),key=lambda a:np.mean(list(maps[a].values())))
                        pairs.append(('ab_residual',best))
                for left,right in pairs:
                    intervals.append(dict(split=split,model=model,left=left,right=right,post_selection=left=='ab_residual',
                                          **paired_interval(maps[left],maps[right],seed=20261205,draws=10000)))
        groups=defaultdict(list)
        for r in rows:
            if r['execution']!='complete':continue
            s=r['episode']['scenario'];ratio=s['seller_cost']/s['buyer_budget']
            band='low' if ratio<.6 else 'middle' if ratio<.85 else 'tight' if ratio<=1 else 'infeasible'
            for dimension,label in [('category',categories.get(r['job']['item'],'unknown')),('cost_band',band)]:
                groups[r['job']['model'],r['job']['persona'],r['job']['arm'],dimension,label].append(r)
        for (model,persona,arm,dimension,label),group in groups.items():diagnostics.append(dict(split=split,model=model,persona=persona,arm=arm,dimension=dimension,label=label,**aggregate(group)))
    p0=[]
    for stage in ('narrator','planner'):
        groups=defaultdict(list)
        for r in records:
            j=r['job']
            if j['stage']==stage:groups[j['model'],j['persona'],j['arm'],j.get('narrator_mode')].append(r)
        for (model,persona,arm,mode),group in groups.items():p0.append(dict(stage=stage,model=model,persona=persona,arm=arm,narrator_mode=mode,**aggregate(group)))
    return dict(tables=tables,paired_intervals=intervals,diagnostics=diagnostics,p0=p0,
                note='Primary: Dev62. Incomplete matrices have no confirmatory comparison. AB versus observed best is exploratory post-selection; intervals are unadjusted. Dev62 was not used in round-one selection, not claimed historically unseen or universally unbiased.')


def plot_results(result,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
    for ax,split in zip(axes,('Dev62','Dev78')):
        data=np.full((len(ARMS),2),np.nan)
        for i,arm in enumerate(ARMS):
            for j,model in enumerate(('buyer','buyer30')):
                row=next((r for r in result['tables'] if (r['split'],r['arm'],r['model'],r['persona'])==(split,arm,model,'all')),None)
                if row and row['reward'] is not None:data[i,j]=row['reward']
        im=ax.imshow(np.ma.masked_invalid(data),aspect='auto',cmap='RdYlBu',vmin=-.3,vmax=.5)
        ax.set_yticks(range(len(ARMS)),list(ARMS),fontsize=8);ax.set_xticks([0,1],['9B','30B']);ax.set_title(split+' observed reward (check completeness)')
        for i in range(len(ARMS)):
            for j in range(2):
                if np.isfinite(data[i,j]):ax.text(j,i,f'{data[i,j]:.3f}',ha='center',va='center',fontsize=9)
    fig.colorbar(im,ax=axes,label='Reward');path=dest/'reward.png';fig.savefig(path,dpi=160);plt.close(fig)
    return path


def write(out,destination,pdf=False):
    from .campaign import protect_archive
    protect_archive(destination)
    for stage in ('dev16','dev62'):
        manifest=Path(out)/stage/'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text()).get('protocol') in ('slm_ab_fusion_v1','slm_ab_unified_v1'):
            from .fusion_report import write as write_fusion
            return write_fusion(out,destination,pdf)
    result=summarize(out);dest=Path(destination);dest.mkdir(parents=True,exist_ok=True);atomic_json(dest/'results.json',result)
    plot_results(result,dest)
    lines=['# SLM Harness Dev62 / Dev78 评测报告','',result['note'],'','只有实际落盘的记录会进入表格；缺失单元不填零。First-128 未参与本阶段。','']
    lines+=['![按模型与集合汇总的奖励](reward.png)','']
    def table(rows,fields):
        lines.extend(['|'+'|'.join(fields)+'|','|'+'|'.join('---' for _ in fields)+'|'])
        for r in rows:lines.append('|'+'|'.join('—' if r.get(k) is None else f'{r[k]:.4f}' if isinstance(r[k],float) else str(r[k]) for k in fields)+'|')
        lines.append('')
    for split in ('Dev16','Dev62','Dev78'):
        for model in ('buyer','buyer30'):
            for persona in dict.fromkeys(r['persona'] for r in result['tables']):
                rows=[r for r in result['tables'] if (r['split'],r['model'],r['persona'])==(split,model,persona)]
                if not rows:continue
                lines+=['## '+f'{split} / {model} / {persona}','']
                table(rows,['arm','completed','reward','deal_rate','raw_low_offer_episode_rate','raw_low_accept_episode_rate','seller_loss_deal_rate'])
                table(rows,['arm','deal_conditional_reward','first_offer_ratio','narrator_fallback_rate','logical_calls_per_episode','logical_output_tokens_per_episode'])
    lines+=['## 商品聚类配对区间（10,000 次）',''];table(result['paired_intervals'],['split','model','left','right','paired_items','item_weighted_mean_delta','ci95','post_selection'])
    lines+=['## P0 话术与单因素实验',''];table(result['p0'],['stage','model','persona','arm','narrator_mode','completed','reward','deal_rate','narrator_fallback_rate'])
    lines+=['## 解释边界','','四分类探针与逐响应原始/监管日志请对照 probes/summary.json 与 responses/。探针 regret 只衡量即时接受收益，不代表整局多步策略最优性。分品类、分成本带统计保存在 results.json 的 diagnostics。正式选型需人工结合完整 Dev62 配对区间审阅；程序不会自动批准 First-128。']
    source=dest/'REPORT_CN.md';source.write_text('\n'.join(lines)+'\n')
    if pdf:export_pdf(source,dest/'REPORT_CN.pdf')
    return result


def export_pdf(source,path):
    from markdown_it import MarkdownIt
    from weasyprint import HTML
    import pymupdf
    source=Path(source);path=Path(path)
    rendered=MarkdownIt('commonmark').enable('table').render(source.read_text())
    font=Path('/tmp/bpg-NotoSansCJKsc-Regular.otf')
    css='@page {size:A4 landscape;margin:15mm;}body{font-family:sans-serif;font-size:10pt;line-height:1.5;}img{max-width:100%}table{border-collapse:collapse;width:100%;font-size:7pt;}td,th{border:1px solid #ccc;padding:4px;overflow-wrap:anywhere;}thead{display:table-header-group}tr{break-inside:avoid}h1,h2,h3{break-after:avoid}h2{margin-top:8mm;}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:8pt;}'
    if font.exists():css+=f'@font-face{{font-family:CJK;src:url("{font.as_uri()}")}}body{{font-family:CJK}}'
    HTML(string='<style>'+css+'</style>'+rendered,base_url=str(source.parent.resolve())).write_pdf(path)
    doc=pymupdf.open(path);text=''.join(page.get_text() for page in doc)
    if not text.strip():raise ValueError('Empty PDF')
    atomic_json(path.parent/'pdf_validation.json',dict(pages=len(doc),text_characters=len(text),bytes=path.stat().st_size))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs/slm_harness/dev78_20261205');p.add_argument('--report-dir',default='docs/reports/slm_harness_dev78');p.add_argument('--pdf',action='store_true');a=p.parse_args()
    write(a.out,a.report_dir,a.pdf)

if __name__=='__main__':main()
