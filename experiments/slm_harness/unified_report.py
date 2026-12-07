"""Stage-A results and explicitly historical item-cluster comparisons."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from .data import ROOT,atomic_json
from .report import load,aggregate
from .metrics import paired_interval
from .unified_audit import validate_config,BASELINE


def historical_groups(config,manifest):
    groups=defaultdict(list);provenance=[]
    for source,path,expected in [('fusion_v2',config['fusion_v2_archive'],BASELINE),
                                 ('dev78',config['archive'],'3741d8fe0b55e888eea05ef75e99bbd06e444b1c')]:
        folder=ROOT/path/'dev62';old=json.loads((folder/'manifest.json').read_text())
        if old['git_commit']!=expected:raise ValueError('Historical source revision mismatch')
        env='experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py'
        if old['source_hashes'][env]!=manifest['source_hashes'][env]:raise ValueError('Historical environment mismatch')
        if old['splits']['dev62']['selected_ids']!=manifest['splits']['dev62']['selected_ids']:raise ValueError('Historical item split mismatch')
        for field in ('campaign_seed','personas','max_turns','train_pool','legacy_pool','dev_fold','dev_fold_mod'):
            if config[field]!=old['config'][field]:raise ValueError('Historical comparison mismatch: '+field)
        if old['config']['models']['seller']!=config['models']['seller']:raise ValueError('Historical seller mismatch')
        for field in ('seller_temperature','top_p','max_tokens'):
            if old['config']['protocol_settings'][field]!=config['protocol_settings'][field]:raise ValueError('Historical sampling mismatch')
        for job in old['jobs']:
            if source=='dev78' and job['arm']!='direct':continue
            p=folder/'episodes'/f"{job['job_id']}.json";r=json.loads(p.read_text())
            if r['job']!=job or r['execution']!='complete' or r.get('campaign_stop_trigger'):raise ValueError('Failed historical result')
            groups[source+'/'+job['arm']+'/'+job['model']].append(r)
        provenance.append(dict(source=source,path=str(folder),git_commit=expected,
            manifest_sha256=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest(),historical=True))
    return groups,provenance


def summarize(out):
    manifests,records=load(out)
    if set(manifests)!={'dev62'}:raise ValueError('Stage A report requires only Dev62')
    manifest=manifests['dev62'];config=manifest['config'];validate_config(config)
    groups=defaultdict(list);tables=[]
    jobs={j['job_id']:j for j in manifest['jobs']}
    for r in records:
        j=r['job']
        if j!=jobs[j['job_id']] or r.get('git_commit')!=manifest['git_commit']:raise ValueError('Result revision/job mismatch')
        groups[j['arm']+'/'+j['model']].append(r)
    complete=len(records)==len(jobs)==2976 and all(r['execution']=='complete' and not r.get('campaign_stop_trigger') for r in records)
    def table_rows(groups,historical):
        rows=[]
        for key,rs in groups.items():
            for persona in ['all',*config['personas']]:
                selected=[r for r in rs if persona=='all' or r['job']['persona']==persona]
                traces=[t for r in selected for t in r['episode'].get('framework_trace',[])]
                calls=[c for r in selected for c in r.get('buyer_calls',[])]
                rows.append(dict(key=key,persona=persona,historical=historical,**aggregate(selected),
                    buyer_calls_per_episode=len(calls)/len(selected) if selected else None,
                    premature_ultimatums=sum(bool(t.get('premature_ultimatum')) for t in traces) if not historical else None,
                    buyer_tokens=sum(c.get('usage',{}).get('prompt_tokens',0)+c.get('usage',{}).get('completion_tokens',0) for c in calls)))
        return rows
    tables=table_rows(groups,False);history,provenance=historical_groups(config,manifest)
    historical_tables=table_rows(history,True);intervals=[]
    if complete:
        pairs=[('ab_unified_action/deterministic_buyer','fusion_v2/a_cap/deterministic_buyer'),
               ('ab_unified_action/deterministic_buyer','fusion_v2/ab_trust_action/deterministic_buyer'),
               ('ab_unified_action/deterministic_buyer','fusion_v2/b_online_v3/deterministic_buyer'),
               ('ab_unified_regex/deterministic_buyer','ab_unified_action/deterministic_buyer'),
               ('ab_unified_regex/deterministic_buyer','fusion_v2/ab_trust_num/deterministic_buyer')]
        for model in ('buyer','buyer30'):
            pairs += [('direct_guarded/'+model,'fusion_v2/direct_guarded/'+model),
                      ('direct_guarded/'+model,'dev78/direct/'+model),
                      ('ab_unified_read/'+model,'ab_unified_regex/deterministic_buyer'),
                      ('ab_unified_read/'+model,'fusion_v2/ab_slm_read/'+model),
                      ('ab_unified_read_gen/'+model,'ab_unified_read/'+model),
                      ('ab_unified_read_gen/'+model,'fusion_v2/ab_slm_full/'+model)]
        maps={k:{(r['job']['item'],r['job']['persona'],r['job']['rollout']):r['episode']['reward'] for r in rs} for k,rs in {**groups,**history}.items()}
        for left,right in pairs:
            if len(maps[left])!=372 or set(maps[left])!=set(maps[right]):raise ValueError('Unbalanced paired comparison')
            intervals.append(dict(left=left,right=right,historical=right in history,
                **paired_interval(maps[left],maps[right],seed=20261207,draws=10000)))
    return dict(protocol=config['protocol'],git_commit=manifest['git_commit'],matrix_complete=complete,
        expected=2976,new_records=len(records),tables=tables,historical_tables=historical_tables,
        paired_intervals=intervals,historical_provenance=provenance,
        note='开发集配对商品聚类 CI；10,000 次；未校正多重比较。历史数据不计入2976条新局。旧/新规划器和语言任务对比包含多个实现变化，非纯单因素因果证据。截断原样计入主指标并单列。')


def write(out,destination,pdf=False):
    from .campaign import protect_archive
    from .report import export_pdf
    protect_archive(destination);dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
    result=summarize(out);atomic_json(dest/'results.json',result)
    lines=['# Unified BPG 阶段 A 实验报告','',result['note'],'',
           f"完成矩阵：{result['matrix_complete']}；记录 {result['new_records']} / 2976；版本 `{result['git_commit']}`。",'']
    def table(rows,columns):
        lines.extend(['|'+'|'.join(columns)+'|','|'+'|'.join('---' for _ in columns)+'|'])
        for row in rows:lines.append('|'+'|'.join('—' if row.get(c) is None else f'{row[c]:.4f}' if isinstance(row[c],float) else str(row[c]) for c in columns)+'|')
        lines.append('')
    for title,key in [('本轮新对局','tables'),('只读历史参考（不计作新实验）','historical_tables')]:
        lines+=['## '+title,'']
        for persona in ['all',*dict.fromkeys(r['persona'] for r in result[key] if r['persona']!='all')]:
            lines+=['### '+persona,''];rows=[r for r in result[key] if r['persona']==persona]
            table(rows,['key','completed','reward','deal_rate','raw_low_offer_episode_rate','raw_low_accept_episode_rate','seller_loss_deal_rate'])
            if key=='tables':table(rows,['key','buyer_calls_per_episode','buyer_tokens','narrator_fallback_rate','premature_ultimatums','truncated','errors'])
    lines+=['## 商品聚类配对差异',''];table(result['paired_intervals'],['left','right','historical','paired_items','item_weighted_mean_delta','ci95'])
    lines+=['## 解读边界','','零外部成本先验不等于没有结构假设；效用锚、协议价格上限与响应模型仍然预设。本轮不包含 CaSiNo 或多卖家。最终卖家亏本率有监管器约束；须同时观察原始低价报/接率。自然表达早期最后通牒字段仅遥测，不作为回退或排除条件。First128 未获自动授权。']
    source=dest/'REPORT_CN.md';source.write_text('\n'.join(lines)+'\n')
    if pdf:export_pdf(source,dest/'REPORT_CN.pdf')
    return result
