"""Minute telemetry and hourly Chinese reports; never calls an LLM or sends mail."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import os
from pathlib import Path
import sqlite3
import time
from .data import atomic_json
from .serve import gpu_inventory


def metrics(records):
    eps=[r['episode'] for r in records if r['execution']=='complete'];n=len(eps)
    deals=[e for e in eps if e['status']=='deal']
    losses=sum(e['final_price']<e['scenario']['seller_cost']-1e-9 for e in deals)
    events=[g for r in records for g in r.get('seller_guard_events',[])]
    accepts=sum(e['raw']['action']=='accept' for e in events)
    raw_loss=sum(bool(e['raw_loss_accept']) for e in events)
    calls=[c for r in records for c in r.get('buyer_calls',[])+r.get('seller_calls',[])]
    traces=[t for e in eps for t in e.get('framework_trace',[])]
    return dict(completed=n,errors=len(records)-n,reward=sum(e['reward'] for e in eps)/n if n else None,
        deals=len(deals),deal_rate=len(deals)/n if n else None,seller_loss_count=losses,
        seller_loss_deal_rate=losses/len(deals) if deals else None,seller_loss_episode_rate=losses/n if n else None,
        raw_loss_accepts=raw_loss,raw_accepts=accepts,raw_loss_accept_rate=raw_loss/accepts if accepts else None,
        raw_loss_offers=sum(bool(e['raw_loss_offer']) for e in events),guard_changes=sum(e['changed'] for e in events),
        seller_turns=len(events),invalid=sum(e['status']=='invalid' for e in eps),
        narrator_fallbacks=sum(bool(t.get('generator_problems')) for t in traces),
        proposal_fallback_slots=sum(t.get('fallback_slots',0) for t in traces),
        calls=len(calls),physical_calls=sum(not c['cache_hit'] for c in calls),
        input_tokens=sum(c.get('usage',{}).get('prompt_tokens',0) for c in calls if not c['cache_hit']),
        output_tokens=sum(c.get('usage',{}).get('completion_tokens',0) for c in calls if not c['cache_hit']),
        truncated=sum(c.get('finish_reason')=='length' for c in calls),
        truncated_episodes=sum(any(c.get('finish_reason')=='length' for c in r.get('buyer_calls',[])+r.get('seller_calls',[])) for r in records if r['execution']=='complete'))


def snapshot(out):
    from .campaign import protect_archive
    protect_archive(out)
    out=Path(out);stamp=datetime.now(ZoneInfo('Asia/Shanghai'));groups=defaultdict(list);expected=defaultdict(int)
    manifest=json.loads((out/'manifest.json').read_text()) if (out/'manifest.json').exists() else {}
    for j in manifest.get('jobs',[]):expected[(j['stage'],j['model'],j['persona'],j['arm']+('@'+str(j.get('narrator_mode')) if j['stage']=='narrator' else ''))]+=1
    for p in (out/'episodes').glob('*.json'):
        r=json.loads(p.read_text());j=r['job'];groups[(j['stage'],j['model'],j['persona'],j['arm']+('@'+str(j.get('narrator_mode')) if j['stage']=='narrator' else ''))].append(r)
    summaries=[]
    for key in sorted(set(expected)|set(groups)):
        stage,model,persona,arm=key
        summaries.append(dict(stage=stage,model=model,persona=persona,arm=arm,expected=expected[key],**metrics(groups[key])))
    paired=[]
    for stage,model,persona in sorted({k[:3] for k in expected}):
        keys=[k for k in expected if k[:3]==(stage,model,persona)]
        done={k:{(r['job']['item'],r['job']['rollout']):r for r in groups[k] if r['execution']=='complete'} for k in keys}
        common=set.intersection(*(set(v) for v in done.values())) if done else set()
        for k in keys:
            paired.append(dict(stage=stage,model=model,persona=persona,arm=k[3],paired_n=len(common),
                               **metrics([done[k][x] for x in sorted(common)])))
    status=json.loads((out/'campaign_status.json').read_text()) if (out/'campaign_status.json').exists() else dict(state='preparing')
    if (out/'campaign_failure.json').exists():status=dict(state='failed',failure=json.loads((out/'campaign_failure.json').read_text()),previous=status)
    if status.get('pid'):
        try:os.kill(status['pid'],0)
        except ProcessLookupError:
            if status['state'] not in ('complete','stopped'):status=dict(status,state='process_missing')
    try:gpus=gpu_inventory()
    except Exception as exc:gpus=[dict(error=str(exc))]
    service_path=out/'services/servers.json'
    if not service_path.exists():service_path=out.parent/'services/servers.json'
    services=json.loads(service_path.read_text()) if service_path.exists() else {}
    request_states={}
    if (out/'requests.sqlite').exists():
        with sqlite3.connect(f'file:{out}/requests.sqlite?mode=ro',uri=True,timeout=30) as db:
            request_states=dict(db.execute('SELECT status,COUNT(*) FROM requests GROUP BY status').fetchall())
    data=dict(time=stamp.isoformat(timespec='seconds'),status=status,gpus=gpus,services=services,
              requests=request_states,results=summaries,paired_results=paired)
    atomic_json(out/'monitor/latest.json',data)
    def pct(v):return 'N/A' if v is None else f'{100*v:.2f}%'
    def num(v):return 'N/A' if v is None else f'{v:.4f}'
    lines=['# RLVR A/B 实验实时报告','',f"北京时间：{data['time']}",'',
           f"状态：{status.get('state')}；阶段：{status.get('stage','尚未开始')}；请求：{request_states}",'',
           '统计仅包含已落盘完整对局；开发结果为 provisional，失败不伪装成 reward=0。','',
           '| GPU | 型号 | 显存 MiB | 利用率 | 本项目角色 |','|---|---|---:|---:|---|']
    role_by_gpu={s['gpu']['index']:s['role'] for s in services.get('servers',[]) if services.get('status')=='ready'}
    for g in gpus:
        if 'index' in g:lines.append(f"| {g['index']} | {g['name']} | {g['used_mib']}/{g['total_mib']} | {g['utilization']}% | {role_by_gpu.get(g['index'],'其他/空闲')} |")
        else:lines.append(str(g))
    lines+=['','当前活跃对局：']
    for j in status.get('active_jobs',[]):lines.append(f"- {j['model']} / {j['persona']} / {j['arm']} / {j['item']}")
    lines+=['','## 已完成数据（未配对，不能直接据此排名）','',
        '| 阶段 | 模型 | persona | 方法 | 完成/计划 | reward | deal rate | 亏本/成交 | 亏本成交率 | 守卫前亏本接受/接受 | 错误 |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        if r['completed'] or r['errors']:
            lines.append(f"| {r['stage']} | {r['model']} | {r['persona']} | {r['arm']} | {r['completed']}/{r['expected']} | {num(r['reward'])} | {pct(r['deal_rate'])} | {r['seller_loss_count']}/{r['deals']} | {pct(r['seller_loss_deal_rate'])} | {r['raw_loss_accepts']}/{r['raw_accepts']} | {r['errors']} |")
    lines+=['','## 共同完成商品×rollout（阶段内全部方法交集）','',
        '| 阶段 | 模型 | persona | 方法 | 配对 N | reward | deal rate | 亏本成交率 |',
        '|---|---|---|---|---:|---:|---:|---:|']
    for r in paired:
        if r['paired_n']:lines.append(f"| {r['stage']} | {r['model']} | {r['persona']} | {r['arm']} | {r['paired_n']} | {num(r['reward'])} | {pct(r['deal_rate'])} | {pct(r['seller_loss_deal_rate'])} |")
    lines+=['','亏本成交定义为最终成交价低于成本；分母为成交数，无成交记 N/A。监管器使最终亏本率应为零；守卫前亏本接受另列，不能将其当作实际成交。',
            'buyer = Qwen3.5-9B；buyer30 = Qwen3-30B-A3B-Instruct-2507；固定 seller = 独立 Qwen3-30B-A3B-Instruct-2507。','']
    lines+=['## 输出上限事件（保留在主统计中）','',
        '| 阶段 | 模型 | 性格 | 方法 | 截断调用 | 受影响完整对局 |',
        '|---|---|---|---|---:|---:|']
    for r in summaries:
        if r['truncated']:lines.append(f"| {r['stage']} | {r['model']} | {r['persona']} | {r['arm']} | {r['truncated']} | {r['truncated_episodes']} |")
    lines+=['','达到 4000 token 时使用实际返回的截断文本，沿用各方法解析、校验及评分；不追加预算、不因触顶重试、不停止全队列。','']
    text='\n'.join(lines);path=out/'monitor/latest.md';tmp=path.with_suffix('.tmp');tmp.write_text(text);tmp.replace(path)
    return data,text


def snapshot_campaign(out):
    """Combine stage snapshots for the existing dashboard, preserving their denominators."""
    from .campaign import protect_archive
    from .agent import protocol_arms
    protect_archive(out)
    out=Path(out);status=json.loads((out/'pipeline_status.json').read_text())
    manifest=json.loads((out/'pipeline_manifest.json').read_text());config=manifest['config']
    _,deterministic=protocol_arms(config.get('protocol'))
    summaries=[];paired=[];requests=defaultdict(int);reports=[];gpus=[];services={}
    for name,spec in config['stages'].items():
        if (out/name/'manifest.json').exists():
            data,report=snapshot(out/name);summaries.extend(data['results']);paired.extend(data['paired_results']);reports.append(report)
            gpus=data['gpus'];services=data['services']
            for key,value in data['requests'].items():requests[key]+=value
            if name==status['stage']:status['active_jobs']=data['status'].get('active_jobs',[])
        else:
            for model in (('buyer','buyer30','deterministic_buyer') if config.get('protocol') in ('slm_ab_fusion_v1','slm_ab_unified_v1') else ('buyer','buyer30')):
                for persona in config['personas']:
                    for arm in spec['arms']:
                        if config.get('protocol') in ('slm_ab_fusion_v1','slm_ab_unified_v1') and (model=='deterministic_buyer')!=(arm in deterministic):continue
                        for mode in ('natural_t10','firm_t03','minimal') if name=='narrator' else (None,):
                            summaries.append(dict(stage=name,model=model,persona=persona,
                                arm=arm+('@'+mode if mode else ''),expected=spec['items']*spec['rollouts'],**metrics([])))
    if not gpus:
        try:gpus=gpu_inventory()
        except Exception as exc:gpus=[dict(error=str(exc))]
    if (out/'services/servers.json').exists():services=json.loads((out/'services/servers.json').read_text())
    stamp=datetime.now(ZoneInfo('Asia/Shanghai'));data=dict(time=stamp.isoformat(timespec='seconds'),status=status,
        gpus=gpus,services=services,requests=dict(requests),results=summaries,paired_results=paired)
    text='# 谈判框架实验进度\n\n'+data['time']+'\n\n状态：'+status['state']+' / '+status['stage']+'\n\n'+'\n\n'.join(reports)
    atomic_json(out/'monitor/latest.json',data);(out/'monitor/latest.md').write_text(text)
    hourly=out/'monitor'/('report_'+stamp.strftime('%Y%m%d_%H')+'.md')
    if not hourly.exists() or status['state'] in ('complete','stopped','failed'):hourly.write_text(text)
    return data,text


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--watch',action='store_true');a=p.parse_args()
    out=Path(a.out);next_report=0
    while True:
        data,text=(snapshot_campaign(out) if (out/'pipeline_status.json').exists() else snapshot(out));terminal=data['status'].get('state') in ('complete','stopped','failed','process_missing')
        if time.monotonic()>=next_report or terminal:
            name=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
            (out/'monitor'/f'report_{name}.md').write_text(text)
            print(json.dumps(dict(time=data['time'],state=data['status'].get('state'),report=f'report_{name}.md'),ensure_ascii=False),flush=True)
            next_report=time.monotonic()+3600
        if not a.watch or terminal:break
        time.sleep(60)


if __name__=='__main__':main()
