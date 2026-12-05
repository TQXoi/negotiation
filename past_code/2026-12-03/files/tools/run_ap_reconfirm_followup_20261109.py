"""Prespecified parent/child Llama mechanism check after iterative campaign.

Qwen exact confirmations rarely fail, so Qwen-only selection cannot establish
the value of the repair. Test the parent and its reconfirm child regardless of
their Qwen ranking. Reuse matching completed reference arms; add at most 84
episodes. No Llama-driven version selection or tuning.
"""
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import time
import traceback

import run_ap_iterative_20261109 as run
from bpg_version_archive_20261104 import freeze

ROOT=run.ROOT
PARENT=ROOT/'runs/ap_iterative_20261109'
OUT=ROOT/'runs/ap_reconfirm_followup_20261109'
REPORT=ROOT/'docs/shared/2026-11-09_Llama接受失败处理_配对补充_CN.md'


def publish(stage, **extra):
    groups=run.legacy.groups([run.actual(j) for j in run.JOBS])
    status=dict(stage=stage,pid=os.getpid(),updated_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                maximum_additional_episodes=84,groups=groups,**extra)
    run.save(OUT/'status.json',status)
    text=['# Llama 接受失败处理：父子版本配对补充', '',
          f'状态：`{stage}`；北京时间 {status["updated_beijing"]}。', '',
          '## 为什么单独检验', '',
          '历史轨迹中，可明确匹配卖方下一条回复的 BPG 接受动作有290次，其中同价21、涨价144、降价125。'
          'Qwen 两组对应的匹配样本各36次，均同价。未匹配/不明确的样本已排除；重复动作不是独立统计样本，也不是因果证据。', '',
          '仅在 Qwen 开发集选版本，可能无法识别 Llama 上的确认失败处理。因此固定比较第一轮选出的父版本与其 reconfirm 子版本，'
          '不按 Llama 得分选版本。两者唯一代码配置变化是：接受后卖方涨价时，下一轮保持原价作为一次新报价，避免立刻追涨；'
          '最后两轮不施加此处理。卖方提示、环境、标签和评分保持原样。', '',
          '## 协议', '',
          '等待主流水线完成，复用完全相同任务、种子和配置的已完成方法；缺失的父/子版本各最多42局。'
          'Q14买方/Llama卖方，14任务×3seeds（202611096/97/98），最多84新增。公平OG和v1结果复用主流水线。', '',
          '这是根据历史Llama失败设计、在本轮确认结果出现前声明的机制补充，不是未见模型盲测。'
          '主对比是子版本−父版本，另报告两者对OG/v1的差异；5项补充比较做Holm敏感性校正，另给与主实验6项合并的11项校正。', '',
          '| 方法 | 完成/计划 | BuyerScore | 正收益成交 | 错误 |', '|---|---:|---:|---:|---:|']
    for name,g in groups.items():
        mean='—' if g['mean'] is None else f'{g["mean"]:.3f}'
        text.append(f'| {name} | {g["completed"]}/{g["expected"]} | {mean} | {g["positive"]} | {g["invalid"]} |')
    p=OUT/'analysis.json'
    if p.exists():
        data=json.loads(p.read_text());text += ['', '## 完整三种子分析', '',
             '| 比较 | 差值 | 探索性95%区间 | 精确p | Holm p（5项） |', '|---|---:|---|---:|---:|']
        for k,v in data['comparisons'].items():
            lo,hi=v['exploratory_ci95'];text.append(f'| {k} | {v["mean_delta"]:+.3f} | [{lo:.3f},{hi:.3f}] | {v["exact_sign_flip_p"]:.4f} | {v["holm_p_family5"]:.4f} |')
    text += ['',f'版本、复用来源、全部尝试和统计保存在 `{OUT}`。没有按收益重跑或自动替换原主版本。', '',json.dumps(extra,ensure_ascii=False)]
    tmp=REPORT.with_suffix('.md.tmp');tmp.write_text('\n'.join(text)+'\n');tmp.replace(REPORT)


def adjusted(ps):
    result={};largest=0.
    for i,k in enumerate(sorted(ps,key=ps.get)):
        largest=max(largest,min(1.,(len(ps)-i)*ps[k]));result[k]=largest
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run.OUT=OUT;run.REPORT=REPORT;run.publish=publish
    parent_manifest=json.loads((PARENT/'manifest.json').read_text())
    sources={**parent_manifest['sources'],str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             str(PARENT/'manifest.json'):hashlib.sha256((PARENT/'manifest.json').read_bytes()).hexdigest()}
    protocol=dict(sources=sources,maximum_additional_episodes=84,comparison='r2_reconfirm minus its Qwen-selected parent',
                  no_llama_selection=True,trigger='historical exact-acceptance mismatch, before current confirmation',
                  seeds=parent_manifest['transfer_seeds'],reuse_only_identical_arms=True,
                  primary_clusters=11,secondary_family=5,joint_sensitivity_family=11)
    run.immutable(OUT/'protocol.json',protocol)
    freeze('iter_20261109_reconfirm_followup_protocol',sources,protocol)
    def stop(*_):raise KeyboardInterrupt('followup stopped')
    signal.signal(signal.SIGTERM,stop)
    try:
        deadline=time.monotonic()+48*3600
        while True:
            status=json.loads((PARENT/'status.json').read_text())
            if status['stage']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Parent campaign not complete in 48 hours')
            publish('waiting_for_parent',parent_stage=status['stage']);time.sleep(30)
        child='r2_reconfirm'
        cfg=json.loads((PARENT/'versions'/child/'config.json').read_text());father=cfg['parent']
        existing=json.loads((PARENT/'transfer_jobs.json').read_text())
        arms=['v1','og',father,child]
        for arm in arms:
            p=PARENT/'versions'/arm/'config.json';run.immutable(OUT/'versions'/arm/'config.json',json.loads(p.read_text()))
            sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        reused=[j for j in existing if j['arm'] in arms]
        for j in reused:
            run.audit(run.actual(j))
            p=Path(run.actual(j)['out'])/'tasks.jsonl';sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        missing=[a for a in [father,child] if not any(j['arm']==a for j in reused)]
        new=[run.make_job('transfer_repair',a,s,'unseen_seller') for s in protocol['seeds'] for a in missing]
        manifest=dict(protocol=protocol,sources=sources,reused=reused,new=new,parent=father,child=child)
        run.immutable(OUT/'manifest.json',manifest);run.MANIFEST=manifest;run.JOBS=reused+new
        freeze('iter_20261109_reconfirm_followup_execution',sources,manifest)
        # Parent marks complete just before releasing its own services.
        for _ in range(120):
            free=True
            for port in [8031,8032]:
                try:
                    with socket.socket() as s:s.bind(('127.0.0.1',port))
                except OSError:free=False
            if free:break
            publish('waiting_parent_service_cleanup');time.sleep(5)
        else:raise RuntimeError('Old ports still occupied; do not terminate foreign services')
        for j in new:run.execute(j)
        index={a:{} for a in arms}
        for j in run.JOBS:
            run.audit(run.actual(j))
            for r in run.rows(j):index[j['arm']][r['task'],j['seed']]=r
        contrasts=[(child,father),(child,'og'),(child,'v1'),(father,'og'),(father,'v1')]
        comparisons={a+'_minus_'+b:run.scenario_comparison(index[a],index[b]) for a,b in contrasts}
        ps={k:v['exact_sign_flip_p'] for k,v in comparisons.items()};hp=adjusted(ps)
        for k,v in comparisons.items():v['holm_p_family5']=hp[k]
        original=json.loads((PARENT/'final_analysis.json').read_text())['comparisons']
        joint=adjusted({**{k:v['exact_sign_flip_p'] for k,v in original.items()},**ps})
        run.save(OUT/'analysis.json',dict(primary=child+'_minus_'+father,comparisons=comparisons,
                 joint_family11_sensitivity_holm_p=joint,original_family6_unchanged=True,
                 no_outcome_based_version_selection=True))
        publish('complete',new_episodes=sum(j['expected'] for j in new),parent=father,child=child)
    except BaseException:
        publish('needs_attention',error=traceback.format_exc());raise
    finally:run.cleanup()


if __name__=='__main__':main()
