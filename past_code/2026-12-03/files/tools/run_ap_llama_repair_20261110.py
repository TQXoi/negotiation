"""Bounded, resumable ablations for Llama response mismatch; old runs immutable.

12 smoke + 168 development + 336 three-seed confirmation = 516 episodes.
No fitting; new stochastic repetitions of previously observed tasks/model.
"""
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import traceback

import run_ap_iterative_20261109 as run
from bpg_version_archive_20261104 import freeze

ROOT=run.ROOT
OUT=ROOT/'runs/ap_llama_repair_20261110'
REPORT=ROOT/'docs/shared/2026-11-10_Llama动态预测诊断与修正_持续更新_CN.md'
BLOCKS=['unseen_seller','primary']
ARMS=['v1','og','r1_dynamics','quote_transition','anchor_belief','combined_repair']
CANDIDATES=ARMS[3:]
original_make_job=run.make_job


def make_job(*args,**kwargs):
    j=original_make_job(*args,**kwargs)
    j['argv'][1]=str(ROOT/'tools/agenticpay_llama_repair_repro_20261110.py')
    return j


def publish(stage,**extra):
    groups=run.legacy.groups([run.actual(j) for j in run.JOBS])
    status=dict(stage=stage,pid=os.getpid(),updated_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                groups=groups,maximum_episodes=516,**extra)
    run.save(OUT/'status.json',status)
    lines=['# Llama 动态预测诊断与修正', '',
           f'状态：`{stage}`；北京时间 {status["updated_beijing"]}。', '',
           '## 已核实的事实与结论边界', '',
           '上一轮Llama三种子均值：v1 43.43、动态版40.32、OG 42.71。动态版−v1的探索性95%区间为[-18.71,17.35]，'
           '不能把−3.11分直接归因为算法缺陷。日志中614次可对照决策，动态评估器在同一历史下改变93次动作/价格。'
           '这证明评估器有时改变决策，不证明这些改变导致收益下降。', '',
           '直接从卖方自己的公开历史核对：动态版471次匹配上一卖方报价的动作，31次得到同价回复、127次涨价、313次降价；'
           'Qwen一买多卖对应51次均得到同价回复。动作计数包含重复观察，不能当独立样本。'
           '动态版Llama无效成交为8/42，v1为6/42；超时分别11/42和12/42，不能归因于更多超时。', '',
           '现有代码有两处失配：动态评估降低同价确认概率，却在确认失败的未来分支保持报价不变；'
           '底价posterior仍会把不断降低的卖方报价当成底价很低的强证据。Llama可能报出低于其自身底价的价格，'
           '因此反复接受低报价不一定带来有效收益。该缺陷也可能影响旧版，不是动态版独有。', '',
           '案例：Task3、seed 202611097，v1与动态版前七次买方价格相同，v1在80成交，动态版对应卖方继续报75，'
           '最后52.5成交但低于真实底价而得负分。两条轨迹的卖方文字从第一轮就不同，因此不是控制变量的因果证据。'
           '相同名义seed不保证独立运行的全部自然语言轨迹一致。', '',
           '## 修正与消融', '',
           '| 版本 | 修改 |', '|---|---|',
           '| v1 | 原冻结改进版，不改 |',
           '| og | 共享公开adapter、生成器及确认文本的公平OG |',
           '| r1_dynamics | 上一轮动态版，不改 |',
           '| quote_transition | 保持belief和候选不变；对失败确认后的报价漂移建模，允许涨价/降价 |',
           '| anchor_belief | 保持动态评估器不变；失败确认反复出现时，混合当前posterior与首次失败前的posterior |',
           '| combined_repair | 两项修正结合，候选空间与生成协议不变 |', '',
           '报价漂移用最近6次失败的公开报价变化，以公开标价归一化，加2个零漂移伪观测，取25%/75%分位情景；'
           '与原有两种让步情景完全交叉。belief混合权重为n/(n+2)，n为本局已发生的精确报价确认失败次数。'
           '这些是预先声明的建模假设，不是已证明有效的规律。没有新增离线拟合，但继续使用旧模型；'
           '不读取当前卖方底价、身份或其他对局。底价标签只在独立诊断脚本中使用。', '',
           '## 实验协议', '',
           '12局Llama协议smoke；开发：六方法×14任务×Qwen/Llama两个卖方设置，共168局，seed 202611101。'
           '按两个设置等权开发均值从三个修正版中选一个，随后冻结。确认：选定版本、动态父版、v1和OG，'
           '两个设置各14任务×3seeds（202611102/103/104），共336局。总上限516局。', '',
           '现在已查看的历史确认轨迹仅作诊断/开发资料，不能再称独立确认。新种子用于未来重复验证，'
           '任务模板和Llama都已见过；本轮不是新模型盲测。所有版本及失败尝试保存，低收益不触发重跑。'
           '不以确认结果重新选版本，不自动覆盖原论文主版本。', '',
           '## 运行进度', '',
           '| 阶段/环境/版本 | 有效完成/计划 | BuyerScore | 正收益成交 | 无效记录 |',
           '|---|---:|---:|---:|---:|']
    for name,g in groups.items():
        mean='—' if g['mean'] is None else f'{g["mean"]:.3f}'
        lines.append(f'| {name} | {g["completed"]}/{g["expected"]} | {mean} | {g["positive"]} | {g["invalid"]} |')
    p=OUT/'development_selection.json'
    if p.exists():
        d=json.loads(p.read_text());lines+=['','开发选定版本：`'+d['selected']+'`。','',
              '```json',json.dumps(d['development_means'],indent=2),'```']
    p=OUT/'final_analysis.json'
    if p.exists():
        d=json.loads(p.read_text());lines+=['','## 三种子配对分析','',
             '| 比较 | 差值 | 场景簇探索性95%区间 | Holm p（6项） |','|---|---:|---|---:|']
        for name,v in d['comparisons'].items():
            lo,hi=v['exploratory_ci95'];lines.append(f'| {name} | {v["mean_delta"]:+.3f} | [{lo:.3f},{hi:.3f}] | {v["holm_p_family6"]:.4f} |')
    lines+=['',f'完整记录：`{OUT}`。统计按11个场景簇（Task1–4合为一簇），3seeds先在任务内平均。'
            '选定版对动态父版/v1/OG，两个设置共六项对比做Holm校正。', '',
            '源码/模型/参数副本保存在`checkpoints/bpg_version_archive_20261104/repair_20261110_*`。'
            '继承原队列的source hash核验、逐批协议审计、失败尝试分目录和断点续跑。GPU4排除，只清理本队列创建的服务。', '',
            json.dumps(extra,ensure_ascii=False)]
    tmp=REPORT.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(REPORT)


def prepare():
    run.OUT=OUT;run.REPORT=REPORT;run.publish=publish;run.make_job=make_job
    OUT.mkdir(parents=True,exist_ok=True)
    previous=json.loads((ROOT/'runs/ap_iterative_20261109/manifest.json').read_text())
    sources=dict(previous['sources'])
    for p in [Path(__file__),ROOT/'framework/ap_llama_repair_20261110.py',
              ROOT/'tools/agenticpay_llama_repair_repro_20261110.py',
              ROOT/'tools/diagnose_ap_llama_20261110.py',ROOT/'tests/test_ap_llama_repair_20261110.py']:
        sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    run.MANIFEST=dict(sources=sources,maximum_episodes=516,smoke_seed=202611100,development_seed=202611101,
        confirmation_seeds=[202611102,202611103,202611104],blocks=BLOCKS,development_arms=ARMS,
        candidates=CANDIDATES,confirmation_arms='v1,og,r1_dynamics,selected',
        selection='Highest equal-weight complete development mean across Llama and Qwen, among repair candidates only.',
        primary_analysis='Selected minus r1_dynamics/v1/OG in two blocks; 11 scenario clusters; Holm family6.',
        caveat='Historical tests used for diagnosis. New stochastic repetitions on observed templates, not blind tasks/model.',
        no_new_fitting=True,no_reward_based_retries=True)
    run.immutable(OUT/'manifest.json',run.MANIFEST);run.check_sources()
    configs=[dict(id=a,baseline=a,parent=a,reason='Unchanged reference') for a in ARMS[:3]]
    configs += [dict(id='quote_transition',parent='r1_dynamics',failed_quote_transition=True,anchor_belief=False,
                     reason='Model signed future quote movement conditional on failed exact-price acceptance'),
                dict(id='anchor_belief',parent='r1_dynamics',failed_quote_transition=False,anchor_belief=True,
                     reason='Keep minimum uncertainty when seller repeatedly changes an exactly accepted quote'),
                dict(id='combined_repair',parent='r1_dynamics',failed_quote_transition=True,anchor_belief=True,
                     reason='Combine both prespecified mechanism corrections')]
    for config in configs:
        p=OUT/'versions'/config['id']/'config.json';run.immutable(p,config)
        freeze('repair_20261110_'+config['id'],{**sources,str(p):hashlib.sha256(p.read_bytes()).hexdigest()},
               dict(config=config,output_root=str(OUT),selection_data='Llama and Qwen development only',frozen_before_execution=True))


def analyze(selected,jobs):
    comparisons={}
    for block in BLOCKS:
        indexed=defaultdict(dict)
        for j in jobs:
            if j['block']!=block:continue
            run.audit(run.actual(j))
            for r in run.rows(j):indexed[j['arm']][r['task'],j['seed']]=r
        for ref in ['r1_dynamics','v1','og']:
            comparisons[block+'/'+selected+'_minus_'+ref]=run.scenario_comparison(indexed[selected],indexed[ref])
    pmax=0.
    for i,name in enumerate(sorted(comparisons,key=lambda k:comparisons[k]['exact_sign_flip_p'])):
        pmax=max(pmax,min(1.,(6-i)*comparisons[name]['exact_sign_flip_p']));comparisons[name]['holm_p_family6']=pmax
    run.save(OUT/'final_analysis.json',dict(selected=selected,comparisons=comparisons,no_confirmation_selection=True))


def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if prepare_only:publish('prepared');return
    def stop(*_):raise KeyboardInterrupt('Supervisor received termination signal')
    signal.signal(signal.SIGTERM,stop)
    try:
        run.stage('smoke',ARMS,[202611100],['unseen_seller'],smoke=True)
        dev=run.stage('development',ARMS,[202611101],BLOCKS)
        selected=run.select('development',dev,CANDIDATES)
        run.immutable(OUT/'final_freeze.json',dict(selected=selected,confirmation_not_read=True,
            config=json.loads((OUT/'versions'/selected/'config.json').read_text())))
        confirm=run.stage('confirmation',['v1','og','r1_dynamics',selected],run.MANIFEST['confirmation_seeds'],BLOCKS)
        run.check_sources();analyze(selected,confirm);publish('complete',selected=selected)
    except BaseException:
        publish('needs_attention',error=traceback.format_exc());raise
    finally:run.cleanup()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');main(p.parse_args().prepare_only)
