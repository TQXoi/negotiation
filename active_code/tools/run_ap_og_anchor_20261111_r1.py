"""Finite OG-anchored experiment with automatic monitoring and fixed gates.

Reuses the audited runner's process isolation, service ownership, protocol audits,
and source verification. Never changes the completed public-portfolio campaign.
No unbounded reward-driven search. At most 552 episodes, including smoke.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import traceback
from zoneinfo import ZoneInfo

import run_ap_public_portfolio_20261110 as engine
from bpg_version_archive_20261104 import freeze
from run_llama_os_control_20261107 import scenario_comparison

ROOT = engine.ROOT
OUT = ROOT/'runs/ap_og_anchor_20261111_r1'
REPORT = ROOT/'docs/shared/2026-11-11_AgenticPay_OG基础修正_实时报告_CN.md'
SPECS = [dict(id='og', kind='og'),
         dict(id='residual_mean', kind='og_residual', min_observations=2, min_gain=1., robust=False),
         dict(id='residual_robust', kind='og_residual', min_observations=2, min_gain=1., robust=True),
         dict(id='public_open35', kind='public', risk_weight=0., low_opening=True),
         dict(id='public_open50', kind='public', risk_weight=0., low_opening=False)]
ORIGINAL_JOB = engine.job


def job(phase, arm, seed, block='primary', smoke=False):
    j = ORIGINAL_JOB(phase, arm, seed, block, smoke)
    j['argv'][1] = str(ROOT/'tools/agenticpay_og_anchor_repro_20261111_r1.py')
    j['env'].pop('AP_PUBLIC_CONFIG', None)
    j['env']['AP_OG_ANCHOR_CONFIG'] = str(OUT/'versions'/arm/'config.json')
    return j


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((ROOT/'runs/ap_public_portfolio_20261110/manifest.json').read_text())
    sources = dict(old['sources'])
    for p, h in sources.items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, p
    paths = [Path(__file__), ROOT/'tools/agenticpay_og_anchor_repro_20261111_r1.py',
             ROOT/'framework/ap_og_residual_20261111_r1.py', ROOT/'tests/test_ap_og_residual_20261111_r1.py',
             ROOT/'tests/test_ap_og_anchor_runner_20261111_r1.py']
    sources.update({str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    engine.MANIFEST = dict(sources=sources, versions=SPECS,
        smoke_seed=2026111110, development_seeds=[2026111111, 2026111112],
        confirmation_seeds=[2026111113, 2026111114, 2026111115], max_episodes=552,
        primary_version='residual_robust; no best-of-confirmation selection',
        gate='Development residual_robust minus OG >= -1 in each seller setting, and average of the two deltas >= 3.',
        confirmation_arms=['og', 'residual_robust', 'public_open50'],
        primary_test='residual_robust minus OG, two seller-specific scenario-cluster tests with Holm correction',
        substantial_advantage='Both means > 0 and both CI lower > 0 and both Holm p < .05; at least one mean gain >= 5.',
        public_opening_ablation='public_open35 and public_open50 differ ONLY in the opening; subsequent candidate bank unchanged.',
        gate_caveat='Development gate is a heuristic screening rule, not a noninferiority test or performance guarantee.',
        caveats=['Previously observed tasks and seller models; new seeds are replications, not unseen-task tests.',
                 'No fitted artifacts for new arms; response equations, grids and thresholds remain manual assumptions.',
                 'Completed previous campaign is retained, including severe Llama transfer loss.',
                 'At most two owned model services; GPU4 excluded; no reward-based reruns.'])
    engine.immutable(OUT/'manifest.json', engine.MANIFEST)
    for c in SPECS:
        engine.immutable(OUT/'versions'/c['id']/'config.json', c)
    freeze('og_anchor_campaign_20261111_deadline_r1', sources, engine.MANIFEST)
    engine.check_sources()


def decision_rows(path):
    # Unlike task summaries, decisions must NOT be deduplicated by task name.
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines)-1:
                break
            raise
    return rows


def publish(stage, **extra):
    groups = engine.legacy.groups(engine.JOBS)
    diagnostics = defaultdict(lambda: dict(decisions=0, deviations=0, insufficient_evidence=0,
                                           agreed_nonpositive=0, nonpositive=0))
    for j in engine.JOBS:
        key = '/'.join([j['phase'], j['block'], j['arm']])
        g = diagnostics[key]
        for r in engine.legacy.records(Path(j['out'])/'tasks.jsonl'):
            s = r.get('summary') or {}
            if 'buyer_score' in s:
                g['agreed_nonpositive'] += bool(s.get('success') and s['buyer_score'] <= 0)
                g['nonpositive'] += s['buyer_score'] <= 0
        if j['arm'].startswith('residual'):
            # Ignore a final unfinished line while the child is appending.
            for r in decision_rows(Path(j['out'])/'decisions.jsonl'):
                d = r['decision']; g['decisions'] += 1
                g['deviations'] += bool(d.get('deviated'))
                g['insufficient_evidence'] += d.get('reason') in ['no_public_ask', 'insufficient_public_transitions']
    now = datetime.now(timezone.utc)
    status = dict(stage=stage, pid=os.getpid(), updated_utc=now.isoformat(),
                  updated_cst=now.astimezone(ZoneInfo('Asia/Shanghai')).isoformat(),
                  groups=groups, diagnostics=dict(diagnostics), **extra)
    engine.save(OUT/'status.json', status)
    lines = ['# AgenticPay：以 OG 为默认策略的修正实验', '',
        f'状态：{stage}；北京时间：{status["updated_cst"]}。', '',
        '上一轮已完成486局：确认集Qwen卖方 public_mean 80.58，OG 72.15；差值+8.42，场景聚类CI [-1.36, 20.29]、Holm p=0.111，未达显著。',
        'Llama卖方 public_mean 22.92，OG 59.59；差值−36.67，Holm p=0.031。公开反应预测未形成跨卖方稳定优势。',
        'Llama上public_mean有15/42局已成交但非正分，OG为1/42。低开价/降价诱发低于卖方底价的成交是待检验机制；底价只用于事后诊断，不输入新算法。', '',
        '本轮五组：OG；OG小幅修正（均值）；OG小幅修正（配对优势门槛，预指定主版本）；公开规划35%开局；同一公开规划50%开局。',
        '修正版本只使用当前对话，默认OG，至少两次可用反应后比较当前动作；所有模拟都接同一OG后续策略。',
        '保守门槛是模型内部的判断，不是经过校准的置信界。50%开局消融只改开局，不删除后续低价候选。', '',
        '开发：Qwen/Llama各14任务×2seeds×5组。主版本在两设置各不低于OG超过1分、且平均增益≥3才进入独立确认。',
        '确认：OG、主版本、50%开局规划，各设置14任务×3新seeds。最高552局，包含20局smoke。未过门槛保留负结果并停止本轮。',
        '任务和模型已经见过，不声称未见泛化。没有离线拟合，但有人工模型假设。', '',
        '| 阶段/设置/版本 | 完成/计划 | BuyerScore | 成交但非正分 | 决策偏离OG/总决策 |',
        '|---|---:|---:|---:|---:|']
    for k, g in groups.items():
        score = '—' if g['mean'] is None else f'{g["mean"]:.3f}'
        d = diagnostics[k]
        deviations = f'{d["deviations"]}/{d["decisions"]}' if d['decisions'] else '—'
        lines.append(f'| {k} | {g["completed"]}/{g["expected"]} | {score} | {d["agreed_nonpositive"]} | {deviations} |')
    for name in ['gate', 'analysis']:
        p = OUT/(name+'.json')
        if p.exists():
            lines += ['', '## '+name, '', '```json', p.read_text(), '```']
    lines += ['', '部分结果仅作运行监控。失败局保留；协议/服务错误停止并写needs_attention，不重跑低分。', '', json.dumps(extra, ensure_ascii=False)]
    temp = REPORT.with_suffix('.md.tmp'); temp.write_text('\n'.join(lines)+'\n'); temp.replace(REPORT)


def analyze(jobs):
    index = defaultdict(dict)
    for j in jobs:
        for r in engine.legacy.records(Path(j['out'])/'tasks.jsonl'):
            index[j['block'], j['arm']][r['task'], j['seed']] = r
    result = {}
    for block in ['primary', 'unseen_seller']:
        for arm in ['residual_robust', 'public_open50']:
            result[block+'/'+arm] = scenario_comparison(index[block, arm], index[block, 'og'])
    primary = [k for k in result if k.endswith('/residual_robust')]
    pmax = 0.
    for i, k in enumerate(sorted(primary, key=lambda k: result[k]['exact_sign_flip_p'])):
        pmax = max(pmax, min(1., (2-i)*result[k]['exact_sign_flip_p']))
        result[k]['holm_p_two_primary_tests'] = pmax
    established = all(result[k]['exploratory_ci95'][0] > 0 and result[k]['holm_p_two_primary_tests'] < .05 for k in primary)
    established = established and max(result[k]['mean_delta'] for k in primary) >= 5
    engine.save(OUT/'analysis.json', dict(comparisons=result, substantial_advantage_both_sellers=established,
                                         public_open50_exploratory=True))


def main(prepare_only=False):
    engine.OUT = OUT; engine.REPORT = REPORT; engine.SPECS = SPECS
    engine.job = job; engine.publish = publish
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'runner.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prepare()
    if prepare_only:
        publish('prepared'); return
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        arms = [c['id'] for c in SPECS]
        for block in ['primary', 'unseen_seller']:
            engine.stage('smoke_'+block, arms, [engine.MANIFEST['smoke_seed']], block, smoke=True)
        dev = []
        for block in ['primary', 'unseen_seller']:
            dev += engine.stage('development_'+block, arms, engine.MANIFEST['development_seeds'], block)
        groups = engine.legacy.groups(dev)
        delta = {}
        for block in ['primary', 'unseen_seller']:
            key = 'development_'+block+'/'+block+'/'
            delta[block] = groups[key+'residual_robust']['mean']-groups[key+'og']['mean']
        passed = min(delta.values()) >= -1. and sum(delta.values())/2 >= 3.
        engine.immutable(OUT/'gate.json', dict(passes_gate=passed, development_deltas=delta,
                                              version='residual_robust', confirmation_unread=True))
        if not passed:
            publish('complete_negative_development'); return
        confirm = []
        for block in ['primary', 'unseen_seller']:
            confirm += engine.stage('confirmation_'+block, engine.MANIFEST['confirmation_arms'],
                                    engine.MANIFEST['confirmation_seeds'], block)
        analyze(confirm); publish('complete')
    except BaseException:
        publish('needs_attention', error=traceback.format_exc()); raise
    finally:
        engine.cleanup()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--prepare-only', action='store_true')
    main(p.parse_args().prepare_only)
