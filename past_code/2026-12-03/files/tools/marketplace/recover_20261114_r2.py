"""Recovery: wait for an idle GPU, validate seller schema, then matched ablation.

No retuning after transfer results. Old attempts and versions remain intact.
"""
from collections import defaultdict
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
import run_ap_public_portfolio_20261110 as engine
from service_compact_20261114 import service

OLD=ROOT/'runs/magentic_migration_20261113/pilot_r1'
OUT=ROOT/'runs/magentic_migration_20261113/recovery_20261114_r2'
REPORT=ROOT/'docs/shared/2026-11-14_Marketplace持续实验_r2_CN.md'
PY='/work5/qixint/venvs/magentic-bpg/bin/python'
BENCH=ROOT.parent/'benchmarks/magentic-marketplace'
MANIFEST={}


def summaries():
    groups=defaultdict(list)
    for base,phase in [(OLD,'原冻结小场景'),(OUT/'regression','格式回归'),(OUT/'development','成本消融'),(OUT/'transfer','服务领域迁移')]:
        for path in base.glob('*/analytics.json'):
            status=path.parent/'status.json'
            if not status.exists() or json.loads(status.read_text()).get('stage')!='complete':
                continue
            groups[phase+'/'+path.parent.name.rsplit('_',1)[0]].append(json.loads(path.read_text()))
    return {key:dict(markets=len(v),customers=sum(r['total_customers'] for r in v),
             utility=sum(r['total_marketplace_customer_utility'] for r in v)/sum(r['total_customers'] for r in v),
             needs_met=sum(r['customers_with_needs_met'] for r in v),
             purchases=sum(r['customers_who_made_purchases'] for r in v),
             failed_calls=sum(r['failed_llm_calls'] for r in v)) for key,v in groups.items()}


def publish(stage, **extra):
    groups=summaries()
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    engine.save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),updated_cst=now,groups=groups,**extra))
    lines=['# Marketplace：询问成本消融与冻结跨域验证','',f'状态：{stage}；北京时间：{now}。','',
      '## 诊断与有限计划','',
      'r1 的开发三 seed 已完成：官方 21.2322、fixed_batch 21.26、BPG v0 7.79、BPG nocost 21.26；前三者除 v0 为 6/9 外均为 9/9 满足。contractors 第一 seed：官方 503.436、fixed_batch 和 BPG 均为 609.983，均 9/10 满足。第二 seed 官方 Agent 连续输出空白字符至 4096 token 而停止，原始响应已证实。r2 只改变所有方法共享的 JSON 解码格式，启用本地 vLLM 支持的 xgrammar:disable-any-whitespace；先重放已保存故障请求，再按相同 seed 重跑所有控制组，结果独立统计。BPG 算法与参数保持冻结，不根据 contractors 结果调参。',
      '恢复 r0 已在官方买方输出连续三次达到 1800 token 上限后停止，不能按低效用计分；卖方此前已能正常回复。新 r1 对所有方法、卖方与 reader 统一使用 4096 token 上限和简短 JSON 格式提示，并保存解析前每次 HTTP completion（不含请求头）。尚未证明能解决截断；先复验故障 seed。此前结果不并入新控制组。',
      '旧 pilot_r1 在第二个 seed 的卖方结构化输出连续解析失败后中断，后续消融和 contractors 均未开始。首个 seed 的官方/固定询问/BPG 平均效用为 21.14/21.26/7.79，满足需求为 3/3、3/3、2/3。仅 1 seed、3 客户，不能视为完整对比。原现场和所有冻结源文件保留。本轮沿用 v1_nocost：只去掉 v0 规划中的 0.02×客户价值这一人工询问成本，其余 belief 假设、reader、消息模板、动作预算均不变。',
      '动机来自代码级诊断：五个未知条件按 0.5 独立相乘，满足概率为 0.03125。对参考总价 36.47 的示例，即使没有已有方案，v0 的询问净收益仍为 -0.319，可能直接放弃。v1 消除此停止原因；并不保证预测或收益一定更好。',
      '开发消融用 mexican_3_9 与 2026111311/12/13 三个新 seed；统一增加已用预算和被拦截消息反馈后，重新运行 official、fixed_batch、bpg_v0、bpg_nocost 四组，共 36 个客户任务。原 pilot_r1 保留作诊断，不能替代这轮重新对齐的控制组。三客户规模只做诊断，不做显著性结论。',
      '预定扩展门槛：v1 的总效用和需求满足数均不低于 official 与 fixed_batch，且运行通过审计、无失败 LLM 调用。未通过则保留结果并结束本轮有限实验。门槛不是统计优越性或等效性证据。',
      '通过后冻结迁移到官方 contractors/contractors_10_30：10 客户、30 商家，official / fixed_batch / bpg_nocost × 3 新 seed（2026111321/22/23），90 个客户任务。保持原配置、最多 3 个联系商家；不看测试分数再调整版本。',
      '恢复措施：全部方法的卖方共用格式提示，要求无效分支为 null；仅丢弃未选择分支的占位对象，真正空的有效订单仍拒绝。4 项 schema 测试通过，真实模型修复效果尚需复验。原日志没有保存失败原始响应，不能确认错误究竟位于被选中还是未选中分支。先以出错 seed 2026111302 做官方基线回归（3 客户）；通过后才运行四组对齐开发比较。本队列最多新增 129 个客户任务；失败/负结果不按收益重跑。等待空闲 GPU 最多 24 小时，每个市场运行最多 30 分钟。仅使用空闲 GPU，排除 GPU4。','',
      '## 信息与比较限制','',
      '每个完成或中断的市场保存 diagnosis.json：逐客户效用、需求满足、是否零询问退出、预算拦截、最后候选及公开 belief；同时统计包括解析重试在内的原始 token、截断次数和调用类型。下一版只根据开发场景轨迹提出，跨域结果不用于反复调参。',
      '全部运行不读取离线训练 prior；概率/价格不确定性仍是人工假设。搜索仅取公开字段、reader 仅取收到的消息。价格协商不是本次任务；保留上游定价规则与评分。统一修复提案计数器、采用同步回复调度，不称原论文异步结果复现。',
      '相同交互上限不等于相同实际推理开销，保留 buyer/seller/reader token 日志。v1 胜过 official 也不自动说明动态 belief 优于简单批量询问，必须同时看 fixed_batch。','',
      '| 阶段/方法 | 完整市场 | 客户任务 | 平均效用 | 满足需求 | 购买 | LLM 失败 |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for key,g in groups.items():
        lines.append(f'| {key} | {g["markets"]} | {g["customers"]} | {g["utility"]:.3f} | {g["needs_met"]} | {g["purchases"]} | {g["failed_calls"]} |')
    for name in ['development_analysis','gate','transfer_analysis']:
        path=OUT/(name+'.json')
        if path.exists():lines+=['','## '+name,'','```json',path.read_text(),'```']
    lines+=['',f'原始记录与版本快照：{OUT}', '', '```json',json.dumps(extra,ensure_ascii=False,indent=2),'```','']
    tmp=REPORT.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines));tmp.replace(REPORT)


def check_sources():
    for path,digest in MANIFEST['sources'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    for relative,digest in MANIFEST['transfer_data'].items():
        assert hashlib.sha256((BENCH/relative).read_bytes()).hexdigest()==digest,relative


def prepare():
    global MANIFEST
    old=json.loads((OLD/'manifest.json').read_text())
    paths=[Path(p) for p in old['sources']]
    for p,h in old['sources'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    paths += [Path(__file__),ROOT/'framework/marketplace/bpg_v1_nocost.py',
              ROOT/'tools/marketplace/run_recovery_20261114_r2.py',ROOT/'tests/marketplace/test_nocost.py',ROOT/'framework/marketplace/schema_recovery_20261114.py',
              ROOT/'tests/marketplace/test_schema_recovery.py',ROOT/'framework/marketplace/raw_transport_20261114.py',
              ROOT/'tests/marketplace/test_raw_transport.py',ROOT/'tools/marketplace/diagnose_run_20261114.py',ROOT/'tools/marketplace/service_compact_20261114.py',
              ROOT/'tools/marketplace/replay_whitespace_20261114.py',ROOT/'tools/marketplace/fixtures/whitespace_failure_20261114.json']
    sources={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    transfer=BENCH/'data/contractors/contractors_10_30'
    MANIFEST=dict(sources=sources,old_manifest_sha256=hashlib.sha256((OLD/'manifest.json').read_bytes()).hexdigest(),
        transfer_data={str(p.relative_to(BENCH)):hashlib.sha256(p.read_bytes()).hexdigest() for p in transfer.rglob('*.yaml')},
        primary_variant='bpg_nocost',development_seeds=[2026111311,2026111312,2026111313],
        transfer_seeds=[2026111321,2026111322,2026111323],max_new_customer_episodes=129,
        guided_decoding_backend='xgrammar:disable-any-whitespace',
        output_max_tokens=4096, raw_completion_logging=True,
        common_output_style='Compact JSON, one-sentence reason; all arms and readers',
        regression=dict(arm='official',seed=2026111302,dataset='mexican_3_9'),
        common_schema_adapter='Clarify seller format; discard only inactive payload; active invalid orders still fail.',
        resource_wait_hours=24, excluded_gpus=[4], market_timeout_seconds=1800,
        gate='No failed LLM calls; v1 aggregate utility and needs_met across three pilot seeds >= both official and fixed_batch.',
        transfer_primary='v1 minus fixed_batch mean per-customer utility; v1 minus official secondary. All three seeds included.',
        inference='Ten customer scenarios in one market fixture; descriptive paired deltas, not independent market samples.',
        freeze_before_transfer=True,no_reward_reruns=True)
    engine.immutable(OUT/'manifest.json',MANIFEST)
    for path in paths:
        dest=OUT/'source_snapshot'/path.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    (OUT/'dependencies.txt').write_text(subprocess.check_output([PY,'-m','pip','freeze'],text=True))


def run_one(phase,arm,seed,dataset):
    check_sources()
    dest=OUT/phase/f'{arm}_{seed}'
    assert not dest.exists(), 'Existing attempt retained: '+str(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.with_suffix('.log').open('w') as log:
        engine.ACTIVE=subprocess.Popen([PY,'-u',str(ROOT/'tools/marketplace/run_recovery_20261114_r2.py'),
            '--arm',arm,'--seed',str(seed),'--dataset',dataset,'--out',str(dest),
            '--endpoint','http://127.0.0.1:8044/v1'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while engine.ACTIVE.poll() is None:
            publish('running',phase=phase,arm=arm,seed=seed);time.sleep(10)
        rc=engine.ACTIVE.returncode;engine.ACTIVE=None
    subprocess.run([PY,str(ROOT/'tools/marketplace/diagnose_run_20261114.py'),str(dest)],check=True)
    assert rc==0,str(dest)
    assert json.loads((dest/'status.json').read_text())['stage']=='complete'
    audit=json.loads((dest/'audit.json').read_text())
    assert audit['unique_proposal_ids'] and not audit['runner_errors']
    assert audit['failed_llm_calls']==0,'Inference errors retained; inspect before more experiments'
    check_sources()


def collect(base,arm,seeds):
    result={}
    for seed in seeds:
        dest=base/f'{arm}_{seed}'
        assert json.loads((dest/'status.json').read_text())['stage']=='complete'
        audit=json.loads((dest/'audit.json').read_text());assert audit['unique_proposal_ids']
        data=json.loads((dest/'analytics.json').read_text())
        assert data['failed_llm_calls']==0
        for c in data['customer_summaries']:
            result[c['customer_id'],seed]=c
    return result


def compare(a,b):
    assert set(a)==set(b)
    per_customer=defaultdict(list)
    for key,row in a.items():per_customer[key[0]].append(row['utility']-b[key]['utility'])
    return dict(mean_delta=sum(a[k]['utility']-b[k]['utility'] for k in a)/len(a),
        paired_episodes=len(a),per_customer_mean_delta={k:sum(v)/len(v) for k,v in per_customer.items()},
        needs_met_delta=sum(r['needs_met'] for r in a.values())-sum(r['needs_met'] for r in b.values()),
        caveat='Descriptive; small, shared market fixture. No statistical superiority claim.')


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    lock=(OUT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    engine.OUT=OUT;engine.publish=publish
    prepare()
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        check_sources()
        deadline=time.monotonic()+24*3600
        while True:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                         '--format=csv,noheader,nounits'],text=True)
            rows=[tuple(map(int,line.split(','))) for line in raw.splitlines()]
            idle=[i for i,m,total,u in rows if i!=4 and m<1000 and total>=40000 and u<5]
            if idle:break
            if time.monotonic()>deadline:raise TimeoutError('No idle GPU within 24 hours; no other process interrupted')
            publish('waiting_for_idle_gpu',gpu_snapshot=rows);time.sleep(20)
        service(engine,'Qwen3-14B',8044)
        subprocess.run([PY,str(ROOT/'tools/marketplace/replay_whitespace_20261114.py'),str(OUT/'format_replay')],check=True)
        run_one('regression','official',2026111302,'mexican_3_9')
        seeds=MANIFEST['development_seeds']
        for seed in seeds:
            for arm in ['official','fixed_batch','bpg_v0','bpg_nocost']:
                run_one('development',arm,seed,'mexican_3_9')
        controls={a:collect(OUT/'development',a,seeds) for a in ['official','fixed_batch','bpg_v0']}
        new=collect(OUT/'development','bpg_nocost',seeds)
        comparisons={arm:compare(new,rows) for arm,rows in controls.items()}
        engine.save(OUT/'development_analysis.json',comparisons)
        passed=all(comparisons[arm]['mean_delta']>=-1e-9 and comparisons[arm]['needs_met_delta']>=0
                   for arm in ['official','fixed_batch'])
        engine.save(OUT/'gate.json',dict(passed=passed,primary_variant='bpg_nocost',comparisons=comparisons))
        if not passed:
            publish('complete_negative_development');return
        seeds=MANIFEST['transfer_seeds']
        for seed in seeds:
            for arm in ['official','fixed_batch','bpg_nocost']:
                run_one('transfer',arm,seed,'contractors/contractors_10_30')
        rows={a:collect(OUT/'transfer',a,seeds) for a in ['official','fixed_batch','bpg_nocost']}
        engine.save(OUT/'transfer_analysis.json',{a:compare(rows['bpg_nocost'],rows[a]) for a in ['official','fixed_batch']})
        publish('complete')
    except BaseException:
        publish('needs_attention',error=traceback.format_exc());raise
    finally:
        engine.cleanup()


if __name__=='__main__':main()
