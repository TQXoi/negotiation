"""Read-only compact progress/diagnostic summary; never selects or launches a policy."""
from collections import defaultdict
from datetime import datetime
import argparse
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/ap_action_repair_20261120'
DEST=ROOT/'docs/shared/2026-11-20_BPG修复流水线_结果摘要_CN.md'
TERMINAL={'complete','complete_negative_development','needs_attention'}


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default



def failure_inventory():
    """Descriptive paired outcomes, not causal attribution from divergent traces."""
    output=[];counts=defaultdict(lambda:defaultdict(int))
    for phase in ['development','confirmation']:
        jobs=read(OUT/(phase+'_jobs.json'),[]);records={}
        for j in jobs:
            path=Path(j['out'])/'tasks.jsonl'
            if not path.exists():continue
            for line in path.read_text().splitlines():
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                if r.get('returncode')!=0 or not r.get('summary') or 'buyer_score' not in r['summary']:continue
                records[j['block'],j['arm'],j['seed'],r['task']]=(r,j)
        for (block,arm,seed,task),(r,j) in records.items():
            if arm=='og' or (block,'og',seed,task) not in records:continue
            ref,refjob=records[block,'og',seed,task];a,b=r['summary'],ref['summary']
            delta=a['buyer_score']-b['buyer_score']
            if delta>=-1e-9:kind='tie_or_gain'
            elif b['buyer_score']>0 and not a.get('success'):kind='lost_positive_deal'
            elif b['buyer_score']>0 and a['buyer_score']<=0:kind='agreed_nonpositive'
            else:kind='other_price_timing_or_outcome'
            key='/'.join([phase,block,arm]);counts[key][kind]+=1
            output.append(dict(phase=phase,block=block,arm=arm,seed=seed,task=task,
                delta=delta,score=a['buyer_score'],og_score=b['buyer_score'],category=kind,
                rounds=a.get('total_rounds'),og_rounds=b.get('total_rounds'),
                final_price=a.get('final_deal_price'),og_final_price=b.get('final_deal_price'),
                decisions=str(Path(j['out'])/'decisions.jsonl'),og_decisions=str(Path(refjob['out'])/'decisions.jsonl')))
    result=dict(caveat='Descriptive categories; different actions cause different future states, so these are not isolated causal effects.',
        counts={k:dict(v) for k,v in counts.items()},paired_cases=sorted(output,key=lambda r:r['delta']))
    temp=OUT/'failure_inventory.json.tmp';temp.write_text(json.dumps(result,ensure_ascii=False,indent=2));temp.replace(OUT/'failure_inventory.json')
    return result


def summary():
    status=read(OUT/'status.json',{})
    lines=['# BPG 修复流水线：结果摘要','',
      f'北京时间：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}；实验状态：**{status.get("stage","未启动")}**。',
      f'已完成主实验 {status.get("completed",0)} 局；当前已排 {status.get("scheduled",0)} 局，上限 700 局。诊断续局单列。','',
      '本轮全部版本免离线拟合。r1 检验最终动作与共同续局；r2 增加当前对话响应 posterior 和候选。目标是双卖方稳定超过 OG，局部案例或未齐数据不算完成目标。','',
      '## 主实验','',
      '| 阶段 / 卖方 / 方法 | 完成/计划 | 均值 | 成交 | 正分 | 无效 |',
      '|---|---:|---:|---:|---:|---:|']
    for key,g in status.get('groups',{}).items():
        mean='—' if g['mean'] is None else f'{g["mean"]:.3f}'
        lines.append(f'| {key} | {g["completed"]}/{g["expected"]} | {mean} | {g["agreed"]} | {g["positive"]} | {g["invalid"]} |')
    amendment=read(OUT/'runtime_service_amendment_r1.json')
    if amendment:
        lines += ['','运行配置修正：Llama 首次启动因共享 GPU 的 KV cache 测算失败，尚未执行 Llama 局；已保留 14 局 Qwen 结果。只调整第二服务的总显存预算，策略、权重、精度、种子和任务不变。',
                  f'说明与源码哈希：[runtime_service_amendment_r1.json]({OUT}/runtime_service_amendment_r1.json)。']
    manifest=read(OUT/'diagnostics/manifest.json',{})
    diagrows=[]
    for s in manifest.get('states',[]):
        means={};scores={}
        for i in range(len(s['candidates'])):
            files=[OUT/'diagnostics'/s['id']/f'candidate_{i}'/f'seed_{seed}'/'passed.json' for seed in manifest['rollout_seeds']]
            if not all(f.exists() for f in files):continue
            rr=[read(f) for f in files];scores[i]=[r['score'] for r in rr];means[i]=sum(scores[i])/len(rr)
        if len(means)!=len(s['candidates']):continue
        for arm,choice in s['actual_planner_choices'].items():
            i=next(i for i,c in enumerate(s['candidates']) if (c['action'],c['price'])==(choice['action'],choice['price']))
            diagrows.append(dict(state=s['id'],arm=arm,action=choice['action'],price=choice['price'],
                real_score=means[i],og_score=means[0],delta=means[i]-means[0],scores=scores[i],
                empirical_best=max(means.values()),candidate=i))
    if diagrows:
        lines += ['','## 固定状态：实际 planner 选中动作后的真实续局','',
          '首动作之后均转为 OG；不是完整 BPG 持续规划效果。六个前缀属于已见开发案例，各动作三个新 suffix seed。这里只列已跑齐状态。', '',
          '| 状态 | 版本 | 实际选中首动作 | 续局均值 | 同状态 OG | 差值 |',
          '|---|---|---|---:|---:|---:|']
        for r in diagrows:lines.append(f'| {r["state"]} | {r["arm"]} | {r["action"]} {r["price"]:.2f} | {r["real_score"]:.3f} | {r["og_score"]:.3f} | {r["delta"]:+.3f} |')
    failures=failure_inventory()
    if failures['counts']:
        lines += ['','## 对齐 OG 的损失类型（描述性）','',
          '| 阶段 / 卖方 / 方法 | 持平或提升 | 丢失正分成交 | 成交但非正分 | 其他价格/时间/结局差异 |',
          '|---|---:|---:|---:|---:|']
        for k,v in failures['counts'].items():
            lines.append(f"| {k} | {v.get('tie_or_gain',0)} | {v.get('lost_positive_deal',0)} | {v.get('agreed_nonpositive',0)} | {v.get('other_price_timing_or_outcome',0)} |")
        lines += ['',f'逐任务差值与轨迹索引：[failure_inventory.json]({OUT}/failure_inventory.json)。类别描述结果差异，不自动等同因果归因。']
    selection=read(OUT/'selection.json')
    if selection:
        lines += ['','## 开发结果与下一阶段','',f'进入独立确认的版本：**{selection["selected"] or "无；本轮开发未通过双卖方门槛"}**。', '',
           '| 版本 | Qwen 增益 | Llama 增益 | 通过开发门槛 |','|---|---:|---:|---|']
        for k,v in selection['candidates'].items():lines.append(f'| {k} | {v["deltas"]["primary"]:+.3f} | {v["deltas"]["unseen_seller"]:+.3f} | {v["passes"]} |')
    result=read(OUT/'analysis.json')
    if result:
        lines += ['','## 三 seed 独立确认','',f'达到本轮“已见两设置稳定优势”的预设门槛：**{result["stable_advantage_on_known_settings"]}**。','',
          '| 卖方 | BPG − OG | 场景聚类 95% CI | Holm p |','|---|---:|---|---:|']
        for b in ['primary','unseen_seller']:
            r=result['comparisons'][b+'/og'];lines.append(f'| {b} | {r["mean_delta"]:+.3f} | {r["exploratory_ci95"]} | {r["holm_p"]:.4f} |')
        lines += ['','这些任务/模型均已开发可见；三 seed 是重复验证，不构成未见任务泛化证明。']
    elif status.get('stage')=='complete_negative_development':
        lines += ['','**本轮未达成稳定超过 OG。** 已保留所有负结果，应据开发轨迹修订下一独立版本，不重跑或替换低分 seed。']
    elif status.get('stage')=='needs_attention':
        lines += ['','**运行异常，不能把未完成格子当负结果或已完成实验。**', '', '```',status.get('current',{}).get('error','查看 driver.log'),'```']
    else:lines += ['','**仍在运行，尚无本轮完整结论。**']
    lines += ['','## 证据与复现','',
      f'- [原始状态]({OUT}/status.json)',f'- [冻结设计]({OUT}/manifest.json)',
      f'- [完整实时报告]({ROOT}/docs/shared/2026-11-20_BPG动作修复与响应预测_流水线实时报告_CN.md)',
      f'- [修复实现]({ROOT}/framework/ap_action_repair_20261120.py)',
      '- 私有站点是标有核查时间的发布快照；此摘要为本轮本地实时结果，后台推进不会自动改变已发布网页。']
    tmp=DEST.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(DEST)
    payload=dict(updated_cst=status.get('updated_cst'),stage=status.get('stage'),diagnostic_selected_actions=diagrows)
    tmp=OUT/'compact_summary.json.tmp';tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2));tmp.replace(OUT/'compact_summary.json')
    return status.get('stage')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    while True:
        stage=summary()
        if not args.watch or stage in TERMINAL:break
        time.sleep(30)
