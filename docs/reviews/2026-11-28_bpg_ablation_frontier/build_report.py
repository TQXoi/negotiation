"""Read-only aggregation of saved artifacts; emits Chinese report and offline UI."""
import collections
import hashlib
import html
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PILOT=ROOT/'runs/component_ablation_20261128/online_pilot'
FRONT=ROOT/'runs/frontier_smoke_20261128'
LABELS={'z3_full':'完整 Z3','z3_no_prior':'去掉成本 prior','z3_no_schedule':'去掉时间曲线','z3_no_prior_no_schedule':'同时去掉 prior 与曲线','z3_no_language':'去掉语言信号','z3_no_action_signal':'去掉动作反馈','z3_frozen_belief':'冻结 belief 更新','z3_no_risk':'去掉风险机制组','z3_no_early_accept':'去掉提前接受','z3_no_min_step':'去掉最小让步幅度','z3_no_belief_bounds':'去掉 belief 价格边界','z3_no_terminal_accept':'去掉末轮接受规则','z3_template_generator':'模板替代 Generator','z3_skeleton_only':'仅曲线与保留规则','og_narrator_v2':'OG 对照'}

def main():
    evidence=[]
    def read(path):
        raw=path.read_bytes();evidence.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest()))
        return raw.decode()
    metrics={}
    all_rows=[]
    for persona in ('neutral','unyielding'):
        data={}
        for arm in LABELS:
            path=PILOT/persona/'online'/f'{arm}_episodes.jsonl'
            rows=[json.loads(l) for l in read(path).splitlines()] if path.exists() else []
            if not rows:continue
            all_rows+=rows
            data[arm]=dict(n=len(rows),reward=sum(r['reward'] for r in rows)/len(rows),
                           deals=sum(r['status']=='deal' for r in rows),
                           invalid=sum(r['buyer_format_violation'] or r['buyer_overshoot'] for r in rows),
                           rounds=sum(r['rounds'] for r in rows)/len(rows))
        metrics[persona]=data
    events=[json.loads(l) for l in read(FRONT/'calls.jsonl').splitlines()]
    done=[e for e in events if e['event']=='completed']
    usage={k:sum(e['usage'].get(k,0) for e in done) for k in ('input_tokens','cached_input_tokens','output_tokens','reasoning_output_tokens')}
    usage.update(attempts=sum(e['event']=='reserved' for e in events),successful=len(done),cap=24,
                 max_input=max(e['usage']['input_tokens'] for e in done),max_output=max(e['usage']['output_tokens'] for e in done))
    usage['api_equivalent_usd']=(usage['input_tokens']-usage['cached_input_tokens'])*2e-6+usage['cached_input_tokens']*.1e-6+usage['output_tokens']*10e-6
    states=[]
    for state in ('neutral_r1','neutral_r3','neutral_r5','unyielding_r3','unyielding_r5'):
        states.append(dict(id=state,**{mode:json.loads(read(FRONT/f'{state}_{mode}.json')) for mode in ('bpg','direct')}))
    probe=json.loads(read(FRONT/'seller_probe.json')) if (FRONT/'seller_probe.json').exists() else None
    complete=(PILOT/'DONE.json').exists() and len(all_rows)==120
    result=dict(complete=complete,episodes=len(all_rows),labels=LABELS,metrics=metrics,usage=usage,states=states,probe=probe,
                cleanup=json.loads((PILOT/'cleanup.json').read_text()) if (PILOT/'cleanup.json').exists() else None)
    (HERE/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    (HERE/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    lines=['# BPG 消融与前沿模型：本轮结果','',f'整局 pilot：{len(all_rows)}/120 局；'+('已完成。' if complete else '运行中，以下为暂存结果。'),'',
           '**证据范围：本轮是 4 个 automotive 商品的 pilot，不支持总体优劣或显著性结论。前沿模型部分没有完整在线对局。**','',
           '## 整局组件消融','', '| 配置 | neutral reward / 成交 | unyielding reward / 成交 |','|---|---:|---:|']
    for arm,label in LABELS.items():
        vals=[]
        for persona in metrics:
            m=metrics[persona].get(arm)
            vals.append(f"{m['reward']:.3f} / {m['deals']}/{m['n']}" if m else '待完成')
        lines.append(f'| {label} (`{arm}`) | '+ ' | '.join(vals)+' |')
    lines+=['','2×2 交互项（full − no_prior − no_schedule + no_both）：']
    for persona,ms in metrics.items():
        keys=['z3_full','z3_no_prior','z3_no_schedule','z3_no_prior_no_schedule']
        if all(k in ms for k in keys):
            v=[ms[k]['reward'] for k in keys]
            lines.append(f"- {persona}: {v[0]-v[1]-v[2]+v[3]:+.3f}；每格仅 4 局，不能作统计推断。")
    lines+=['',f"invalid / overbudget 合计 {sum(r['buyer_format_violation'] or r['buyer_overshoot'] for r in all_rows)} 局。卖家沿用原环境监管逻辑；整局日志没有单独的原始卖家 fallback 计数，不能据此宣称 fallback 为零。",'',
            '## 前沿模型：同状态 BPG vs direct','','| 状态 | BPG 报价 | direct 报价 |','|---|---:|---:|']
    for s in states:lines.append(f"| {s['id']} | {s['bpg']['action']['price']:.2f} | {s['direct']['action']['price']:.2f} |")
    lines+=['','BPG 有 4/5 次报价高于 direct，1/5 相同；这不是胜率、收益提升或更优策略的证据。五个状态来自同一商品，所有动作均为合法 OFFER。BPG 的输出区分了公开证据与未知成本；本轮尚未检验 belief 的概率校准。', '',
            f"用量：{usage['attempts']}/24 次尝试，{usage['successful']} 次成功；input {usage['input_tokens']:,}、output {usage['output_tokens']:,} tokens（其中报告 reasoning {usage['reasoning_output_tokens']}）；单次最大 input {usage['max_input']}、output {usage['max_output']}。按公开 API 单价折算约 US${usage['api_equivalent_usd']:.4f}，**不是订阅实际账单**。保留剩余 3 次，不继续消耗。",'']
    if probe:
        records=probe['records']
        lines+=['## 独立 30B 的即时回应探测','','| 状态 | 方法 | 买家价 | 卖家即时动作 | 卖家价 |','|---|---|---:|---|---:|']
        for r in records:lines.append(f"| {r['state_id']} | {r['mode']} | {r['buyer_price']:.2f} | {r['seller_action']['action']} | {r['seller_action']['price']} |")
        lines+=['',f"即时成交 {sum(r['immediate_deal'] for r in records)}/{len(records)}；环境修改原始卖家回复 {sum(r['regulated'] for r in records)}/{len(records)}。这些只是一次回应；未继续的状态不能记成整局 no-deal，更不能用原轨迹结局给新动作评分。",'']
    lines+=['## 当前判断与下一步','','本轮没有支持“前沿模型直接 BPG 已经很好”的证据。它可以遵守接口并在没有外部 prior/数值策略的条件下作出决策，但对这个高成本商品仍多次提出低于真实成本的价格（真实成本仅用于事后分析，没有进入前沿提示词）。完整对局、独立商品和概率校准仍未验证。', '',
            '组件 pilot 中完整 Z3 并非所有条件下最优，不能因历史均值较好就把每条手工规则视为必要。由于每组只有 4 个商品、1 个 rollout，差异混合了商品特性、随机卖家响应与组件作用；下一步优先扩展 prior×曲线四组，再复核语言、动作信号、提前接受、Generator 等较大差异。应重新运行配对实验，而非挑本轮最高配置当成定论。','',
            '完整设计、消融精确定义、预算边界和复现实验入口见 [DESIGN_CN.md](DESIGN_CN.md)。原始结果目录为 `runs/component_ablation_20261128/` 与 `runs/frontier_smoke_20261128/`，来源哈希在 `evidence.json`。','']
    (HERE/'REPORT_CN.md').write_text('\n'.join(lines))
    payload=json.dumps(result,ensure_ascii=False).replace('<','\\u003c')
    report=html.escape('\n'.join(lines));design=html.escape((HERE/'DESIGN_CN.md').read_text())
    page=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BPG 消融与前沿模型 · 实验核对</title>
<style>:root{font-family:system-ui,"Noto Sans CJK SC",sans-serif;color:#192d3b;background:#f2f5f5}body{margin:0}main{max-width:1160px;margin:auto;padding:36px 22px}h1{font-size:32px;margin:8px 0}h2{font-size:22px}p{line-height:1.8}.tag{color:#087d72;font-size:13px;letter-spacing:2px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:24px 0}.card,section{background:white;border:1px solid #dbe4e5;border-radius:14px;padding:22px;margin-bottom:18px}.big{display:block;font-size:32px;color:#087d72;font-weight:700}.warn{border-left:4px solid #dc9757;background:#fff5e9;padding:14px 18px}label{margin-right:20px}select{padding:8px;border-radius:6px;border:1px solid #a6b9bc;background:white}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:11px 8px;border-bottom:1px solid #e5ebed}th{color:#58717b}td.num{font-variant-numeric:tabular-nums}.track{height:8px;background:#e8f0ef;border-radius:8px;min-width:100px}.fill{height:8px;background:#129788;border-radius:8px}.rowfull{background:#eef9f6}.compare{display:grid;grid-template-columns:1fr 1fr;gap:18px}.note{color:#61747c;font-size:13px}.box{background:#f6f8f8;border-radius:10px;padding:16px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6}pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.7;font-family:inherit;font-size:14px}summary{cursor:pointer;font-weight:600;padding:10px 0}a{color:#087d72}.scroll{overflow:auto}@media(max-width:700px){.cards,.compare{grid-template-columns:1fr}main{padding:18px 12px}h1{font-size:25px}}</style>
<main><div class="tag">BPG RESEARCH / 2026.11.28</div><h1>拆开组件，再看框架的作用</h1><p>成本 prior 与手工让步规则消融 · 无外部 prior 的前沿模型 B–P–G · 同模型直接决策对照</p><div class="warn">本页只报告真实保存结果。4 个商品的 pilot 不代表总体效果；固定状态决策与一次卖家回应不等于完整对局收益。</div>
<div class="cards"><div class="card"><span class="big" id="episodes"></span>整局消融完成数 / 120</div><div class="card"><span class="big" id="calls"></span>订阅调用尝试 / 24</div><div class="card"><span class="big">5 × 2</span>公开状态 × 前沿模型方法</div></div>
<section><h2>01 / 组件消融：整局 pilot</h2><p class="note">每组 4 商品、1 rollout；独立 Qwen3-30B，6 轮上限。各组本轮输出限制相同，不与历史 4000-token 主表合并。</p><label>卖家 <select id="persona"><option value="neutral">Neutral</option><option value="unyielding">Unyielding</option></select></label><label>图示 <select id="metric"><option value="reward">平均 Reward</option><option value="rate">成交率</option></select></label><div class="scroll"><table><thead><tr><th>配置</th><th>Reward</th><th>成交</th><th>相对完整 Z3</th><th>指标图</th></tr></thead><tbody id="rows"></tbody></table></div><p class="note">数值差异不附带显著性结论。去掉时间曲线仍保留固定开价及其他规则；只有前沿模型配置彻底移除了数值控制器。</p></section>
<section><h2>02 / 同状态：BPG 与直接决策</h2><label>公开状态 <select id="state"></select></label><p class="note">原对局历史保持不变，两种方法独立决策；不是逐轮接续。BPG 每次 3 个调用，direct 每次 1 个调用，尚未控制计算预算差异。</p><div class="compare"><div><h3>Belief → Planner → Generator</h3><div id="bpg" class="box"></div></div><div><h3>Direct</h3><div id="direct" class="box"></div></div></div><details><summary>检查该状态的公开输入</summary><pre id="public"></pre></details></section>
<section><h2>03 / 用量与结论边界</h2><p id="usage"></p><p>目前可以确认接口可行、组件干预生效。尚不能确认前沿模型 BPG 收益更好；5 个状态都来自同一商品，即时回应探测也不能替代完整对局。</p><p class="note">服务属于本项目：GPU 3 / 8068；他人的 Qwen3.5-9B 未被用于生成。订阅模型使用本机登录，prompt 有硬字节上限，实际 token 另行审计。无服务端 max_output_tokens 保证。</p><p id="cleanup" class="note"></p></section>
<section><details><summary>完整中文结果报告</summary><pre>__REPORT__</pre></details><details><summary>设计、14 项配置定义与复现入口</summary><pre>__DESIGN__</pre></details><p><a href="REPORT_CN.md">结果报告</a> · <a href="DESIGN_CN.md">实验设计</a> · <a href="results.json">结构化数据</a> · <a href="evidence.json">证据哈希</a></p></section></main>
<script id="data" type="application/json">__DATA__</script><script>
const d=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);
$('episodes').textContent=d.episodes;$('calls').textContent=d.usage.attempts;
function table(){const m=d.metrics[$('persona').value],base=(m.z3_full?m.z3_full.reward:0);$('rows').replaceChildren();Object.entries(d.labels).forEach(([key,label])=>{const x=m[key];if(!x)return;const tr=document.createElement('tr');if(key==='z3_full')tr.className='rowfull';const delta=x.reward-base;[label,x.reward.toFixed(3),`${x.deals}/${x.n}`,(delta>=0?'+':'')+delta.toFixed(3)].forEach(t=>{const td=document.createElement('td');td.textContent=t;tr.append(td)});const td=document.createElement('td'),track=document.createElement('div'),fill=document.createElement('div');track.className='track';fill.className='fill';fill.style.width=100*Math.max(0,Math.min(1,$('metric').value==='reward'?x.reward:x.deals/x.n))+'%';track.append(fill);td.append(track);tr.append(td);$('rows').append(tr)})}
d.states.forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=s.id;$('state').append(o)});
function state(){const s=d.states[Number($('state').value)];for(const mode of ['bpg','direct']){const x=s[mode],a=x.action;let text=`${a.action.toUpperCase()} $${a.price}\n\n`;if(mode==='bpg')text+='证据：'+x.trace.belief.evidence+'\n\n不确定性：'+x.trace.belief.uncertainty+'\n\n决策摘要：'+x.trace.plan.decision_summary+'\n\n';text+='公开话术：\n'+(a.raw.split('Talk:')[1]||'').split('Action:')[0].trim();const p=d.probe&&d.probe.records.find(r=>r.state_id===s.id&&r.mode===mode);if(p)text+='\n\n独立 30B 的一次回应：'+p.seller_action.action+(p.seller_action.price===null?'':' $'+p.seller_action.price);$(mode).textContent=text}$('public').textContent=JSON.stringify(s.bpg.trace.public_state,null,2)}
$('persona').onchange=table;$('metric').onchange=table;$('state').onchange=state;table();state();
$('usage').textContent=`${d.usage.successful} 次成功推理，累计 input ${d.usage.input_tokens.toLocaleString()} / output ${d.usage.output_tokens.toLocaleString()} tokens。API 单价等值约 US$${d.usage.api_equivalent_usd.toFixed(4)}，不是订阅账单；另有一次请求前配置失败，保留在总次数内。`;
$('cleanup').textContent=d.cleanup?'本次独立服务已停止，GPU 锁已释放。':'独立服务仍在本次 pilot 生命周期内；以原始 cleanup.json 为准。';
</script></html>'''
    page=page.replace('__DATA__',payload).replace('__REPORT__',report).replace('__DESIGN__',design)
    (HERE/'汇报.html').write_text(page)
    print(json.dumps(dict(episodes=len(all_rows),complete=complete,frontier_attempts=usage['attempts'],output=str(HERE)),ensure_ascii=False))

if __name__=='__main__':main()
