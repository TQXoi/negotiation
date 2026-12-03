"""Read-only completion audit and human-readable report; never changes policies."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from framework import ap_information_ablation_20261119 as new
from framework import ap_reaction_repair_20261112 as old
RUN=ROOT/'runs/ap_information_ablation_20261119'
REPORT=ROOT/'docs/shared/2026-11-19_BPG信息来源消融与动作排名诊断_完成报告_CN.md'
NAMES={'og':'OG','uniform_static':'均匀 prior · 静态 BPG','uniform_online':'均匀 prior · 在线 BPG','prior_static':'历史 prior · 静态 BPG','prior_online':'历史 prior · 在线 BPG','prior_native_online':'历史在线 · 旧候选桥接'}

def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(l) for l in p.read_text().splitlines()]
def main():
 s=read(RUN/'status.json');stats=read(RUN/'analysis.json');dm=read(RUN/'diagnostics/manifest.json');da=read(RUN/'diagnostics/analysis.json')
 assert s['stage']=='complete' and s['completed']==s['planned']==532
 sources=read(RUN/'manifest.json')['sources']
 for p,h in sources.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
 prior_cache={};formal=defaultdict(list);bridge=0
 for jf in sorted(RUN.glob('formal_*_jobs.json')):
  for job in read(jf):
   path=Path(job['out']);assert (path/'passed.json').exists()
   rr=lines(path/'tasks.jsonl');assert len(rr)==14
   assert all(r['returncode']==0 and not r['summary'].get('error') for r in rr)
   formal[job['block'],job['arm']]+=rr
   for d in lines(path/'decisions.jsonl'):
    assert not d['oracle_used']
    if job['arm'].startswith('uniform') or job['arm']=='og':assert d['decision']['offline_artifacts']==[]
    if job['arm']=='prior_native_online':
     group=new.p.core.scenario_group(d['task'])
     if group not in prior_cache:prior_cache[group]=new.p.core.SellerModel(read(ROOT/'configs/wrapup_focus_20261102/artifacts'/f'seller_model_heldout_{group}.json')).prior()
     v=old.choose(dict(kind='adaptive',repair='bounded'),d['public_history'],d['pmax'],d['round'],d['horizon'],d['scale'],prior_cache[group])
     assert (v['action'],v['price'])==(d['decision']['action'],d['decision']['price'])
     bridge+=1
 assert len(formal)==12 and all(len(r)==42 for r in formal.values())
 for g in s['groups'].values():assert g['completed']==g['expected'] and g['invalid']==0
 assert da['completed_states']==da['planned_states']==6
 branch_count=0
 for state in dm['states']:
  assert read(RUN/'diagnostics'/state['id']/'replay_check/passed.json')['replay']
  for i in range(len(state['candidates'])):
   for seed in dm['rollout_seeds']:
    p=RUN/'diagnostics'/state['id']/f'candidate_{i}'/f'seed_{seed}'/'passed.json'
    r=read(p);assert r['prefix_verified'] and r['first_action_locked'];branch_count+=1
  group=new.p.core.scenario_group(state['task'])
  prior=new.p.core.SellerModel(read(ROOT/'configs/wrapup_focus_20261102/artifacts'/f'seller_model_heldout_{group}.json')).prior()
  dst=next(x for x in da['states'] if x['id']==state['id'])
  for src,pr in [('uniform',None),('prior',prior)]:
   for update in [False,True]:
    name=src+('_online' if update else '_static')
    d=new.choose(dict(kind='adaptive',update=update),state['public_history'],state['budget'],state['round'],scale=state['scale'],prior=pr)
    pred=state['predictions'][name];i=pred['preferred_index']
    hit=[j for j,c in enumerate(state['candidates']) if (c['action'],c['price'])==(d['action'],d['price'])]
    dst['evaluators'][name].update(gated_diagnostic_index=i if pred['predicted_advantages'][i]>=.25 else 0,
      actual_bounded_action={k:d[k] for k in ['action','price','policy']},actual_bounded_matching_index=hit[0] if hit else None)
 assert branch_count==54
 audit=dict(updated_cst=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),completed_cst=s['updated_cst'],formal=504,smoke=28,branches=54,replay_checks=6,
  source_hashes_verified=len(sources),native_bridge_decisions_verified=bridge,invalid=0,diagnostics=da,
  caveat='Diagnostic candidates differ from bounded candidate bank. Argmax ignores deployment gain gate; gated index and actual bounded first action are shown separately. Continuations are OG, not continued BPG replanning.')
 (RUN/'completion_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
 files=[RUN/x for x in ['manifest.json','status.json','analysis.json','completion_audit.json','duplicate_checks.json','offline_state_replay.json','diagnostics/manifest.json','diagnostics/analysis.json']]
 evidence=dict(snapshot_cst=audit['updated_cst'],experiment_completion_cst=s['updated_cst'],files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])
 (ROOT/'docs/shared/2026-11-19_BPG消融完成_证据索引.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
 out=['# BPG 信息来源消融与动作排名诊断：完成报告','',f'实验完成：{s["updated_cst"]}（北京时间）。核查：{audit["updated_cst"]}。','',
 '**结论：这轮完整结果仍不支持 BPG 整体超过 OG；但真实分支续局已经找到可改善 OG 的局部动作机会，下一步必须解决识别、候选覆盖和动作执行之间的失配。**','',
 '## 1. 完成了什么','',
 f'504 局正式实验 + 28 局协议检查全部有效；6 个固定状态 × 2–4 个候选 × 3 个后续 seed，共 54 条真实续局全部完成。另有 6 次零推理完整历史重放检查。532+54=586 条新实验执行记录，不是 586 个独立任务；6 次历史重放单独列出。',
 f'已重新核对 {len(sources)} 个源文件哈希、所有正式任务 passed 记录、免拟合分支 offline_artifacts=[]，并将旧候选桥接组全部 {bridge} 个真实决策交给旧实现重算，动作与价格完全一致。两种卖方的重复 OG 检查都通过。','',
 '正式设置：Qwen3-14B 买方；Qwen3-14B / Llama-3.1-8B 卖方；14 个已见一买多卖任务 × 3 seed，每格 42 局。Seed 为 2026111901、2026111902、2026111903。Task1–4 合并为一簇，共 11 场景簇。Llama 已是开发可见卖方，新 seed 不等于未见模型盲测。','',
 '## 2. 全部方法的同批结果','',
 'BuyerScore 越高越好，含所有有效局；成交但得分非正与执行错误分开统计。以下不混用旧批次的 OG。','',
 '| 方法 | 离线历史标签 | Qwen 分数 | 相对 OG | Llama 分数 | 相对 OG |','|---|---|---:|---:|---:|---:|']
 for arm,name in NAMES.items():
  q=s['groups']['formal/primary/'+arm]['mean'];l=s['groups']['formal/unseen_seller/'+arm]['mean']
  out.append(f'| {name} | {"有" if arm.startswith("prior") else "无"} | {q:.3f} | {q-s["groups"]["formal/primary/og"]["mean"]:+.3f} | {l:.3f} | {l-s["groups"]["formal/unseen_seller/og"]["mean"]:+.3f} |')
 out+=['','预指定主比较是均匀在线 BPG − OG：','', '| 卖方 | 差值 | 探索性场景聚类 95% CI | 两项主比较 Holm p |','|---|---:|---|---:|']
 for block,name in [('primary','Qwen'),('unseen_seller','Llama')]:
  c=stats['comparisons'][block+'/uniform_online-vs-og'];out.append(f'| {name} | {c["mean_delta"]:+.3f} | [{c["exploratory_ci95"][0]:.3f}, {c["exploratory_ci95"][1]:.3f}] | {c["holm_p"]:.4f} |')
 out+=['','**免训练在线版在 Qwen 基本持平，在 Llama 显著退步。** 不能将均匀静态版 Qwen +2.329 的描述性均值写成预注册胜利，也不能据此称等效或跨模型有效。','',
 'Llama 的主要可观察差别是成交减少：OG 31/42 成交、30/42 正分；均匀在线 BPG 20/42 成交、18/42 正分。因此损失不只是成交价格稍差，也包括 11 局成交数量差；这仍是聚合描述，不是完整失败因果分解。','',
 '## 3. 训练与在线更新的结论','',
 '不提前拟合已经可运行，但性能问题未解决。均匀静态 / 在线 BPG 不读取历史训练标签或拟合产物；它们仍使用人工网格、响应假设、策略和门槛，不是“完全没有先验”。历史组只取旧 Qwen 自博弈、排除当前场景的底价分布，不新增 LLM 训练，但仍属于额外离线监督。','',
 '主四组在相同公开状态下使用相同候选构造。静态组关闭 posterior 和确认率更新，所有组仍等待两次公开反馈并使用 5% 加速限制、0.25 预测增益门槛和共享 generator。额外旧候选桥接组用于检验候选构造变化。','',
 '| 消融差值 | Qwen | Llama |','|---|---:|---:|']
 for aa,bb,title in [('uniform_online','uniform_static','均匀 prior：在线 − 静态'),('prior_online','prior_static','历史 prior：在线 − 静态'),('prior_static','uniform_static','静态：历史 − 均匀'),('prior_online','uniform_online','在线：历史 − 均匀'),('prior_native_online','prior_online','旧候选 − 共同候选')]:
  c=[stats['comparisons'][b+'/'+aa+'-vs-'+bb]['mean_delta'] for b in ['primary','unseen_seller']];out.append(f'| {title} | {c[0]:+.3f} | {c[1]:+.3f} |')
 out+=['','这些十项次要检验经单独 Holm 校正后均未达到 .05。部分 bootstrap 区间排除零，但不等同于经多重校正的检验通过。整体上，没有发现“需要历史 prior 才能工作”的支持；也不能证明历史 prior 与均匀 prior 等效。在线更新没有显示稳定收益。','',
 '旧受限版在此前三 seed 上 Llama 51.831 vs OG 50.284，本轮同实现桥接却为 28.300 vs 57.166。完整桥接决策已重算一致；这说明先前小幅均值优势未被这轮复核支持。两轮请求缓存与 seeds 不同，不能仅凭分差进一步归因于模型漂移或单个代码问题。','',
 '## 4. 固定状态：哪些动作真的能改进 OG','',
 '从两组固定历史 OG 开发 seed 中按规则选择六个状态。独立官方环境完整重放相同前缀，锁定一个首动作，之后所有买方回调都采用 OG，调用真实卖方到终局。隐藏底价只用于诊断分层和官方评分，不输入策略。','',
 '| 卖方 / 状态 | OG 续局均值 | 关键替代动作续局均值 | 相对 OG | 说明 |','|---|---:|---:|---:|---|']
 picks=[(0,2,'Qwen 正常拒绝','保护性提高报价','四种评估器都误选；真实均值下降'),(1,2,'Qwen 接受后涨价','保护性提高报价','OG 更好；历史静态评估器误选'),(2,2,'Qwen 低价风险','保护性提高报价','四种评估器都识别到机会，但实际受限 planner 首动作仍是 OG'),(3,2,'Llama 正常拒绝','小幅加快报价','实际四组受限 planner 首动作均匹配该候选'),(4,1,'Llama 接受后涨价','明确提出高于当前 ask 的价格','在线评估器漏掉机会；实际四组首动作均维持 OG'),(5,2,'Llama 低价风险','提前接受当前报价','实际四组首动作匹配；该动作后的 OG 续局最终取得正分')]
 for si,i,title,action,note in picks:
  state=da['states'][si];v=state['actual'];out.append(f'| {title} | {v[0]["mean"]:.3f} | {v[i]["mean"]:.3f}（{action}） | {v[i]["mean"]-v[0]["mean"]:+.3f} | {note} |')
 out+=['','Llama 正常拒绝时，稍慢报价也达到 81.690（OG 28.509）；低价风险时，更高保护报价达到 89.835，优于提前接受的 85.826。全部候选、逐 seed 分数、四种预测和原始路径见证据 JSON；表格不是只保留正案例。','',
 '**如何理解“找到优势点”：** 在特定公开状态改变动作、随后转 OG，确实存在更好的真实结果；其中两类状态的当前 BPG 首动作与有收益的候选一致。这是局部动作价值证据，既不是完整 BPG 持续重规划的胜率，也不是部署中可使用私有底价的规则。','',
 '## 5. 为什么局部机会没有变成整体优势','',
 '第一，候选覆盖与动作转换存在缺口。在 Qwen 低价风险案例，诊断评估器选提高报价，但实际 planner 的首动作仍接受 20,000；在 Llama 持续改价案例，实际也维持接受。诊断显式 OFFER 与完整策略候选的“计划报价达到 ask 就 ACCEPT”转换不相同。旧 quantile 保护还可能被 5% 上限过滤。需要检查候选最终执行动作，而不仅看路径或 Q 值。','',
 '第二，排序本身也会错。Qwen 正常拒绝案例里四种评估器都预测提高报价更好（+0.649/+0.867/+3.881/+5.493），真实收益却 -2.181。历史 prior 没有修正这一错误。','',
 '第三，原始 argmax 不等于实际选中。诊断先比较动作排名，未应用部署的 .25 门槛；Llama 正常拒绝时均匀在线对稍慢动作的预测增益约 .19，门槛会保留 OG。完成审计同时列出 raw argmax、加门槛的结果和完整 bounded planner 的真实首动作，三者不能混用。','',
 '第四，诊断使用一次动作 + 固定 OG 后续；正式 BPG 每轮重新规划，且评分近似单卖方线程，官方环境包含其他卖方。局部成功不能自动外推成完整轨迹成功。六个状态属于目的性机制样本，只有三次重复，经验最优仍有噪声；不能把挑选状态的平均增益当总体效果。','',
 '## 6. 下一步：聚焦 BPG，而不是继续扩散 benchmark','',
 '1. **先修候选的最终动作语义。** 允许在公开证据支持时把“更高价格 OFFER”保留为独立动作，不能无条件转成接受当前 ask；同时保留 OG 和正常报价条件下的反面案例。',
 '2. **比较短程预测与完整路径重规划。** 先固定首动作后转 OG，测验局部有效动作能否稳定被识别；不要立即把更多长程搜索叠到尚不准确的评估器上。',
 '3. **分离接受／有效成交／确认后的改价。** 对连续接受失败使用公开反馈约束；部署 gate 不能依赖隐藏底价或卖方模型名字。优先修模型与行动衔接，不先增加离线训练。',
 '4. **冻结下一版，再做独立复核。** 先在开发状态验证候选覆盖、错误提高报价和接受循环，再以新 seed 完整比较 BPG、OG 与静态 BPG；真正未见任务／模型另行留出。这些修改尚未实现或运行，不能写成新成果。','',
 '## 7. 当前可以向老师汇报的 story','',
 '“BPG 能在不提前拟合的情况下运行，但显式预测还没有稳定提高总体收益。我们用同候选信息消融发现，历史 prior 不是可靠的优势来源，在线更新在部分设置反而有害。真实固定状态续局证明，OG 确实存在可改善的局部决策；当前瓶颈是 BPG 是否能识别这些状态、保留正确动作，并避免在其他状态误改策略。我们的下一版要围绕这个可检验的 belief-to-action 接口完成，而不是把已有失败结果包装成通用领先。”','',
 '这轮证据足以开展明确的方向讨论；还不足以支持“免训练、跨卖方稳定超过 OG”的论文主张。','',
 '## 8. 代码与证据','',
 f'- [完整实验配置与源文件 hash]({RUN}/manifest.json)',f'- [完成状态与所有组均值]({RUN}/status.json)',f'- [预指定统计分析]({RUN}/analysis.json)',f'- [完整状态诊断与动作审计]({RUN}/completion_audit.json)',f'- [诊断原始逐 seed 结果]({RUN}/diagnostics/analysis.json)',
 f'- [受控 planner]({ROOT}/framework/ap_information_ablation_20261119.py)',f'- [实验控制器]({ROOT}/tools/run_ap_information_20261119.py)',f'- [真实环境分支]({ROOT}/framework/ap_counterfactual_20261119.py)',f'- [完成报告生成器]({Path(__file__).resolve()})','',
 'Marketplace 没有本轮新增结果，五组对比仍未完成；本轮也没有新增 SimpleEnv/Arena/ANL/RL baseline。旧报告仍保留为历史快照，不冒充最新进度。']
 REPORT.write_text('\n'.join(out)+'\n');print(json.dumps({k:v for k,v in audit.items() if k!='diagnostics'},ensure_ascii=False))
if __name__=='__main__':main()
