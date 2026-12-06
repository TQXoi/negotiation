"""Render the reviewed v2 offline results, without models or archive writes."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))


def build(audit_path,pdf=False):
    audit=json.loads(Path(audit_path).read_text());dest=Path(__file__).parent
    assert audit['gpu_calls']==0
    probes=audit['probes'];plan=(ROOT/'docs/slm_harness/ab_trust_region/PLAN_CN.md').read_text()
    text=['# AB-TrustRegion：12月6日审阅修复后的离线复验报告','',
        '**没有启动任何模型服务，没有新增 Dev16/Dev62/First-128 对局。**','',
        '本次以 93a990d 为修改基线。下表来自同版源码的预提交离线复验；最终干净 commit 上重新运行的完整证据为 `runs/slm_harness/ab_fusion_20261206/offline/offline_audit.json`，以其 git_commit/source_hashes 为准。文档提交不改变下列实验指标。','',
        f"离线总门禁：`gate_pass={str(audit['gate_pass']).lower()}`；模型调用：`gpu_calls=0`；历史 predictor 最大概率误差：`{probes['baseline_max_probability_error']}`。",'',
        '## 修复要点','',
        '- 细化终局阈值为9点/378粒子；惊喜度使用未阻尼接受率；无价格敌意/让步也进入 belief；正式报价或已被拒绝的旧口头价清空。',
        '- AB首轮唯一价格=.30B；后续双向走廊、顺风压顶与紧预算解锁；正则1.0；续演在有效封顶处持平，不清零。',
        '- natural_v2允许数量1和公开规格，仍禁止额外货币金额/私有预算；Direct支持Markdown标签与合法挂单上的裸DEAL。',
        '- 新增ab_trust_action、移除b_belief_prop_v2；4数值+4×2模型=12槽。Dev16后不自动启动Dev62。','',
        '## 48个固定状态：全量口径','',
        '48状态 × 6候选 × 3次原有响应 = 864。以下三组是预测器，不是整局策略成绩。baseline从冻结3741d8f加载；damping_action包含新网格和动作阻尼；damping_regex进一步加入价格＋立场规则。','']
    def metric_table(metrics):
        text.extend(['|性格|预测器|状态数|预测接受率|实测接受率|Brier|即时regret|',
                     '|---|---|---:|---:|---:|---:|---:|'])
        for persona in ('neutral','begging','insulting'):
            for name in ('baseline','damping_action','damping_regex'):
                r=metrics[persona+'/'+name]
                text.append(f"|{persona}|{name}|{r['states']}|{r['predicted'][0]:.4%}|{r['observed'][0]:.4%}|{r['brier']:.6f}|{r['immediate_choice_regret']:.6f}|")
    metric_table(probes['metrics'])
    text+=['','## R2+有卖方公开历史：准入口径','',
           f"共{probes['states_r2plus']}个状态。按审阅要求，只用R2+进行语义/立场后的准入检查；全量口径仍在上表保留。不是删除失败数据，也未按标签挑状态。",'']
    metric_table(probes['metrics_r2plus'])
    text+=['','|性格|Brier不劣|即时regret不劣|','|---|---|---|']
    for persona,checks in probes['persona_gates_r2plus'].items():
        text.append(f"|{persona}|{checks['brier_noninferior']}|{checks['regret_noninferior']}|")
    text+=['',f"insulting/regex预测接受率 <6%：{probes['insulting_acceptance_target_pass']}。",'',
           '三个性格的regex即时regret与baseline相同；Brier改善与低接受率目标通过不等于候选排序明显变好。insulting仍高于实测接受率；当前证据不足以证明整局收益，更不足以证明跨环境泛化。参数按审阅指定，没有以这些结果重新拟合或搜索。','',
           '## AB合成机制自检','',
           '|检查|实际值|是否通过|','|---|---|---|']
    c=audit['trust_region_checks']['checks']
    text.append(f"|R1无历史锚定|{c['r1_anchor']['action']}|{c['r1_anchor']['passed']}|")
    b=c['downward_braking'];text.append(f"|R2+顺风刹车|AB={b['action']['price']}, A-cap={b['a_cap']['price']}；区间[{b['region']['lo_dollar']},{b['region']['hi_dollar']}]|{b['passed']}|")
    b=c['unlocked_cap_continuation'];text.append(f"|R5，价格93，cap=.96|H1={b['h1']:.9f}；H6={b['h6']:.9f}|{b['passed']}|")
    text+=['','顺风检查手工设定低阈值高信心后验，只证明代码允许向下刹车，不证明真实卖方证据会自然产生该后验。所有合成状态独立于探针标签。','',
           '## 工程与归档核验','',
           '|检查|结果|','|---|---|']
    for title,key in [('Dev62提议回放','parser'),('Dev16补充提议回放','parser_dev16_supplement')]:
        p=audit[key];text.append(f"|{title}|{p['total']}条；旧失败{p.get('old_failure',0)}，恢复{p.get('old_failures_recovered',0)}，新失败率{p['failure_rate']:.2%}|")
    text.append(f"|A-cap复用|{audit['canonical_reuse']['verified']}对验证，0买方新调用|")
    a=audit['archive_integrity'];text.append(f"|旧Dev78归档|{a['files']}文件；unchanged={a['unchanged']}；大小/纳秒mtime核对，非全目录内容hash|")
    m=audit['matrix'];text.append(f"|新矩阵|{m['records']}记录，{m['reused']}复用，{m['new']}新局待审批|")
    text.append(f"|pytest|{audit['tests']['passed_count']}项通过；passed={audit['tests']['passed']}，returncode={audit['tests']['returncode']}；日志见offline/pytest.txt|")
    text+=['','测试覆盖受控JSON恢复、无价格立场、同价SELL保留立场、无重复更新、全状态reset、过期口头价、R1锚定、顺风下调、解锁续演、规格/预算安全、裸DEAL/Markdown恢复、12槽与R2+健康门禁、全八臂假客户端环境集成。','',
           '## 后续准入与尚需审阅之处','',
           '- 本轮只交付代码、测试和离线证据；不生成已批准的review文件。离线通过之后仍需Review & Plan Agent及操作者决定是否开始Dev16。',
           '- AB-action与B-v3不只差Planner：前者无regex、后者有regex。该组合架构对照按要求保留；regex干净增量来自AB-num−AB-action。',
           '- 立场阻尼采用指令最终stance_term公式；顺风压顶采用明确max(center/B,q75+.04)，且为单调报价和剩余回合保留余量。',
           '- Dev16健康门禁仅考核R2+核心四槽活跃度，至少一个核心槽reward≥A-cap；全部12槽完整，话术回退>35%仍拦截；人工审阅后再单独决定Dev62。',
           '- 旧根目录report.pdf保留8890c7f历史交接快照，本报告与新版PLAN是当前修订说明。','',
           '## 当前完整设计','',plan]
    source=dest/'REPORT_CN.md';source.write_text('\n'.join(text).rstrip()+'\n')
    if pdf:
        from experiments.slm_harness.report import export_pdf
        export_pdf(source,dest/'REPORT_CN.pdf')
    return source


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',default=str(ROOT/'runs/slm_harness/ab_fusion_20261206/offline/offline_audit.json'));p.add_argument('--pdf',action='store_true');a=p.parse_args()
    print(build(a.audit,a.pdf))
