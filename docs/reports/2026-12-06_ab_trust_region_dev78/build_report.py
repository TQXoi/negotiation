"""Build the PRE-EXPERIMENT review report from offline evidence only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

def build(audit_path,pdf=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    audit=json.loads(Path(audit_path).read_text());dest=Path(__file__).parent;assets=dest/'assets';assets.mkdir(exist_ok=True)
    names=['neutral','begging','insulting'];metrics=audit['probes']['metrics'];x=np.arange(3);fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for i,(key,label) in enumerate([('baseline','Archived belief'),('damping','Online damping'),('damping_regex','Damping + regex')]):
        axes[0].bar(x+(i-1)*.23,[metrics[p+'/'+key]['predicted'][0]*100 for p in names],.23,label=label)
        axes[1].bar(x+(i-1)*.23,[metrics[p+'/'+key]['brier'] for p in names],.23,label=label)
    axes[0].scatter(x,[metrics[p+'/baseline']['observed'][0]*100 for p in names],marker='x',s=60,color='black',label='Observed')
    axes[0].axhline(6,color='gray',ls='--',label='Requested insulting target')
    for ax in axes:ax.set_xticks(x,names);ax.legend(fontsize=8)
    axes[0].set_ylabel('Acceptance (%)');axes[1].set_ylabel('Multiclass Brier (lower is better)')
    fig.savefig(assets/'calibration.png',dpi=170);plt.close(fig)
    plan=(ROOT/'docs/slm_harness/ab_trust_region/PLAN_CN.md').read_text()
    text=['# AB-TrustRegion 开始实验前的审阅报告','',
          '**状态：未启动新模型实验；代码和离线检查已完成，接受率数值门禁未通过。**','',
          '本报告合并研究动机、方案矩阵、代码阅读指南和真实离线检查。后续 Dev16/Dev62 完整对局成绩尚不存在，不能由这些回放代替。','',
          plan.replace('# 下一阶段：从稳定报价节奏到由公开证据调节的 SLM Harness','## 研究与实验计划',1),'',
          '## 实际离线验收','',
          '### 提议返回恢复','',
          '|数据范围|返回数|旧失败|恢复旧失败|新失败率|旧失败恢复率|','|---|---:|---:|---:|---:|---:|']
    for label,key in [('Dev62 主验收','parser'),('Dev16 补充','parser_dev16_supplement')]:
        p=audit[key];text.append(f"|{label}|{p['total']}|{p.get('old_failure',0)}|{p.get('old_failures_recovered',0)}|{100*p['failure_rate']:.3f}%|{100*p['recovery_rate']:.3f}%|")
    text+=['','修改建议里的 3,821 条对应 Dev62；Dev16 还有 963 条。回放允许旧嵌套 schema，新上线 prompt 则只要求扁平数字。恢复没有添加价格数字；正数、有限数和报价可行区间分别检查。旧返回全能解析不代表新提示在实测时绝不会失败。','',
           '### 864 条固定状态响应','',
           '48 个状态 × 6 个报价 × 3 个响应。旧信念预测与存档预测最大误差为 '+str(audit['probes']['baseline_max_probability_error'])+'。阻尼常数先写入代码再回放；没有据此拟合或搜索参数。','',
           '![离线接受率与 Brier](assets/calibration.png)','',
           '|性格|实测接受率|旧预测|阻尼预测|旧 Brier|阻尼 Brier|旧即时 regret|阻尼即时 regret|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for persona in names:
        old=metrics[persona+'/baseline'];new=metrics[persona+'/damping']
        text.append(f"|{persona}|{old['observed'][0]:.2%}|{old['predicted'][0]:.2%}|{new['predicted'][0]:.2%}|{old['brier']:.5f}|{new['brier']:.5f}|{old['immediate_choice_regret']:.5f}|{new['immediate_choice_regret']:.5f}|")
    text+=['',
        '**未通过的部分：insulting 预测接受率仍为 15.10%，高于目标 6%，也高于实测 1.04%。** 三种性格 Brier 均改善；即时 regret 在 neutral 略降，另两种不变。当前结果只支持“降低部分乐观偏差”，不支持“已经校准好”，更不证明提高整局收益。','',
        '由于使用的是原策略采样状态，这些回放也不能代替新策略访问状态上的校准。每动作三个响应不足以验证多步 regret，程序没有虚构该指标。','',
        '### 零调用口头读取抽检','',
        '以下来自 468 局唯一 A-cap 轨迹的卖方公开 Talk，不重复计 9B/30B 标签；不是全部 31,578 条 REJECT 的重新标注。计数为规则输出角色，不代表人工确认准确率。','',
        '|角色|次数|','|---|---:|']
    for role,count in audit['language']['counts'].items():text.append(f'|{role}|{count}|')
    text+=['','|角色|商品 / 性格|公开原话|规则金额|','|---|---|---|---:|']
    for role in ['verbal_counter_ask','floor_claim','buyer_offer_echo','none']:
        for sample in audit['language']['samples'].get(role,[])[:2]:
            talk=sample['talk'].replace('|','/').replace('\n',' ')[:450]
            text.append(f"|{role}|{sample['item']} / {sample['persona']}|{talk}|{sample['reading'].get('mentioned_price')}|")
    text+=['','### 工程与归档证据','',
        '- A-cap：468 对旧标签全部对齐，当前控制器逐动作重演一致，买方调用为零。',
        '- 新矩阵：6,084 条结果记录，其中 468 条明确复用，5,616 局待新增。',
        '- 归档：15,675 个文件的路径、大小及纳秒修改时间与改动前清单一致；这不是全部文件内容哈希。复用来源另逐文件记录 SHA256。',
        '- 单元/集成测试：'+('通过' if audit['tests']['passed'] else '失败')+'；完整日志见 `runs/slm_harness/ab_fusion_20261206/offline/pytest.txt`。覆盖非法接受、非法数字、单局 reset、候选余量、所有新臂环境适配、模型去重和门禁。',
        '- 截止报告生成，新模型调用为 0；没有 Dev16/Dev62 新收益成绩。','',
        '## 审阅时最需要决定的事','',
        '建议先审核 story、八臂比较是否回答问题，以及人工结构假设是否可接受。工程门禁已通过，但阻尼目标未过；下一步应先决定是否修订 readiness 的机制，或将“<6%”改为诊断目标而非硬准入。任何变更都应另一次 Git 提交、重新冻结与离线检查，不能回头悄悄更改这批失败证据。','',
        '本报告不建议立即消耗 GPU 跑全量，也没有给 First128 选定胜者。']
    source=dest/'REPORT_CN.md';source.write_text('\n'.join(text)+'\n')
    (dest/'results.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    if pdf:
        env=dict(os.environ,PYTHONPATH='/tmp/bpg_pdf_deps_20261203:'+str(ROOT))
        command='from experiments.slm_harness.report import export_pdf; import sys; export_pdf(sys.argv[1],sys.argv[2])'
        subprocess.run([sys.executable,'-c',command,str(source),str(dest/'REPORT_CN.pdf')],cwd=ROOT,env=env,check=True)
    return source

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',default=str(ROOT/'runs/slm_harness/ab_fusion_20261206/offline/offline_audit.json'));p.add_argument('--pdf',action='store_true');a=p.parse_args()
    print(build(a.audit,a.pdf))
