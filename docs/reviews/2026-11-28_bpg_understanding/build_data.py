"""Build the local review from existing results. Read-only toward research inputs; no model calls."""
from pathlib import Path
import json, hashlib, runpy, statistics, re, html, math
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
chars = ['neutral', 'begging', 'insulting', 'unyielding']
analysis = runpy.run_path(str(ROOT/'tools/analyze_simple_baselines_20261126.py'), run_name='review_loader')
checks=[]; count=0; baseline={}
for stage in ['r0','r1']:
    saved=json.loads((ROOT/f'runs/simple/baselines_20261126/baseline_table_{stage}.json').read_text())
    cfg, raw=analysis['load'](stage)
    for (char,arm), grouped in raw.items():
        assert len(grouped)==128
        rows=[r for group in grouped.values() for r in group]
        assert len(rows)==(512 if char=='neutral' else 256)
        got=analysis['stats'](rows)
        for key,value in got.items():
            expected=saved['per_character'][char][arm][key]
            assert (math.isnan(value) and math.isnan(expected)) or abs(value-expected)<1e-10,(stage,char,arm,key)
        checks.append(f'{stage}/{char}/{arm}: n and all stored metrics match raw episodes')
        count+=len(rows)
    baseline[stage]=saved
v3=json.loads((ROOT/'runs/simple/concession_20261125/persona_v3_r0/persona_v3_tables.json').read_text())
v3metrics={}
for char in chars:
    v3metrics[char]={}
    for arm,variant in {'OG':'og_narrator_v2','Z3':'bpgCZ3','F3':'bpgCF3','L3':'bpgF_dt_reader'}.items():
        p=ROOT/f'runs/simple/concession_20261125/persona_v3_r0/{char}/online/{variant}_episodes.jsonl'
        rows=[json.loads(line) for line in p.open()]
        assert len(rows)==(512 if char=='neutral' else 256)
        assert len({r['scenario']['item_id'] for r in rows})==128
        deal=[r for r in rows if r['status']=='deal']
        s=dict(n=len(rows),reward=statistics.mean(r['reward'] for r in rows),deal=len(deal)/len(rows),
            reward_if_deal=statistics.mean(r['reward'] for r in deal),walk=sum(r['status']=='walk_away' for r in rows)/len(rows),
            timeout=sum(r['status']=='no_deal' for r in rows)/len(rows),
            penalty=sum(r['reward']<=-1+1e-9 for r in rows)/len(rows),
            violation=sum(any(any(ph in (t.get('message') or '') for ph in analysis['PH']) for t in r['transcript'] if t['role']=='seller') for r in rows)/len(rows))
        for key in ['n','reward','deal','walk','timeout']:
            assert abs(s[key]-v3['summary'][char][arm][key])<=0.00051,(char,arm,key)
        count+=len(rows);checks.append(f'v3/{char}/{arm}: raw metrics match saved table within rounding')
        v3metrics[char][arm]=s
ap=[]
for track in ['self14_neutral','self30_neutral','self14_unyielding']:
    d=json.loads((ROOT/f'runs/ap_simpleenv_selfplay_ceiling_20261125/r0/analysis_{track}.json').read_text())
    ap.append({k:d[k] for k in ['track','label','arms','quality','reading','outcomes_with_walkaway','seller_events']})
sources=[
 ('S01','历史目标与入口',ROOT/'README.md'),
 ('S02','SimpleEnv 最新整理',Path('/work5/qixint/awm/awm_completion/四项研究整理_20261127/03_SimpleEnv/总结.md')),
 ('S03','Claude AgenticPay 主会话 · L14516 / L15407',Path('/home/qixint/.claude/projects/-work5-qixint-negotiation-final/6a77f1db-647e-41f8-b0b7-5d84fbba219b.jsonl')),
 ('S04','Claude SimpleEnv 主会话 · L3213 / L3423 / L3493',Path('/home/qixint/.claude/projects/-work5-qixint-negotiation-final/b4cb12f8-d37d-4699-9934-76b3a4207f4e.jsonl')),
 ('S05','公开历史与成本隔离',ROOT/'framework/bpg/dialogue.py'),
 ('S06','旧 BPG 组件与拟合产物',ROOT/'framework/bpg/agent.py'),
 ('S07','让步骨架设计与实验演进',ROOT/'docs/shared/2026-11-24_BPG让步骨架新结构与两基线_设计_CN.md'),
 ('S08','Z3 / F3 当前实现',ROOT/'framework/bpg/concession_v3_20261125.py'),
 ('S09','AgenticPay 信息与候选控制',ROOT/'framework/ap_information_ablation_20261119.py'),
 ('S10','11 月 20 日代码阅读副本说明',ROOT/'bpg_latest_clean/README.md'),
 ('S11','11 月 25 日 v3 结果与 CI',ROOT/'runs/simple/concession_20261125/persona_v3_r0/persona_v3_tables.json'),
 ('S12','SimpleEnv 协议与 reward',ROOT/'experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py'),
 ('S13','11 月 26 日 baseline 表',ROOT/'runs/simple/baselines_20261126/RESULTS_tables.md'),
 ('S14','收益分解与 bootstrap 分析',ROOT/'tools/analyze_simple_baselines_20261126.py'),
 ('S15','AgenticPay 最新整理',Path('/work5/qixint/awm/awm_completion/四项研究整理_20261127/04_AgenticPay/总结.md')),
 ('S16','指定英文 PPT · 全部 9 页',ROOT/'docs/presentations_final/cross_environment/2026-11-25_BPG_Update_FitFree_HarderSellers_EN.pptx'),
 ('S17','更硬卖方与无成本数值泄漏 guard',ROOT/'framework/ap_simpleenv_seller_20261124.py'),
 ('S18','更硬卖方 14B neutral 分析',ROOT/'runs/ap_simpleenv_selfplay_ceiling_20261125/r0/analysis_self14_neutral.json'),
 ('S18b','更硬卖方 30B neutral 分析',ROOT/'runs/ap_simpleenv_selfplay_ceiling_20261125/r0/analysis_self30_neutral.json'),
 ('S18c','更硬卖方 14B unyielding 分析',ROOT/'runs/ap_simpleenv_selfplay_ceiling_20261125/r0/analysis_self14_unyielding.json'),
 ('S19','14B unyielding 停止记录',ROOT/'runs/ap_simpleenv_selfplay_ceiling_20261125/r0/STOPPED_self14_unyielding.md'),
 ('S19b','30B unyielding 停止记录',ROOT/'runs/ap_simpleenv_selfplay_ceiling_20261125/r0/STOPPED_self30_unyielding.md'),
]
evidence=[dict(id=i,title=t,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for i,t,p in sources]
# Include every data file actually read in the audit manifest.
input_files=set()
for stage in ['r0','r1']:
    cfg=analysis['STAGES'][stage]
    input_files.add(ROOT/f'runs/simple/baselines_20261126/baseline_table_{stage}.json')
    for char in chars:
        for variant in cfg['arms'].values():input_files.add(analysis['BASE']/cfg['dirs'][char]/char/'online'/f'{variant}_episodes.jsonl')
for char in chars:
    for variant in ['og_narrator_v2','bpgCZ3','bpgCF3','bpgF_dt_reader']:
        input_files.add(ROOT/f'runs/simple/concession_20261125/persona_v3_r0/{char}/online/{variant}_episodes.jsonl')
manifest=dict(sources=evidence,raw_inputs=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(input_files)],
              verification=dict(episodes_recomputed=count,checks=checks,ci='Saved CI retained; calculation code inspected, bootstrap not rerun',agenticpay='Stored analysis checked; raw trajectories not recomputed'))
(OUT/'evidence.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
(OUT/'data.js').write_text('window.REVIEW_DATA = '+json.dumps(dict(v3=v3,v3metrics=v3metrics,baseline=baseline,ap=ap,sources=evidence,verifiedEpisodes=count),ensure_ascii=False)+';\n')
# A small renderer for this controlled Markdown document, with no external dependencies.
text=(OUT/'REPORT_CN.md').read_text()
def inline(s):
    s=html.escape(s)
    s=re.sub(r'`([^`]+)`',r'<code>\1</code>',s)
    s=re.sub(r'\*\*([^*]+)\*\*',r'<strong>\1</strong>',s)
    return re.sub(r'\[(S\d+)\]',r'<a href="index.html#evidence">[\1]</a>',s)
blocks=[]; lines=text.splitlines();i=0
while i<len(lines):
    line=lines[i]
    if not line.strip():i+=1;continue
    if line.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].startswith('|'):
            cells=[x.strip() for x in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?',c) for c in cells):rows.append(cells)
            i+=1
        blocks.append('<div class="table-scroll"><table>'+''.join('<tr>'+''.join(f'<{"th" if j==0 else "td"}>'+inline(c)+f'</{"th" if j==0 else "td"}>' for c in row)+'</tr>' for j,row in enumerate(rows))+'</table></div>');continue
    if line.startswith('#'):
        n=len(line)-len(line.lstrip('#')); blocks.append(f'<h{n}>'+inline(line[n:].strip())+f'</h{n}>')
    elif line.startswith('- ') or re.match(r'\d+\. ',line):blocks.append('<p class="list-line">'+inline(line)+'</p>')
    else:blocks.append('<p>'+inline(line)+'</p>')
    i+=1
(OUT/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BPG 中文理解报告</title><link rel="stylesheet" href="styles.css"><body class="report-page"><header class="report-top"><a href="index.html">返回交互汇报</a><a href="REPORT_CN.md" download>下载 Markdown</a><button onclick="window.print()">打印 / 保存 PDF</button></header><article class="report">'+''.join(blocks)+'</article></body></html>')
print(json.dumps({'verified_episodes':count,'metric_groups':len(checks),'sources':len(evidence)},ensure_ascii=False))
