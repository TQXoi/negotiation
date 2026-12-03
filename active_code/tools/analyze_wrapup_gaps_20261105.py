"""Read-only paired analysis; publish only complete, protocol-audited contrasts."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/wrapup_gaps_20261105'
REPORT=ROOT/'docs/shared/2026-11-05_Wrapup补测_配对分析_CN.md'


def contrast(a,b,rng):
    assert set(a)==set(b) and len(a)==42
    grouped=defaultdict(list)
    for key,row in a.items():grouped[key[0]].append(row['summary']['buyer_score']-b[key]['summary']['buyer_score'])
    assert len(grouped)==14 and all(len(v)==3 for v in grouped.values())
    delta=np.array([statistics.mean(v) for _,v in sorted(grouped.items())])
    draws=rng.choice(delta,size=(20000,14)).mean(axis=1)
    signs=2*((np.arange(1<<14)[:,None]>>np.arange(14))&1)-1
    null=(signs*delta).mean(axis=1)
    return dict(paired_episodes=42,task_clusters=14,mean_delta=float(delta.mean()),
                exploratory_ci95=np.quantile(draws,[.025,.975]).tolist(),
                exact_sign_flip_p=float(np.mean(np.abs(null)>=abs(delta.mean())-1e-12)),
                bpg_buyer_tokens=sum(r['inference']['buyer']['tokens'] for r in a.values()),
                baseline_buyer_tokens=sum(r['inference']['buyer']['tokens'] for r in b.values()))


def analyze():
    manifest=json.loads((OUT/'manifest.json').read_text());status=json.loads((OUT/'status.json').read_text())
    audits=json.loads((OUT/'audits.json').read_text()) if (OUT/'audits.json').exists() else []
    valid={(r['block'],r['arm'],r['seed']) for r in audits if r.get('passed') and r['phase']=='formal'}
    grouped=defaultdict(dict);reused={c['out'] for c in manifest['reused']}
    for c in manifest['formal']+manifest['reused']:
        if c['out'] not in reused and (c['block'],c['arm'],c['seed']) not in valid:continue
        p=Path(c['out'])/'tasks.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()]
        assert len(rows)==14
        for row in rows:
            assert row['returncode']==0 and not row['summary'].get('error')
            key=(row['task'],c['seed']);group=grouped[(c['block'],c['arm'])]
            assert key not in group;group[key]=row
    rng=np.random.default_rng(20261105);results={}
    for block in ['q14_final','buyer30b','seller30b']:
        for baseline in ['os','og_handshake','direct']:
            a,b=grouped[(block,'v1_probe')],grouped[(block,baseline)]
            if len(a)==42 and len(b)==42:results[block+'/v1_probe_minus_'+baseline]=contrast(a,b,rng)
    # Nine predeclared comparisons form one family. Do not shrink correction if a control fails.
    order=sorted(results,key=lambda k:results[k]['exact_sign_flip_p']);previous=0.
    for i,k in enumerate(order):
        previous=max(previous,min(1.,(9-i)*results[k]['exact_sign_flip_p']))
        results[k]['holm_p_family9']=previous
    summary=dict(updated_utc=datetime.now(timezone.utc).isoformat(),runner_stage=status['stage'],
                 completed_comparisons=len(results),planned_comparisons=9,comparisons=results,
                 notes=['Three seeds are averaged within task before resampling.',
                        'Confidence intervals are exploratory; Holm controls nine planned contrasts.',
                        'Missing or invalid contrasts remain in the planned correction family.',
                        'Q14 BPG/OG are reused from the frozen confirmation cohort.'])
    tmp=OUT/'paired_analysis.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'paired_analysis.json')
    lines=['# Wrapup 补测：完整配对结果','',f'执行状态：`{status["stage"]}`；完整有效比较 {len(results)}/9。',
           '', '仅纳入三种子全部完成且通过协议审计的方法；不把运行中或无效均值当正式结论。',
           '同一任务先平均三个种子的差值，14 个任务作为统计单位。区间为探索性 bootstrap；'
           '双侧精确 sign-flip 检验统一按九个预声明比较进行 Holm 校正。', '',
           '| 比较 | 平均差 | 95% CI | Holm p（9 项） | BPG/基线买方 tokens |',
           '|---|---:|---|---:|---:|']
    for k,r in results.items():
        lo,hi=r['exploratory_ci95']
        lines.append(f'| {k} | {r["mean_delta"]:+.3f} | [{lo:.3f}, {hi:.3f}] | {r["holm_p_family9"]:.4f} | {r["bpg_buyer_tokens"]}/{r["baseline_buyer_tokens"]} |')
    lines+=['','Q14 的 BPG/OG 复用已有确认集，因此该比较可能早于新实验显示。'
            '买方 token 不含离线采集及拟合成本；近似均值不表示统计等效。',
            '',f'更新时间（UTC）：{summary["updated_utc"]}。']
    REPORT.write_text('\n'.join(lines)+'\n')
    return status['stage']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    while True:
        stage=analyze()
        if not args.watch or stage in ['complete','needs_attention']:break
        time.sleep(30)
