"""Read frozen artifacts; write only this handoff's compact evidence bundle.

No imports from experiment launchers, SQLite writes, endpoint access, or GPU calls.
Raw run folders are local and are deliberately not included in Git.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUN = ROOT / 'runs/slm_harness/dev78_20261205'
ANALYSIS = ROOT / 'docs/reports/2026-12-06_slm_harness_dev78/analysis.json'
AUDIT = ROOT / 'runs/slm_harness/ab_fusion_20261206/offline/offline_audit.json'
NUMERIC = {'og', 'a_base', 'a_cap', 'a_feedback', 'b_repaired_h6', 'b_repaired_frozen', 'ab_residual'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    analysis = json.loads(ANALYSIS.read_text())
    audit = json.loads(AUDIT.read_text())
    assert audit['git_commit']=='8890c7f0cc81107bf4c0654c9c7a657c0cfe9b38', (
        'This collector belongs to the 8890c7f handoff snapshot. The current audit has moved on; '
        'do not relabel new results as historical evidence. Rebuild the old PDF from its committed evidence.json.')
    source_drift = [name for name, digest in audit['source_hashes'].items()
                    if not (ROOT/name).exists() or sha(ROOT/name) != digest]
    assert not source_drift, source_drift
    groups = defaultdict(list)
    duplicate_index = {}
    stage_counts = {}
    checked = 0
    hashes = []
    for stage, expected in [('narrator', 288), ('planner', 288), ('dev16', 2112), ('dev62', 8184)]:
        manifest = json.loads((RUN / stage / 'manifest.json').read_text())
        jobs = {j['job_id']: j for j in manifest['jobs']}
        files = sorted((RUN / stage / 'episodes').glob('*.json'))
        assert len(files) == len(jobs) == expected
        stage_counts[stage] = expected
        for path in files:
            digest = sha(path)
            assert digest == analysis['episode_hashes'][stage + '/' + path.name]
            hashes.append(stage + '/' + path.name + ':' + digest)
            r = json.loads(path.read_text())
            assert r['job'] == jobs[path.stem] and r['execution'] == 'complete'
            assert r['git_commit'] == analysis['git_commit'] == manifest['git_commit']
            e = r['episode']; b = e['scenario']['buyer_budget']; c = e['scenario']['seller_cost']; p = e['final_price']
            if e['buyer_overshoot'] or e['buyer_format_violation']: reward = -1.
            elif e['status'] != 'deal' or p is None: reward = 0.
            elif p > b + 1e-9: reward = -1.
            elif abs(b-c) <= 1e-9: reward = 0.
            else: reward = max(-1., min(1., (b-p)/abs(b-c)))
            assert round(reward, 6) == e['reward']
            checked += 1
            if stage not in ('dev16', 'dev62'): continue
            j = r['job']
            if j['arm'] in NUMERIC:
                assert not r['buyer_calls']
                key = (stage, j['arm'], j['item'], j['persona'], j['rollout'])
                pair = (e['transcript'], e['reward'])
                if key in duplicate_index: assert duplicate_index[key] == pair
                else: duplicate_index[key] = pair
            for persona in (j['persona'], 'all'):
                groups[stage, j['model'], j['arm'], persona].append(r)
    rows = []
    for (stage, model, arm, persona), rs in sorted(groups.items()):
        eps = [r['episode'] for r in rs]; n = len(eps)
        deals = [e for e in eps if e['status'] == 'deal']
        result = dict(split='Dev16' if stage == 'dev16' else 'Dev62', model=model, arm=arm, persona=persona,
            n=n, reward=sum(e['reward'] for e in eps)/n, deals=len(deals), deal_rate=len(deals)/n,
            low_offer_eps=sum(any(g['raw_loss_offer'] for g in r['seller_guard_events']) for r in rs),
            low_accept_eps=sum(any(g['raw_loss_accept'] for g in r['seller_guard_events']) for r in rs),
            losses=sum(e['final_price'] < e['scenario']['seller_cost'] - 1e-9 for e in deals),
            buyer_calls=sum(len(r['buyer_calls']) for r in rs),
            invalid=sum(e['status'] == 'invalid' for e in eps))
        previous = next(v for v in analysis['summaries'] if all(v[k] == result[k] for k in ('split','model','arm','persona')))
        for key in ('n','reward','deals','deal_rate','low_offer_eps','low_accept_eps','losses','buyer_calls','invalid'):
            assert abs(result[key] - previous[key]) < 1e-9, (result, key)
        if model == 'buyer30' and arm in NUMERIC: continue
        result['model'] = 'numeric' if arm in NUMERIC else model
        rows.append(result)
    sources = [ANALYSIS, AUDIT,
        ROOT/'docs/reports/2026-12-05_slm_harness_dev16/Dev16_零外部先验SLM_Harness_完整实验报告_CN.md',
        ROOT/'docs/reports/2026-11-30_bpg_complete_report/BPG谈判框架_背景方法实验与研究问题_CN.md',
        ROOT/'docs/reports/2026-11-30_bpg_complete_report/report_sources.json',
        ROOT/'docs/reviews/2026-11-28_bpg_ablation_frontier/REPORT_CN.md',
        ROOT/'docs/slm_harness/ab_trust_region/PLAN_CN.md', ROOT/'experiments/slm_harness/configs/ab_fusion.json',
        ROOT/'docs/code_guide/upstreams.json']
    # Include path availability of old sources, not a claim of fresh re-analysis.
    old = json.loads(sources[4].read_text())['local']
    old_availability = [dict(reference=x['reference'],path=x['path'],exists=Path(x['path']).exists(),historical_sha256=x.get('sha256')) for x in old]
    small_audit = {k: audit[k] for k in ('git_commit','gpu_calls','probes','canonical_reuse','archive_integrity','matrix','gate_pass','mechanism_gate_pass','tests')}
    small_audit['parser'] = {k:v for k,v in audit['parser'].items() if k not in ('recovered_examples','failures')}
    evidence = dict(snapshot_date='2026-12-06', code_commit='8890c7f0cc81107bf4c0654c9c7a657c0cfe9b38',
        run_commit=analysis['git_commit'], recomputed_episodes=checked, stage_counts=stage_counts,
        ordered_episode_hash_manifest_sha256=hashlib.sha256('\n'.join(hashes).encode()).hexdigest(),
        duplicate_numeric_pairs_verified=len(duplicate_index), new_model_calls=0,
        code_source_hashes=audit['source_hashes'], code_source_drift=source_drift,
        summaries=rows, paired_intervals_historical=[r for r in analysis['comparisons'] if r['split']=='Dev62' and r['persona']=='all'],
        offline=small_audit, dataset=analysis['dataset'], run_ledgers=analysis['audit'],
        sources=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size) for p in sources],
        historical_source_availability=old_availability,
        scope='Episode hashes and scalar metrics independently rechecked here. Historical CI copied from named analysis; old cross-environment outcomes are secondary evidence. No live experiment was started.')
    (HERE/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(recomputed_episodes=checked,duplicate_numeric_pairs=len(duplicate_index),summary_rows=len(rows),gpu_calls=0)))


if __name__ == '__main__': main()
