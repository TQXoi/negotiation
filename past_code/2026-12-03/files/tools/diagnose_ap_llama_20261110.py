"""Post-hoc diagnosis only. Hidden labels never enter the deployed policies."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/ap_llama_repair_20261110'


def load(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def main():
    groups = {}
    paired = defaultdict(dict)
    for phase, block in [('confirmation', 'primary'), ('confirmation', 'single_buyer_multi_product'), ('transfer', 'unseen_seller')]:
        for arm in ['v1', 'r1_dynamics', 'og']:
            counts = Counter(); scores = []; rounds = []; failed_shifts = []
            for ptr in sorted((ROOT/'runs/ap_iterative_20261109'/phase/block/arm).glob('*/valid_attempt.json')):
                p = Path(json.loads(ptr.read_text())['out'])
                for row in load(p/'tasks.jsonl'):
                    s = row['summary']; scores.append(s['buyer_score']); rounds.append(s['total_rounds'])
                    counts['episodes'] += 1
                    counts['agreed'] += bool(s['success'])
                    counts['nonpositive_agreements'] += bool(s['success']) and s['buyer_score'] <= 0
                    counts['timeouts'] += s['status'] == 'timeout'
                    paired[block][arm, row['task'], ptr.parent.name] = s['buyer_score']
                if (p/'decisions.jsonl').exists():
                    for d in load(p/'decisions.jsonl'):
                        z = d['decision']; counts['decisions'] += 1
                        counts['accept_actions'] += z['action'] == 'ACCEPT'
                        if 'base_action' in z:
                            counts['shadow_comparable'] += 1
                            changed = z['action'] != z['base_action'] or abs(z['price']-z['base_price']) > .011
                            counts['shadow_changed'] += changed
                            if changed: counts['shadow_'+z['base_action']+'_to_'+z['action']] += 1
                for trace in (p/'traces').glob('*.jsonl'):
                    if trace.name.count('.') != 1: continue
                    for r in load(trace):
                        if r['role'] != 'seller' or r.get('price') is None: continue
                        counts['seller_quotes'] += 1
                        counts['seller_quotes_below_hidden_min_DIAGNOSTIC_ONLY'] += r['price'] < r['limit']-.011
                        h = r['hist']; xs = [v for role,t,v in h if role == 'buyer' and v is not None]
                        ss = [v for role,t,v in h if role == 'seller' and v is not None]
                        if not xs or not ss: continue
                        x, prev, s = xs[-1], ss[-1], r['price']
                        if abs(x-prev) > .011: continue
                        counts['exact_quote_attempts'] += 1
                        counts['exact_quote_repeated'] += abs(x-s) <= .011
                        counts['exact_quote_raised'] += s > x+.011
                        counts['exact_quote_lowered'] += s < x-.011
                        if abs(x-s) > .011:
                            failed_shifts.append((s-prev)/max(abs(prev),1.))
            groups[block+'/'+arm] = dict(counts=counts, mean_score=statistics.mean(scores),
                mean_rounds=statistics.mean(rounds), mean_failed_relative_shift=statistics.mean(failed_shifts) if failed_shifts else None)
    deltas = {}
    for block, data in paired.items():
        tasks = sorted({k[1] for k in data})
        deltas[block] = {task: statistics.mean(v-data['v1', t, seed] for (a,t,seed),v in data.items()
                                              if a == 'r1_dynamics' and t == task) for task in tasks}
    result = dict(groups=groups, task_deltas= deltas,
        caveats=['Observed episodes are now diagnostic/development data, not an independent test set.',
                 'Action counts include repeated within-thread observations; not independent samples.',
                 'Same nominal seed does not force identical text across separately executed model calls.',
                 'The aggregate decline was not statistically significant; mechanisms below are hypotheses, not causal attribution.',
                 'Seller hidden minimum is read here for diagnosis only; new policies read public prices only.'])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'historical_diagnosis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
