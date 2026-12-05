"""Fit the missing FIRST seller reply from declared historical training traces.
Never reads current experiment outcomes. Leave-one-scenario-group-out artifacts.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from framework.ap_research_20261103 import opening_features
from framework.bpg.agenticpay_paper import list_price, scenario_group


def main():
    provenance = json.loads((ROOT / 'configs/wrapup_focus_20261102/provenance.json').read_text())
    rows, hashes = [], {}
    for directory in provenance['source_trace_dirs']:
        for path in sorted(Path(directory).glob('*.jsonl')):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == provenance['source_trace_sha256'][str(path)], 'Historical corpus changed'
            hashes[str(path)] = digest
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if r['role'] != 'seller' or r.get('limit') is None or r.get('price') is None:
                    continue
                hist = r.get('hist') or []
                if any(h[0] == 'seller' and h[2] is not None for h in hist):
                    continue
                buyers = [h[2] for h in hist if h[0] == 'buyer' and h[2] is not None]
                L = r.get('list_price') or list_price(r.get('product_info'))
                if not buyers or not L:
                    continue
                rows.append(dict(group=scenario_group(r['task']), x=buyers[-1], m=r['limit'],
                                 L=L, s=r['price'], source=str(path)))
    out = ROOT / 'runs/ap_research_20261103/opening_model'; out.mkdir(parents=True, exist_ok=True)
    rate = lambda values: (sum(values) + .5) / (len(values) + 1)
    for group in sorted({r['group'] for r in rows}):
        train = [r for r in rows if r['group'] != group]
        validation = [r for r in rows if r['group'] == group]
        counters = [r for r in train if abs(r['s'] - r['x']) > 1e-6]
        X = np.array([opening_features(r['x'], r['m'], r['L']) for r in counters])
        y = np.array([r['s'] / r['L'] for r in counters])
        # Fixed ridge regularization; no search on evaluation performance.
        penalty = .1 * np.eye(4); penalty[0, 0] = 0
        coef = np.linalg.solve(X.T @ X + penalty, X.T @ y)
        valid = [abs(r['s'] - r['x']) < 1e-6 for r in train if r['x'] >= r['m']]
        invalid = [abs(r['s'] - r['x']) < 1e-6 for r in train if r['x'] < r['m']]
        err = [abs(float(opening_features(r['x'], r['m'], r['L']) @ coef) - r['s']/r['L'])
               for r in validation if abs(r['s'] - r['x']) > 1e-6]
        blob = dict(coef=coef.tolist(), p_agree_valid=rate(valid), p_agree_invalid=rate(invalid),
                    heldout_group=group, training_groups=sorted({r['group'] for r in train}),
                    training_rows=len(train), counter_rows=len(counters),
                    heldout_training_corpus_mae_ratio=float(np.mean(err)) if err else None,
                    training_uses_hidden_minimum_labels=True,
                    features=['intercept', 'offer/list', 'latent_min/list', 'positive_margin/list'],
                    source_sha256=hashes)
        path = out / f'heldout_{group}.json'
        if path.exists():
            assert json.loads(path.read_text()) == blob
        else:
            path.write_text(json.dumps(blob, indent=2))
        print(group, len(train), np.round(coef, 3).tolist(), 'heldout MAE', round(np.mean(err), 4) if err else None)


if __name__ == '__main__':
    main()
