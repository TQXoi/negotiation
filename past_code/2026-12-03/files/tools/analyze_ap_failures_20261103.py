"""Read-only historical audit plus fixed-state planning diagnostics.
Hidden labels, when read in summaries, are for diagnosis ONLY, never fitting.
"""
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from framework import ap_research_20261103 as research
from framework.bpg import agenticpay_paper as core
from run_ap_adapter_followups_20261102 import records


def rows(base):
    return [r for p in base.glob('*/tasks.jsonl') for r in records(p)
            if r.get('returncode') == 0 and r.get('summary') and not r['summary'].get('error')]


def main():
    out = ROOT / 'runs/ap_research_20261103'; out.mkdir(exist_ok=True, parents=True)
    result = {'scope': 'Historical observational audit; no current outcomes used for fitting; current Llama runs may be incomplete.', 'task_comparisons': {}, 'acceptance_protocol': {}, 'fixed_opening': []}
    blocks = {'qwen_single': ROOT / 'runs/wrapup_focus_20261102/primary',
              'qwen_multi_product': ROOT / 'runs/ap_adapter_diagnosis_20261102/multi_product_original',
              'llama_single': ROOT / 'runs/wrapup_focus_20261102/unseen_seller'}
    for name, base in blocks.items():
        arms = {}
        for arm in ('bpg', 'og'):
            arm_base = ROOT / 'runs/ap_unseen_og_20261102' if name == 'llama_single' and arm == 'og' else base / arm
            arm_rows = rows(arm_base)
            tasks = {}
            for r in arm_rows:
                tasks.setdefault(r['task'], []).append(r['summary']['buyer_score'])
            arms[arm] = {task: {'n': len(scores), 'mean': statistics.mean(scores)} for task, scores in tasks.items()}
            exact, repeated, movement, openings = 0, 0, [], []
            # Read each trace once, not *.usage.jsonl or *.baseline.jsonl.
            for p in arm_base.glob('*/traces/*.jsonl'):
                if p.name.endswith(('.usage.jsonl', '.baseline.jsonl')):
                    continue
                for line in p.read_text().splitlines():
                    r = json.loads(line)
                    if r['role'] == 'buyer' and not r.get('hist') and r.get('price') is not None and r.get('limit'):
                        openings.append(r['price'] / r['limit'])
                    if r['role'] != 'seller' or r.get('price') is None:
                        continue
                    hist = r.get('hist') or []
                    bx = [h[2] for h in hist if h[0] == 'buyer' and h[2] is not None]
                    sy = [h[2] for h in hist if h[0] == 'seller' and h[2] is not None]
                    if bx and sy and abs(bx[-1] - sy[-1]) < 1e-6:
                        exact += 1; repeated += abs(r['price'] - bx[-1]) < 1e-6
                        movement.append((r['price']-bx[-1])/max(bx[-1], 1))
            result['acceptance_protocol'][name+'/'+arm] = dict(observed_exact_ask_matches=exact, seller_repeated_same_price=repeated,
                repeat_rate=repeated/exact if exact else None, mean_reply_movement_ratio=statistics.mean(movement) if movement else None,
                mean_opening_budget_ratio=statistics.mean(openings) if openings else None, opening_calls=len(openings))
        result['task_comparisons'][name] = arms
    artifact = ROOT / 'configs/wrapup_focus_20261102/artifacts'
    # All scenario models, same synthetic public opening state. This diagnostic
    # does not score outcomes or use hidden test costs to select any variant.
    for path in sorted(artifact.glob('seller_model_heldout_*.json')):
        group = path.stem.removeprefix('seller_model_heldout_')
        model = core.SellerModel(json.loads(path.read_text()))
        opening = json.loads((out / 'opening_model' / f'heldout_{group}.json').read_text())
        post = model.prior(); mixed = .5*post + .5/len(post)
        state = dict(L=180., budget=150., t=0, last=None, ask=None)
        old_bank = research.candidate_bank(**state)
        bank = research.candidate_bank(**state, extended=True)
        v = research.evaluate_bank(model, post, 180, 150, 0, None, bank)
        og = bank[3].index('reactive_0.5_1.0_1.0')
        changes = {'context': (post, False, None), 'belief': (mixed, False, None),
                   'search': (post, True, None), 'response': (post, False, opening),
                   'combined': (mixed, True, opening)}
        decisions = {name: research.optimized_plan(model, p, **state, extended=extra, opening=op)
                     for name, (p, extra, op) in changes.items()}
        result['fixed_opening'].append(dict(group=group, public_state=state, evaluated_og_value=float(v[og]), decisions=decisions))
    (out / 'historical_diagnostics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result['acceptance_protocol'], ensure_ascii=False, indent=2))
    print('Fixed basic opening:', json.dumps(next(r for r in result['fixed_opening'] if r['group']=='basic'), ensure_ascii=False))


if __name__ == '__main__':
    main()
