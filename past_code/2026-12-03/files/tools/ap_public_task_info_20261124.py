#!/usr/bin/env python
"""PUBLIC task information of the 27 AgenticPay v1 evaluation tasks, read statically (2026-11-24).

For option A (strong-model floor prior). Parses each task file with ``ast`` (comments are never
read, so the floor rationale written in comments cannot leak) and keeps only what the buyer agent
is shown: user_requirement, user_profile, environment_info, product_info (per negotiation), and the
buyer budget. Keys that look private (min_price / minimum / cost / private / secret / reservation,
the same filter as framework/bpg/agenticpay_baselines.public_value) are dropped recursively.
seller_min_price and initial_seller_price are never read.

  python tools/ap_public_task_info_20261124.py --out runs/ap_llm_floor_prior_20261124/r0/public_tasks.json
"""
import argparse
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = Path('/work5/qixint/benchmarks/AgenticPay_paper_1a347cf/agenticpay/examples')
FAMILIES = ['single_buyer_product_seller', 'only_multi_products']
PRIVATE = re.compile(r'min_price|minimum|cost|private|secret|reservation', re.I)
RESET_KEYS = ('user_requirement', 'product_info', 'user_profile')
MAKE_KEYS = ('environment_info',)


def public_value(v):
    if isinstance(v, dict):
        return {k: public_value(x) for k, x in v.items() if not PRIVATE.search(str(k))}
    if isinstance(v, (list, tuple)):
        return [public_value(x) for x in v]
    return v


class Resolver:
    """Literal values of simple assignments inside main(), in source order."""

    def __init__(self, fn):
        self.assign = []                                    # (lineno, name, node)
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                self.assign.append((node.lineno, node.targets[0].id, node.value))
        self.assign.sort(key=lambda x: x[0])

    def value(self, node, before):
        if isinstance(node, ast.Name):
            cands = [v for ln, n, v in self.assign if n == node.id and ln < before]
            if not cands:
                raise ValueError(f'unresolved name {node.id}')
            return self.value(cands[-1], before)
        if isinstance(node, ast.Subscript):                 # products[0] etc.
            base = self.value(node.value, before)
            idx = self.value(node.slice.value if isinstance(node.slice, ast.Index) else node.slice, before)
            return base[idx]
        if isinstance(node, ast.Dict):
            return {self.value(k, before): self.value(v, before) for k, v in zip(node.keys, node.values)}
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.value(x, before) for x in node.elts]
        return ast.literal_eval(node)


def calls(fn, attr):
    out = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if name == attr:
                out.append(node)
    return sorted(out, key=lambda n: n.lineno)


def task_info(path):
    tree = ast.parse(path.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    R = Resolver(main)
    make = calls(main, 'make')[0]
    budget_kw = next(k for k in make.keywords if k.arg == 'buyer_max_price')
    out = dict(family=path.parent.name, task=path.stem, budget=float(R.value(budget_kw.value, make.lineno+1)))
    for k in make.keywords:
        if k.arg in MAKE_KEYS:
            out[k.arg] = public_value(R.value(k.value, make.lineno+1))
    negotiations = []
    for reset in calls(main, 'reset'):
        d = {}
        for k in reset.keywords:
            if k.arg in RESET_KEYS:
                d[k.arg] = public_value(R.value(k.value, reset.lineno))
        negotiations.append(d)
    out['negotiations'] = negotiations
    return out


def list_price(product):
    if isinstance(product, dict) and isinstance(product.get('products'), list):
        return float(sum(float(x['price']) for x in product['products'] if isinstance(x, dict) and 'price' in x))
    if isinstance(product, dict) and isinstance(product.get('price'), (int, float)):
        return float(product['price'])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows, errors = [], []
    for fam in FAMILIES:
        for f in sorted((EXAMPLES/fam).glob('Task*.py')):
            try:
                t = task_info(f)
            except Exception as e:                           # report, never guess
                errors.append(dict(task=f'{fam}/{f.stem}', error=repr(e)))
                continue
            if t['task'] == 'Task1_multi_product_negotiation':
                # The second negotiation picks products[1] (Running Shoes) inside an if-branch whose
                # else-branch (products[0]) the static resolver would take; set it explicitly.
                main_fn = next(n for n in ast.parse(f.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
                prods = Resolver(main_fn).value(ast.Name(id='products'), 10**9)
                t['negotiations'][1]['product_info'] = public_value(prods[1])
            for i, n in enumerate(t['negotiations']):
                n['index'] = i
                n['list_price'] = list_price(n.get('product_info'))
            rows.append(t)
    text = json.dumps(rows)
    assert not re.search(r'min_price|seller_min|initial_seller_price', text), 'private field leaked'
    out = ROOT/a.out
    if out.exists():
        raise SystemExit(f'{out} exists')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(tasks=rows, errors=errors), indent=1))
    print(len(rows), 'tasks,', sum(len(t['negotiations']) for t in rows), 'negotiations,', len(errors), 'errors')
    for e in errors:
        print(e)


if __name__ == '__main__':
    main()
