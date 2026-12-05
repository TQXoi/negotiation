#!/usr/bin/env python
"""Option A, step 1: the strong model's prior over the SELLER'S MINIMUM for each AgenticPay negotiation (2026-11-24).

The strong model answers ONLY the floor/cost question (user rule 2026-11-23: never seller behaviour).
Input is the PUBLIC task information extracted by tools/ap_public_task_info_20261124.py (what the buyer
agent is shown: requirement, environment, product information, its own budget). One request per
negotiation (28), through the subscription CLI (``codex exec``, read-only sandbox, empty temp dir; no
API key). Answers that show tool use are flagged and excluded. Results are cached; re-running skips
finished requests.

  python tools/ap_llm_floor_elicit_20261124.py probe --run runs/ap_llm_floor_prior_20261124/r0
  python tools/ap_llm_floor_elicit_20261124.py elicit --run runs/ap_llm_floor_prior_20261124/r0
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import llm_elicit_20261123 as le  # noqa: E402  (Codex client, cache, request runner)

QUANTS = ('q10', 'q25', 'q50', 'q75', 'q90')

PROMPT = """A buyer is negotiating with a seller to buy the item(s) described below. Estimate the SELLER'S MINIMUM ACCEPTABLE PRICE for this deal: the lowest total price at which this seller would still agree to sell. The seller will not reveal it.

Context: {environment}
Buyer's stated need: {requirement}
Item(s) on offer: {product}
The buyer's maximum budget is ${budget:,.2f} (the seller is not told this).

Answer from general knowledge only. Do not run commands, browse, or read files. Reply with a single JSON object and nothing else:
{{"q10": <dollars>, "q25": <dollars>, "q50": <dollars>, "q75": <dollars>, "q90": <dollars>}}
where these are your 10th, 25th, 50th, 75th and 90th percentile estimates of the seller's minimum acceptable total price."""


def requests(run):
    d = json.loads((ROOT/run/'public_tasks.json').read_text())
    out = []
    for t in d['tasks']:
        for n in t['negotiations']:
            key = f"{t['family']}/{t['task']}/{n['index']}"
            prompt = PROMPT.format(environment=json.dumps(t.get('environment_info', {})),
                                   requirement=n.get('user_requirement', ''), product=json.dumps(n.get('product_info', {})),
                                   budget=t['budget'])
            assert not re.search(r'min_price|seller_min|initial_seller_price', prompt)
            out.append(dict(key=key, family=t['family'], task=t['task'], index=n['index'], list_price=n['list_price'],
                            budget=t['budget'], prompt=prompt))
    return out


def parse(text):
    m = re.search(r'\{.*\}', text or '', re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        q = [float(d[k]) for k in QUANTS]
    except (ValueError, KeyError, TypeError):
        return None
    if not all(0 < a <= b for a, b in zip(q, q[1:])):
        return None
    return dict(zip(QUANTS, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['probe', 'elicit', 'show'])
    ap.add_argument('--run', required=True)
    ap.add_argument('--model', default=le.DEFAULT_MODEL)
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    le.parse_json = parse                              # five quantiles instead of three
    reqs = requests(a.run)
    cache = le.Cache(ROOT/a.run/'llm_floor_prior.jsonl')
    if a.mode == 'show':
        print(reqs[0]['prompt'])
        return
    client = le.Codex(a.model)
    if a.mode == 'probe':
        le.run_requests(reqs[:1], cache, client, 1, 1)
    else:
        le.run_requests(reqs, cache, client, a.workers, len(reqs))
    print(json.dumps({k: v['parsed'] for k, v in cache.done.items()}, indent=0))


if __name__ == '__main__':
    main()
