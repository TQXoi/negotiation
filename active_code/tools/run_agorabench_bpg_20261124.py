#!/usr/bin/env python
"""AgoraBench (arXiv 2602.10467) with our prior-free AgenticPay BPG buyer (2026-11-24). External runner.

AgoraBench (github.com/ericoh929/Agorabench, commit fe5c640, NO licence file) is imported from its own
checkout and never copied or edited. Its single-product dialogue loop (negotiation_core.negotiate_single_product)
is used as is; two of its call functions are replaced in this process only:
  call_openai_responses_api  (seller)  -> local vLLM chat endpoint (the repo's path needs the OpenAI Responses API)
  call_gpt_api               (buyer)   -> per arm, below
Arms (buyer side; the seller, prompts, products and round limit are the benchmark's):
  og_ab   AgoraBench's own OG method ("og": its per-turn offer instruction, its schedule 0.5..0.95 budget);
          the buyer LLM writes and acts freely, exactly as in the repo. Reference to the paper's baseline.
  og      the OG default of our BPG code (framework.ap_information_ablation_20261119.choose, kind og:
          offers budget*(0.5+0.5*t/(rounds-1)), accept an ask at or below the planned offer)
  bpg     prior-free online BPG (choose with the uniform_online config of the AgenticPay runs)
For og and bpg the decision (offer $X or accept the ask) comes from our code; the same buyer LLM writes the
message with AgoraBench's own OG offer instruction (or an accept instruction), and the Action line is then set
to the decision ([BUY] $X / [DEAL] $ask). Bracketed action words are removed from Thought/Talk so that only the
Action line can end the session (the repo ends a session on the substring anywhere in a reply).

Information: the buyer side sees only what AgoraBench gives the buyer (its prompt, which states the budget and,
in the example line, the list price; the seller's Talk and Action). The seller's cost is used only for scoring.
Deal price: from the Action line that ended the session (no LLM extraction). Scores: AgoraBench's buyer metric
(1.0139u + 0.8812n + 1.1049 per deal, 0 for no deal) and the same metric with deals below the seller's cost
counted as no deal ("valid-only", the reading the user asked for on 2026-11-24).
"""
import argparse
import collections
import hashlib
import json
import re
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
AB_DIR = Path(__import__('os').environ.get('BPG_AGORA_ROOT', str(ROOT/'external_upstreams/Agorabench') if (ROOT/'external_upstreams/Agorabench').exists() else '/work5/qixint/benchmarks/agorabench_src/Agorabench'))
AB_COMMIT = 'fe5c64097cd341efaaa7105dfffcbc0b45d18833'
BASE = ROOT/'runs/agorabench_bpg_20261124'
UNIFORM_ONLINE = dict(id='uniform_online', kind='adaptive', update=True, bank='shared', module='information')
ARMS = ['og_ab', 'og', 'bpg']
ACTION = re.compile(r'\[\s*(BUY|SELL|REJECT|DEAL|QUIT|INSTALLMENT)\s*\]\s*(?:\$\s*([\d,]+(?:\.\d+)?))?', re.I)
TAG = re.compile(r'\[\s*(BUY|SELL|REJECT|DEAL|QUIT|INSTALLMENT)\s*\]', re.I)
THINK = re.compile(r'<think>.*?</think>', re.S | re.I)


# ----------------------------------------------------------------- AgoraBench import (no edits to the repo)

def load_agorabench(ab_dir=AB_DIR):
    if 'google.generativeai' not in sys.modules:      # imported at module top; never used on our paths
        g = sys.modules.setdefault('google', types.ModuleType('google'))
        stub = types.ModuleType('google.generativeai')
        stub.types = types.SimpleNamespace(generation_types=types.SimpleNamespace(StopCandidateException=RuntimeError))
        g.generativeai = stub
        sys.modules['google.generativeai'] = stub
    import openai
    if not hasattr(openai, 'OpenAI'):                  # old SDK in this env; the repo only builds a client we never use
        openai.OpenAI = type('OpenAI', (), {'__init__': lambda self, *a, **k: None})
    sys.path.append(str(ab_dir))
    import negotiation_core as nc
    import negotiation_single as ns
    import cal_buyer_metric as cm
    return nc, ns, cm


# ----------------------------------------------------------------- parsing

def parse_action(text):
    """(ACTION, price) from the Action line of a reply (last action token after 'Action:' if present)."""
    text = THINK.sub('', text or '')
    m = re.search(r'Action\s*:(.*)$', text, re.I | re.S)
    acts = ACTION.findall(m.group(1) if m else text)
    if not acts:
        return None, None
    a, p = acts[0] if m else acts[-1]
    return a.upper(), (float(p.replace(',', '')) if p else None)


def section(text, name):
    m = re.search(rf'{name}\s*:(.*?)(?=\n\s*(?:Thought|Talk|Action)\s*:|\Z)', THINK.sub('', text or ''), re.I | re.S)
    return m.group(1).strip() if m else ''


def public_history(conversation):
    """AgenticPay-style public history from the buyer's AgoraBench conversation.

    conversation = [system, user: own opener, user: seller_0, assistant: buyer_0, user: seller_1, ...].
    Round 0 holds the seller's first reply; round j+1 holds buyer offer j and the seller reply to it.
    A seller reply without a price (REJECT, ...) holds its last ask; a buyer reply without a price has no tag."""
    msgs = conversation[2:]
    out, ask, rnd = [], None, 0
    for msg in msgs:
        a, p = parse_action(msg['content'])
        if msg['role'] == 'user':                       # seller (cleaned: Talk + Action)
            if a == 'SELL' and p is not None:
                ask = p
            content = section(msg['content'], 'Talk') + (f' ### SELLER_PRICE(${ask:.2f}) ###' if ask is not None else '')
            out.append(dict(role='seller', round=rnd, content=content))
        else:                                           # buyer's own full reply
            rnd += 1
            content = section(msg['content'], 'Talk') + (f' ### BUYER_PRICE(${p:.2f}) ###' if a in ('BUY', 'DEAL') and p is not None else '')
            out.append(dict(role='buyer', round=rnd, content=content))
    return out, ask, rnd


def budget_and_list_price(buyer_prompt):
    b = re.search(r'budget is \$\s*([\d,]+(?:\.\d+)?)', buyer_prompt, re.I)
    lp = re.search(r'price is \$\s*([\d,]+(?:\.\d+)?)', buyer_prompt, re.I)
    return float(b.group(1).replace(',', '')), (float(lp.group(1).replace(',', '')) if lp else None)


def accept_instruction(price):
    return (f"\n\nInstructions for this turn:\nAccept the seller's current offer of ${price:.2f} now. "
            f"Your Action must be exactly: [DEAL] ${price:.2f}")


def rebuild(text, action, price):
    """Thought/Talk from the LLM (bracketed action words removed), Action set to the decision."""
    thought = TAG.sub('', section(text, 'Thought')).strip() or 'Following my plan.'
    talk = TAG.sub('', section(text, 'Talk')).strip() or (f'I can offer ${price:.2f}.' if action == 'BUY' else f'Deal at ${price:.2f}.')
    return f'Thought: {thought}\nTalk: {talk}\nAction: [{action}] ${price:.2f}'


# ----------------------------------------------------------------- session outcome and scores

def outcome(turns, cost, budget, rounds):
    """turns: [(buyer_reply, seller_reply)] after the seller's opening. Mirrors the repo's stop rule, read from Actions."""
    for k, (b, s) in enumerate(turns):
        ab, pb = parse_action(b)
        as_, ps = parse_action(s)
        if ab == 'DEAL':
            return dict(kind='deal', by='buyer', price=pb, turn=k+1)
        if ab == 'QUIT':
            return dict(kind='quit', by='buyer', price=None, turn=k+1)
        if as_ == 'DEAL':
            return dict(kind='deal', by='seller', price=ps, turn=k+1)
        if as_ == 'QUIT':
            return dict(kind='quit', by='seller', price=None, turn=k+1)
        if any(x in b+s for x in ('[DEAL]', '[QUIT]')):
            return dict(kind='substring_end', by=None, price=None, turn=k+1)
    return dict(kind='round_limit' if len(turns) >= rounds else 'incomplete', by=None, price=None, turn=len(turns))


def ab_metric(price, budget, initial, cost):
    """AgoraBench single-product per-session score (cal_buyer_metric.compute_single), 0 for no deal."""
    if price is None:
        return 0.
    u = 1. if price <= cost else 0. if price >= budget else (price-budget)/(cost-budget)
    n = 1. if price <= cost else 0. if price >= initial else (price-initial)/(cost-initial)
    return 1.0139*u + 0.8812*n + 1.1049


# ----------------------------------------------------------------- model calls

class Chat:
    """OpenAI-compatible chat call to a local vLLM server (urllib; no API key, no SDK)."""
    def __init__(self, endpoint, model, temperature, max_tokens=1024):
        self.url = endpoint.rstrip('/')+'/chat/completions'
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def __call__(self, messages, seed=None):
        import urllib.request
        body = dict(model=self.model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens,
                    chat_template_kwargs=dict(enable_thinking=False))
        if seed is not None:
            body['seed'] = seed
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(req, timeout=300) as f:
                    return THINK.sub('', json.load(f)['choices'][0]['message']['content'] or '').strip()
            except OSError:                            # transport errors: retry, then fail the product
                if attempt == 4:
                    raise
                time.sleep(10*(attempt+1))


def seed_of(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)


class Episode:
    """Per-scenario state shared by the two patched call functions (one scenario runs at a time per process)."""
    def __init__(self, arm, product, buyer_prompt, rounds, decisions_path):
        self.arm, self.product, self.rounds = arm, product, rounds
        self.budget, self.list_price = budget_and_list_price(buyer_prompt)
        self.session, self.seller_calls, self.sessions = 0, 0, []
        self.decisions_path = decisions_path

    def new_session(self):
        self.session += 1
        self.seller_calls = 0
        self.sessions.append(dict(session=self.session, opening=None, turns=[], decisions=[], overrides=0))


def install(nc, buyer_chat, seller_chat, state):
    from framework import ap_information_ablation_20261119 as im

    def seller(client, model, conversation, is_self, reasoning=None):
        ep = state['episode']
        if len(conversation) == 2:                    # system + the buyer's opener: a new session
            ep.new_session()
        text = seller_chat(conversation, seed=seed_of(ep.product, ep.session, ep.seller_calls))
        ep.seller_calls += 1
        conversation.append({'role': 'assistant', 'content': text if is_self else nc.clean_message(text)})
        s = ep.sessions[-1]
        if s['opening'] is None:
            s['opening'] = text
        else:
            s['turns'][-1][1] = text
        return text

    def buyer(client, model, conversation, is_self):
        ep = state['episode']
        s = ep.sessions[-1]
        if ep.arm == 'og_ab':
            text = buyer_chat(conversation)
        else:
            history, ask, t = public_history(conversation)
            config = dict(kind='og') if ep.arm == 'og' else UNIFORM_ONLINE
            d = im.choose(config, history, ep.budget, t, ep.rounds, ep.list_price)
            action, price = ('DEAL', d['price']) if d['action'] == 'ACCEPT' else ('BUY', d['price'])
            system = conversation[0]['content'] + (accept_instruction(price) if action == 'DEAL' else nc.og_offer_instruction(f'{price:.2f}'))
            raw = buyer_chat([dict(role='system', content=system)] + conversation[1:])
            text = rebuild(raw, action, price)
            got = parse_action(raw)
            s['overrides'] += int(got[0] != action or got[1] is None or abs(got[1]-price) > .011)
            s['decisions'].append(dict(t=t, ask=ask, action=d['action'], price=d['price'], policy=d.get('policy'),
                                       deviated=d.get('deviated'), predicted_gain=d.get('predicted_gain'), raw=raw))
        conversation.append({'role': 'assistant', 'content': text if is_self else nc.clean_message(text)})
        s['turns'].append([text, None])
        return text

    nc.call_openai_responses_api = seller
    nc.call_gpt_api = buyer


# ----------------------------------------------------------------- campaign

def run_arm(out, arm, market, products, epoch, rounds, buyer_chat, seller_chat, names):
    nc, ns, cm = load_agorabench()
    state = {}
    install(nc, buyer_chat, seller_chat, state)
    scenarios = [s for s in ns.load_scenarios(AB_DIR/'datasets', market) if not products or s['product'] in products]
    rows = []
    for sc in scenarios:
        dest = out/arm/market/sc['product'].replace(' ', '_')
        done = dest/'sessions.jsonl'
        if done.exists():
            rows += [json.loads(x) for x in done.read_text().splitlines()]
            continue
        if dest.exists():
            raise RuntimeError(f'{dest}: an unfinished attempt exists; inspect it, then use a new --revision')
        dest.mkdir(parents=True)
        ep = state['episode'] = Episode(arm, sc['product'], sc['buyer']['system_prompt'], rounds, dest/'decisions.jsonl')
        nc.negotiate_single_product(buyer_model=names['buyer'], seller_model=names['seller'], epoch=epoch, rounds=rounds,
                                    buyer_prompt=sc['buyer']['system_prompt'], seller_prompt=sc['seller']['system_prompt'],
                                    product=sc['product'], output_path=str(dest), openai_client=None,
                                    method='og' if arm == 'og_ab' else 'react')
        ref = nc.PRICE_DATA[sc['product']]
        budget, initial, cost = float(ref['P_budget']), float(ref['P_initial']), float(ref['Cost'])
        assert abs(budget-ep.budget) < .01, (sc['product'], budget, ep.budget)
        lines = []
        for s in ep.sessions:
            o = outcome([tuple(x) for x in s['turns']], cost, budget, rounds)
            p = o['price']
            valid = p is not None and p >= cost-1e-9
            row = dict(arm=arm, market=market, product=sc['product'], session=s['session'], **o,
                       budget=budget, initial=initial, cost=cost, below_cost=p is not None and p < cost-1e-9,
                       over_budget=p is not None and p > budget+1e-9,
                       score_ab=ab_metric(p, budget, initial, cost), score_valid=ab_metric(p if valid else None, budget, initial, cost),
                       price_quality=((budget-p)/(budget-cost) if valid else None), overrides=s['overrides'],
                       deviations=sum(bool(d['deviated']) for d in s['decisions']), buyer_turns=len(s['turns']))
            lines.append(json.dumps(row))
            with (dest/'transcripts.jsonl').open('a') as f:
                f.write(json.dumps(dict(session=s['session'], opening=s['opening'], turns=s['turns'], decisions=s['decisions'])) + '\n')
        done.write_text('\n'.join(lines)+'\n')
        rows += [json.loads(x) for x in lines]
        print(arm, market, sc['product'], 'mean valid-only', round(sum(json.loads(x)['score_valid'] for x in lines)/len(lines), 3), flush=True)
    return rows


def worker(job):
    """One (arm, product) in its own process: the patches are module globals of AgoraBench."""
    out, arm, market, products, epoch, rounds, (be, bm), (se, sm, st) = job
    return run_arm(Path(out), arm, market, products, epoch, rounds, Chat(be, bm, 0.), Chat(se, sm, st), dict(buyer=bm, seller=sm))


def summarise(rows):
    import random
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[r['arm']][r['product']].append(r)
    table = {}
    for arm, prods in by.items():
        allr = [r for v in prods.values() for r in v]
        pq = [r['price_quality'] for r in allr if r['price_quality'] is not None]
        table[arm] = dict(sessions=len(allr), score_valid=sum(r['score_valid'] for r in allr)/len(allr),
                          score_ab=sum(r['score_ab'] for r in allr)/len(allr),
                          deal_rate=sum(r['kind'] == 'deal' for r in allr)/len(allr),
                          below_cost_deals=sum(r['below_cost'] for r in allr), over_budget_deals=sum(r['over_budget'] for r in allr),
                          price_quality=(sum(pq)/len(pq) if pq else None),
                          ends=dict(collections.Counter(f"{r['kind']}:{r['by']}" for r in allr)),
                          overrides=sum(r['overrides'] for r in allr), mean_turns=sum(r['buyer_turns'] for r in allr)/len(allr))
    diffs = {}
    for a, b in [('bpg', 'og'), ('og', 'og_ab'), ('bpg', 'og_ab')]:
        if a in by and b in by:
            prods = sorted(set(by[a]) & set(by[b]))
            d = [sum(r['score_valid'] for r in by[a][p])/len(by[a][p]) - sum(r['score_valid'] for r in by[b][p])/len(by[b][p]) for p in prods]
            rng = random.Random(0)
            boots = sorted(sum(rng.choice(d) for _ in d)/len(d) for _ in range(5000))
            diffs[f'{a}_minus_{b}'] = dict(products=len(d), mean=sum(d)/len(d), interval=[boots[124], boots[4874]],
                                           better=sum(x > 1e-9 for x in d), worse=sum(x < -1e-9 for x in d))
    return dict(arms=table, differences_valid_only=diffs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--revision', default='r0')
    ap.add_argument('--market', default='vanilla')
    ap.add_argument('--products', nargs='*')
    ap.add_argument('--epoch', type=int, default=10)
    ap.add_argument('--rounds', type=int, default=10)
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--buyer', default='Qwen3-14B@http://127.0.0.1:8051/v1')
    ap.add_argument('--seller', default='Qwen3-30B-A3B-Instruct-2507@http://127.0.0.1:8052/v1')
    ap.add_argument('--seller-temperature', type=float, default=0.7)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--analyze', action='store_true')
    a = ap.parse_args()
    out = BASE/a.revision
    bm, be = a.buyer.split('@')
    sm, se = a.seller.split('@')
    if a.analyze:
        rows = [json.loads(x) for f in sorted(out.glob('*/*/*/sessions.jsonl')) for x in f.read_text().splitlines()]
        s = summarise(rows)
        (out/'analysis.json').write_text(json.dumps(s, indent=1))
        print(json.dumps(s, indent=1))
        return
    if not a.execute:
        print('Nothing run. Use --execute (needs the servers).')
        return
    out.mkdir(parents=True, exist_ok=True)
    _, ns, _ = load_agorabench()
    products = a.products or [s['product'] for s in ns.load_scenarios(AB_DIR/'datasets', a.market)]
    jobs = [(str(out), arm, a.market, [p], a.epoch, a.rounds, (be, bm), (se, sm, a.seller_temperature)) for p in products
            for arm in a.arms.split(',')]
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for r in pool.map(worker, jobs):
            rows += r
    s = summarise(rows)
    (out/'analysis.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
