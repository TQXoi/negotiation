"""Official Magentic protocol and agents with a controlled sequential scheduler.

Runs one isolated market per arm/seed. No evaluator data are passed to buyers.
The official customer's prompts/actions are retained; economic/budget context
and transport settings are common additions. This is NOT an async paper repro.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BENCH = Path(os.environ.get('BPG_MARKETPLACE_ROOT', str(ROOT/'external_upstreams/magentic-marketplace') if (ROOT/'external_upstreams/magentic-marketplace').exists() else str(ROOT.parent/'benchmarks/magentic-marketplace')))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def install_transport(seed, out):
    from framework.marketplace.raw_transport_20261114 import install
    install(out / "raw_completions.jsonl")
    from magentic_marketplace.marketplace.agents.base import BaseSimpleMarketplaceAgent
    from magentic_marketplace.marketplace.agents.business.models import BusinessAction
    from magentic_marketplace.marketplace.agents.customer.models import CustomerAction
    from framework.marketplace.action_envelopes_20261116 import CustomerEnvelope, BusinessEnvelope
    original = BaseSimpleMarketplaceAgent.generate_struct

    async def generate(self, prompt, response_format, **kwargs):
        requested_format = response_format
        if response_format is BusinessAction:
            response_format = BusinessEnvelope
        elif response_format is CustomerAction:
            response_format = CustomerEnvelope
        prompt += ('\nOUTPUT FORMAT: Return a compact JSON object matching one schema branch. '
                   'Sending messages requires at least one actual text or payment; include the recipient and content. '
                   'For search include the query and a positive page number. Use check_messages to read replies. '
                   'Omit fields absent from the selected branch. Keep reason to one sentence. Avoid repetition.')
        if hasattr(self, 'customer'):
            prompt += ('\nCOMMON EXPERIMENT CONTEXT: Your items and reference prices are '+
                       json.dumps(self.customer.menu_features)+'. Required amenities: '+
                       json.dumps(self.customer.amenity_features)+
                       '. Value for satisfying ALL requirements = twice the sum of reference prices. '
                       'Utility is that value (only if requirements are met) minus all payments. '
                       'At most 3 distinct businesses, 6 text messages, and 24 actions. '
                       f'Text messages already sent: {getattr(self, "_text_count", 0)}; '
                       f'distinct businesses contacted: {getattr(self, "_contacts", [])}. '
                       'You may decline a negative-utility purchase.')
        kwargs.update(seed=seed, extra_body={'chat_template_kwargs': {'enable_thinking': False}})
        value, metadata = await original(self, prompt, response_format, **kwargs)
        with (out/'llm_usage.jsonl').open('a') as f:
            f.write(json.dumps(dict(agent=self.id, schema=response_format.__name__,
                                   **metadata.model_dump()))+'\n')
        if requested_format in (CustomerAction, BusinessAction):
            value = value.to_action()
        return value, metadata
    BaseSimpleMarketplaceAgent.generate_struct = generate


async def run(args):
    os.environ.update(OPENAI_API_KEY='dummy', OPENAI_BASE_URL=args.endpoint,
                      LLM_PROVIDER='openai', LLM_MODEL=args.model,
                      LLM_TEMPERATURE='0.3', LLM_MAX_TOKENS='4096', LLM_MAX_CONCURRENCY='1')
    from magentic_marketplace.experiments.utils import load_businesses_from_yaml, load_customers_from_yaml
    from magentic_marketplace.marketplace.agents import BusinessAgent, CustomerAgent
    from magentic_marketplace.marketplace.agents.customer.models import CustomerAction
    from magentic_marketplace.marketplace.protocol.protocol import SimpleMarketplaceProtocol
    from magentic_marketplace.platform.database import connect_to_sqlite_database
    from magentic_marketplace.platform.launcher import MarketplaceLauncher
    from magentic_marketplace.experiments.run_analytics import run_analytics
    if args.arm in ('og_adapted', 'os_adapted'):
        from framework.marketplace.baselines_20261115 import BaselineCustomer as StructuredCustomer
    elif args.arm == 'bpg_nocost':
        from framework.marketplace.bpg_v1_nocost import StructuredCustomer
    else:
        from framework.marketplace.bpg_v0 import StructuredCustomer
    from framework.marketplace.compat import install_unique_proposal_counter

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    install_transport(args.seed, out)
    install_unique_proposal_counter()
    sources = [Path(__file__).resolve(), ROOT/'framework/marketplace/bpg_v1_nocost.py',
               ROOT/'framework/marketplace/bpg_v0.py', ROOT/'framework/marketplace/compat.py',
               ROOT/'framework/marketplace/schema_recovery_20261114.py',
               ROOT/'framework/marketplace/raw_transport_20261114.py',
               ROOT/'framework/marketplace/baselines_20261115.py', ROOT/'framework/marketplace/action_envelopes_20261116.py']
    data = BENCH/'data'/args.dataset
    manifest = dict(arm=args.arm, seed=args.seed, dataset=args.dataset,
        upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=BENCH, text=True).strip(),
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        data={str(p.relative_to(BENCH)):hashlib.sha256(p.read_bytes()).hexdigest() for p in data.rglob('*.yaml')},
        guided_decoding_backend='guidance:disable-any-whitespace',
        model=args.model, endpoint=args.endpoint, temperature=.3, max_tokens=4096,
        search='lexical', bandwidth=3, max_steps=24, distinct_contacts=3, text_budget=6,
        scheduler='sequential customer action then seller reply barrier; not original async timing',
        common_protocol_fix='Increment missing upstream customer_proposal_counts on new stored proposals; unique IDs for all methods.',
        common_output_style='Compact JSON with action-dependent required payload; 4096 max tokens; raw completions retained.',
        common_schema_adapter='Typed action branches require active payload and nonempty send; exact conversion to original action types; no synthesized content.',
        common_budget_feedback='Expose used budget in all LLM calls; explicitly report blocked sends to buyer history.',
        information='Only name/description/rating from search, received messages, own customer requirements/prices.',
        baseline_adaptation='OG fixed acceptance cap + narrator; OS 5 independently prompted candidates and imagined continuations; shared quoted evidence reader and legal catalog; not paper replicas.',
        os_decoding='candidate temperature 0.7; simulation 0.2; same 4096 token cap; at most 10 planning calls per decision; exact end evaluated as zero',
        market_timeout_seconds=7200, offline_artifacts=[], bpg='bpg_nocost: v0 minus artificial inquiry shadow cost; bpg_v0: unchanged control')
    save(out/'manifest.json', manifest)
    businesses = load_businesses_from_yaml(data/'businesses')
    customers = load_customers_from_yaml(data/'customers')
    random.Random(args.seed).shuffle(businesses)
    random.Random(args.seed).shuffle(customers)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port=sock.getsockname()[1]
    db = out/'market.db'
    launcher = MarketplaceLauncher(protocol=SimpleMarketplaceProtocol(),
        database_factory=lambda:connect_to_sqlite_database(str(db)),
        port=port, server_log_level='warning', experiment_name=out.name)
    agents=[]
    errors=[]
    try:
        async with launcher:
            sellers=[BusinessAgent(b, launcher.server_url, polling_interval=0) for b in businesses]
            buyers=[]
            for c in customers:
                kw=dict(search_algorithm='lexical', search_bandwidth=3, polling_interval=0, max_steps=24)
                buyer = (CustomerAgent(c, launcher.server_url, **kw) if args.arm=='official'
                         else StructuredCustomer(c, launcher.server_url, mode=args.arm,
                              trace_path=out/'decisions.jsonl', **kw))
                buyers.append(buyer)
            agents=sellers+buyers
            for agent in agents:
                await agent.client.connect()
                registered=await agent.client.agents.register(agent.profile)
                assert registered.id==agent.id, 'Expected stable profile ID'
                agent.client.set_agent_id(registered.id)
                await agent.on_started()
            for buyer in buyers:
                contacts=set(); text_count=0
                buyer._contacts=[];buyer._text_count=0
                for step in range(1,25):
                    if buyer.will_shutdown:break
                    buyer.conversation_step=step
                    action=await buyer._generate_customer_action()
                    if action is None:
                        errors.append(dict(customer=buyer.id, step=step, error='LLM action generation returned None'))
                        raise RuntimeError('Official buyer generation failed; do not treat as a valid low score')
                    proposed=action.model_dump()
                    budget_blocked=False
                    if action.action_type=='send_messages' and action.messages:
                        kept=[]
                        for msg in action.messages.text_messages:
                            if text_count>=6 or (msg.to_business_id not in contacts and len(contacts)>=3):
                                budget_blocked=True
                                continue
                            contacts.add(msg.to_business_id);text_count+=1;kept.append(msg)
                        action.messages.text_messages=kept
                        if not kept and not action.messages.pay_messages:
                            action=CustomerAction(action_type='check_messages', reason='Shared interaction cap reached')
                    await buyer._execute_customer_action(action)
                    buyer._contacts=sorted(contacts);buyer._text_count=text_count
                    if budget_blocked:
                        buyer._event_history.append(
                            f'INTERACTION BUDGET: {text_count}/6 text messages used; '
                            f'{len(contacts)}/3 distinct businesses contacted. '
                            'Some requested text messages were NOT sent because the cap was reached. '
                            'You may still read replies, pay for an existing proposal, or end without purchase.')
                    # All contacted sellers respond before the next customer action;
                    # avoid compute-speed advantages and empty polling races.
                    for seller in sellers:
                        await seller.step()
                    with (out/'actions.jsonl').open('a') as f:
                        f.write(json.dumps(dict(customer=buyer.id, step=step, proposed=proposed,
                                               executed=action.model_dump(), contacts=sorted(contacts),
                                               text_count=text_count))+'\n')
                    save(out/'status.json', dict(stage='running', customer=buyer.id, step=step,
                         updated_utc=datetime.now(timezone.utc).isoformat()))
                await buyer.logger.flush()
            for agent in agents:
                await agent.logger.flush()
                await agent.client.close()
            agents=[]
        analytics=await run_analytics(str(db), 'sqlite', save_to_json=False, print_results=False)
        save(out/'analytics.json', analytics.model_dump(mode='json'))
        # Inspect vendor error logs; vendor business loop can recover failures.
        import sqlite3
        with sqlite3.connect(db) as connection:
            log_schema=connection.execute('PRAGMA table_info(logs)').fetchall()
            seen=set()
            for (raw,) in connection.execute('SELECT data FROM actions'):
                row=json.loads(raw)
                if row['result'].get('is_error'):
                    continue
                message=row['request']['parameters'].get('message',{})
                if message.get('type')=='order_proposal':
                    assert message['id'] not in seen, 'Duplicate proposal ID remains'
                    seen.add(message['id'])
        save(out/'audit.json', dict(completed=True, runner_errors=errors,
             buyer_count=len(buyers), seller_count=len(sellers), log_schema=log_schema,
             unique_proposal_ids=True, proposal_count=len(seen), failed_llm_calls=analytics.failed_llm_calls,
             note='Smoke pilot, not statistical evidence. Official analytics preserves invalid proposals and unmet needs.'))
        save(out/'status.json', dict(stage='complete', updated_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException:
        save(out/'status.json', dict(stage='failed', error=traceback.format_exc()))
        raise
    finally:
        for agent in agents:
            try:
                await agent.logger.flush()
                await agent.client.close()
            except Exception:
                pass


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['official','fixed_batch','bpg_v0','bpg_nocost','og_adapted','os_adapted'], required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=2026111301)
    parser.add_argument('--dataset', default='mexican_3_9')
    parser.add_argument('--endpoint', default='http://127.0.0.1:8043/v1')
    parser.add_argument('--model', default='Qwen3-14B')
    args=parser.parse_args()
    asyncio.run(asyncio.wait_for(run(args), timeout=7200))
