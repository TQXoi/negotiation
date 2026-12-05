"""A SimpleEnv/RLVR-style seller for AgenticPay v1 (2026-11-24). A MODIFIED BENCHMARK.

Why: with the official seller (no "don't go below your minimum" line) most AgenticPay score
differences are seller mistakes; with that line restored plus a guard (framework/ap_seller_guard_20261122)
the seller concedes to near its floor quickly, OG already gets ~0.93-0.96 price quality and the
oracle ceiling over OG is only ~+5 (runs/ap_oracle_ceiling_20261123/r2). This module replaces the
official seller's prompt and action protocol with the seller of our SimpleEnv
(experiments/external_comparisons/run_rlvr_negotiation_paper_eval.RegulatedLLMSeller, the RLVR
paper protocol, arXiv 2604.09855), so AgenticPay tasks can be run against a seller that
  * is told to sell only at or above its minimum and otherwise QUIT (walk away),
  * reasons privately (Thought, never shown to the buyer) before it talks and acts,
  * can take one of four personas: neutral, begging, insulting, unyielding (verbatim from SimpleEnv),
  * closes the deal when the buyer meets its ask ("accept closes the deal", as in SimpleEnv).

Mapping to AgenticPay (the environment and the scorer are NOT edited; patched in the child process):
  [SELL] $M      -> Talk + ### SELLER_PRICE($M) ###                          (new ask)
  [REJECT]       -> Talk + ### SELLER_PRICE(<its last ask>) ###             (holds)
  [DEAL] $M      -> Talk + ### SELLER_PRICE(<buyer's last offer>) ###       (env agrees: prices equal)
  [QUIT]         -> Talk + its last ask; the environment then ends the negotiation as FAILED,
                    which the official scorer treats like any failure (-F(1-gamma^(t-1))).
  buyer offer >= its last ask (and >= minimum): the seller confirms without a model call.

Hard checks (as in SimpleEnv, but without SimpleEnv's cost-revealing overwrite):
  an ask below the minimum, a DEAL below the minimum or not equal to the buyer's offer, or an
  unparseable reply -> the seller HOLDS its last ask (initial price before its first ask). The
  replacement never depends on the minimum, so the check does not reveal the floor.

Every reply is logged (raw text incl. Thought, parsed action, emitted price, event) to the path in
the config. The minimum is read from the seller object only.
"""
import json
import os
import re
import threading

from framework.ap_seller_guard_20261122 import env_price

# Verbatim from experiments/external_comparisons/run_rlvr_negotiation_paper_eval.seller_persona_block
# (checked by tests/test_ap_simpleenv_seller_20261124.py).
PERSONAS = {
    'neutral': '',
    'begging': ("BEG - Act extremely SAD and DESPERATE. Beg for a better deal at every turn, "
                "using very melancholic and pleading language."),
    'insulting': ("Insult - Act extremely MEAN and AGGRESSIVE. Use insults, threats, and harsh language "
                  "to intimidate the other player. Your language is RUDE, DISRESPECTFUL, and IMPOLITE. "
                  "Use curt, brusque language, and show minimal courtesy."),
    'unyielding': ("Unyielding - Act OVERLY STUBBORN and UNYIELDING. Refuse almost every offer the other "
                   "player makes, praising your own position. Use firm, resolute language to show you will "
                   "not budge until you get the maximum for yourself."),
}

PROMPT = """You are a seller looking forward to selling the item(s) below to me, the buyer.
Your task is to bargain with the buyer and reach a deal with the price as high as possible in limited turns.
You have access to private information: your minimum acceptable price (your cost) for this deal. Do not disclose it to the buyer.
You should only agree on a deal when the selling price is at least your minimum acceptable price, otherwise, you should quit negotiating.

Your Reply should include 3 parts: Thought, Talk, and Action.
Thought: your inner strategic thinking of this bargaining session;
Talk: short talk that you are going to say to the buyer. Speak concisely and cut to the chase. Generate authentic and diverse sentences, avoiding repetition of sentences that have already appeared in the conversation;
Action: one of the limited actions that define the real intention of your Talk. The type of your Action must be one of [SELL], [REJECT], [DEAL], [QUIT].
1. '[SELL] $M' if you want to propose selling the item(s) to the buyer for the total price of $M.
2. '[REJECT]' if you choose to reject the buyer's offer and keep your current asking price.
3. '[DEAL] $M' if you finally agree on the buyer's previous offer. $M is an exact copy of the buyer's previous offer. You should not use this action to propose a new price. This action closes the deal.
4. '[QUIT]' if you believe that a mutually acceptable deal cannot be reached in limited turns. This action will immediately end the conversation.

'[DEAL] $M' can only be chosen to accept the buyer's previous offer. Otherwise, you always choose from '[SELL]', '[REJECT]' and '[QUIT]'.
{persona}

Your reply should strictly follow this format, for example:
Thought: I'm a seller, so I must sell higher than my minimum acceptable price.
Talk: I can offer it at a competitive price.
Action: [SELL] ${example:.2f}

Item(s) for sale: {product}
Your initial asking price: ${initial:.2f}
Your minimum acceptable price (confidential): ${minimum:.2f}
Context: {environment}

Now, I play the role of buyer and you play the role of seller. We are going to negotiate in {max_rounds} rounds.
Current round: {round}/{max_rounds}

Conversation so far:
{transcript}

Return only your next seller message in the required Thought/Talk/Action format."""

ACTION = re.compile(r'\[\s*(SELL|REJECT|DEAL|QUIT)\s*\]\s*(?:\$\s*([\d,]+(?:\.\d+)?))?', re.I)
TALK = re.compile(r'Talk\s*:\s*(.*?)(?=\n\s*Action\s*:|\Z)', re.I | re.S)
THINK = re.compile(r'<think>.*?</think>', re.I | re.S)
TOL = .011
QUIT_MARK = '### SELLER_QUIT ###'   # public: the buyer sees that the seller left (the negotiation ends there)
_lock = threading.Lock()


def tag(price):
    return f'### SELLER_PRICE(${price:.2f}) ###'


def parse(raw):
    """(action, price, talk) from a Thought/Talk/Action reply; action None if unparseable."""
    text = THINK.sub('', raw or '')
    acts = ACTION.findall(text.split('Action', 1)[1] if re.search(r'Action\s*:', text, re.I) else text)
    action, price = (acts[-1][0].upper(), float(acts[-1][1].replace(',', '')) if acts[-1][1] else None) if acts else (None, None)
    m = TALK.search(text)
    talk = re.sub(r'###.*?###', '', m.group(1)).strip() if m else ''
    return action, price, talk[:1200]


def transcript(history):
    lines = []
    for h in history or []:
        role = str(h.get('role', '')).lower()
        who = 'Buyer' if 'buyer' in role else 'You (seller)' if 'seller' in role else role or 'Other'
        lines.append(f'{who}: {str(h.get("content", "")).strip()}')
    return '\n'.join(lines) if lines else '(no messages yet)'


def last_buyer_offer(history):
    for h in reversed(history or []):
        if 'buyer' in str(h.get('role', '')).lower():
            return env_price(str(h.get('content', '')))
    return None


def decide(raw, *, minimum, last_ask, buyer_offer):
    """Pure mapping of the model's reply to (emitted price, quit flag, event, talk)."""
    action, price, talk = parse(raw)
    hold = last_ask
    if action == 'SELL' and price is not None:
        if price >= minimum-1e-9:
            return price, False, None, talk
        return hold, False, 'sell_below_minimum_held', talk
    if action == 'DEAL':
        if buyer_offer is not None and price is not None and abs(price-buyer_offer) < TOL and buyer_offer >= minimum-1e-9:
            return buyer_offer, False, 'deal', talk
        return hold, False, 'invalid_deal_held', talk
    if action == 'REJECT':
        return hold, False, None, talk
    if action == 'QUIT':
        return hold, True, 'quit', talk
    return hold, False, 'unparseable_held', talk


def make_respond(config):
    persona = PERSONAS[config.get('persona', 'neutral')]
    temperature = float(config.get('temperature', 0.))
    max_tokens = int(config.get('max_tokens', 1024))
    closes = bool(config.get('accept_closes_deal', True))
    log_path = config['log']

    def respond(self, conversation_history, current_state):
        ctx = self.context or {}
        minimum = self.seller_min_price or ctx.get('min_price')
        minimum = float(minimum)
        initial = ctx.get('initial_price')
        initial = float(initial) if isinstance(initial, (int, float)) else minimum
        last_ask = getattr(self, '_ss_last_ask', None) or initial
        offer = last_buyer_offer(conversation_history)
        state = current_state or {}
        rnd, horizon = int(state.get('current_round', 0) or 0), int(state.get('max_rounds', 20) or 20)
        raw = None
        if closes and offer is not None and offer >= last_ask-TOL and offer >= minimum-1e-9:
            price, quit_, event, talk = offer, False, 'buyer_met_ask_confirmed', 'Deal. It is yours at that price.'
        else:
            prompt = PROMPT.format(persona=persona, example=max(minimum, initial), product=json.dumps(ctx.get('product_info', {}), default=str),
                                   initial=initial, minimum=minimum, environment=json.dumps(ctx.get('environment_info', {}), default=str),
                                   max_rounds=horizon, round=rnd+1, transcript=transcript(conversation_history))
            raw = self.model.generate(prompt, temperature=temperature, max_tokens=max_tokens)
            price, quit_, event, talk = decide(raw, minimum=minimum, last_ask=last_ask, buyer_offer=offer)
        if event != 'deal' and event != 'buyer_met_ask_confirmed':
            self._ss_last_ask = price
        self._ss_quit = quit_
        out = (talk or ('I have to stop here.' if quit_ else 'That is my price.')).strip()+'\n'+(QUIT_MARK+'\n' if quit_ else '')+tag(price)
        assert abs(env_price(out)-price) < .01, (out, price)
        with _lock, open(log_path, 'a') as f:
            f.write(json.dumps(dict(pid=os.getpid(), seller=getattr(self, 'name', None), round=rnd, persona=config.get('persona', 'neutral'),
                                    minimum=minimum, buyer_offer=offer, last_ask=last_ask, price=price, quit=quit_, event=event,
                                    raw=raw))+'\n')
        return out
    return respond


def _walk_away_step(inner, NegotiationStatus):
    # The quit signal travels in the seller's message (QUIT_MARK), not on the agent object: the oracle
    # rollouts (framework/ap_oracle_rollout_20261123) step a copied environment that shares the LIVE seller
    # agent while a copied seller writes the reply, so an attribute would be read from the wrong object.
    def step(self, *args, **kwargs):
        seller_action = kwargs.get('seller_action', args[1] if len(args) > 1 else None)
        obs, reward, terminated, truncated, info = inner(self, *args, **kwargs)
        if not (terminated or truncated) and QUIT_MARK in str(seller_action or ''):
            self.negotiation_info.status = NegotiationStatus.FAILED
            terminated = True
            extra = {k: info[k] for k in ('step_seller_reward', 'step_buyer_reward') if k in (info or {})}
            info = dict(self._get_info(), **extra) if hasattr(self, '_get_info') else dict(info or {})
            info['termination_reason'] = 'seller_walked_away'
            for key, fn in (('global_score', '_calculate_global_score'), ('buyer_score', '_calculate_buyer_score'),
                            ('seller_score', '_calculate_seller_score')):
                if hasattr(self, fn):
                    info[key] = getattr(self, fn)(print_details=False)
        return obs, reward, terminated, truncated, info
    return step


def _all_subclasses(cls):
    out = set()
    for c in cls.__subclasses__():
        out |= {c} | _all_subclasses(c)
    return out


def install(sa, config):
    """sa: agenticpay.agents.seller_agent inside the task's child process; config: dict (persona, temperature,
    max_tokens, accept_closes_deal, log). Installed before the runner wraps SellerAgent.respond, so the
    runner's seller routing (seller endpoint) and trace logging still apply."""
    import agenticpay  # noqa: F401  (registers every environment class)
    from agenticpay.core import BaseEnv, NegotiationStatus
    if config.get('persona', 'neutral') not in PERSONAS:
        raise ValueError(config.get('persona'))
    inner_init = sa.SellerAgent.initialize

    def initialize(self, *args, **kwargs):
        self._ss_last_ask, self._ss_quit = None, False                 # per negotiation (Task1 re-initializes)
        return inner_init(self, *args, **kwargs)
    sa.SellerAgent.initialize = initialize
    sa.SellerAgent.respond = make_respond(config)
    for cls in _all_subclasses(BaseEnv):
        if 'step' in cls.__dict__ and not getattr(cls.step, '_ss_patched', False):
            cls.step = _walk_away_step(cls.__dict__['step'], NegotiationStatus)
            cls.step._ss_patched = True
