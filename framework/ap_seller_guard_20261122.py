"""Track 1 of 2026-11-22: the official AgenticPay seller, made to respect its own minimum.

A MODIFIED BENCHMARK. Results with this seller must be labelled "AgenticPay with a
constrained seller" and never compared with the paper's tables. The official files
under benchmarks/AgenticPay_paper_1a347cf are not edited; this module patches the
seller inside each task's child process only.

Two layers, both applied to every buyer arm alike:

  prompt   the line "Be willing to negotiate but don't go below your minimum
           acceptable price" is added to the seller's reminders. It is copied
           verbatim from the official seller prompt, where it is commented out
           (agenticpay/agents/seller_agent.py of snapshot 1a347cf).
  guard    if the price the environment would read from the seller's message is
           below that seller's minimum, every SELLER_PRICE tag in the message is
           replaced by the seller's own last valid ask (or its initial price when
           it has none), and the tag is appended when the message had none.
           The replacement never depends on the minimum itself, so the guard does
           not reveal the floor beyond "the seller did not go lower" (the leak
           found in SimpleEnv's overwrite, report section 11.5, is avoided).

The price is read exactly as the official environment reads it
(`_extract_price` of the task environments: last labelled tag, then a
"### $X ###" tag, then free-text fallbacks). Every guard event is logged with
the original text to AP_SELLER_GUARD_LOG.
"""
import json
import re
import threading

LINE_ANCHOR = 'Never reveal it.\n'
ADDED_LINE = "- Be willing to negotiate but don't go below your minimum acceptable price\n"
LABELLED = re.compile(r'###\s*(?:BUYER_PRICE|SELLER_PRICE)\s*\(\$([\d,]+\.?\d*)\)\s*###', re.I)
SELLER_TAG = re.compile(r'###\s*SELLER_PRICE\s*\(\$[\d,]+\.?\d*\)\s*###', re.I)
HASHED = re.compile(r'###\s*\$([\d,]+\.?\d*)\s*###', re.I)
FALLBACKS = [r'\$([\d,]+\.?\d*)', r'([\d,]+\.?\d*)\s*dollars?', r'([\d,]+\.?\d*)\s*USD', r'price.*?([\d,]+\.?\d*)',
             r'offer.*?([\d,]+\.?\d*)']
_lock = threading.Lock()


def _parse(s):
    try:
        x = float(s.replace(',', ''))
    except ValueError:
        return None
    return x if x > 0 else None


def env_price(text):
    """Copy of the official `_extract_price` (same patterns, same order, last match)."""
    for pattern in (LABELLED, HASHED):
        found = pattern.findall(text)
        if found and _parse(found[-1]) is not None:
            return _parse(found[-1])
    for pattern in FALLBACKS:
        found = re.findall(pattern, text, re.I)
        if found and _parse(found[-1]) is not None:
            return _parse(found[-1])
    return None


def add_line(prompt):
    """The official reminder block with the commented-out line restored."""
    if prompt.count(LINE_ANCHOR) != 1:
        return prompt, False
    return prompt.replace(LINE_ANCHOR, LINE_ANCHOR+ADDED_LINE), True


def tag(price):
    return f'### SELLER_PRICE(${price:.2f}) ###'


def guard(text, minimum, last_valid, initial):
    """(new text, event or None). Pure."""
    price = env_price(text)
    if price is None or minimum is None or price >= minimum-1e-9:
        return text, None
    candidates = [x for x in (last_valid, initial) if x is not None and x >= minimum-1e-9]
    replacement = candidates[0] if candidates else float(minimum)
    if SELLER_TAG.search(text):
        new = SELLER_TAG.sub(tag(replacement), text)
    else:
        new = text.rstrip()+'\n'+tag(replacement)
    assert abs(env_price(new)-replacement) < 0.01, (new, replacement)
    return new, dict(original_price=price, replacement=replacement,
                     source='last_valid' if replacement == last_valid else ('initial' if replacement == initial else 'minimum'))


def install(sa, cl, role, log_path):
    """sa: agenticpay.agents.seller_agent; cl: agenticpay.models.custom_llm; role: the child's thread-local seller flag."""
    inner_api = cl.CustomLLM.model_api

    def model_api(self, input_str, *args, **kwargs):
        if getattr(role, 'seller', False) and getattr(_local, 'active', False):
            input_str, ok = add_line(input_str)
            _local.prompt_patched = ok
        return inner_api(self, input_str, *args, **kwargs)
    cl.CustomLLM.model_api = model_api
    inner_respond = sa.SellerAgent.respond

    def respond(self, conversation_history, current_state):
        _local.active, _local.prompt_patched = True, None
        try:
            text = inner_respond(self, conversation_history, current_state)
        finally:
            _local.active = False
        minimum = self.seller_min_price or (self.context or {}).get('min_price')
        minimum = float(minimum) if isinstance(minimum, (int, float)) else None
        initial = (self.context or {}).get('initial_price')
        initial = float(initial) if isinstance(initial, (int, float)) else None
        new, event = guard(text, minimum, getattr(self, '_guard_last_valid', None), initial)
        price = env_price(new)
        if price is not None and minimum is not None and price >= minimum-1e-9:
            self._guard_last_valid = price
        with _lock, open(log_path, 'a') as f:
            f.write(json.dumps(dict(seller=getattr(self, 'name', None), prompt_patched=_local.prompt_patched,
                                    guarded=event is not None, event=event, original=text if event else None,
                                    price=price))+'\n')
        return new
    sa.SellerAgent.respond = respond


_local = threading.local()
