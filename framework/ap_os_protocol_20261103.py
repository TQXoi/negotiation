"""Versioned OS output-protocol repair; frozen baseline remains unchanged.

Candidate generation, N, temperatures, output caps and one-repair budget stay
unchanged. Only OS evaluation requests get an unambiguous compact schema.
Actual prompts and raw responses are logged separately from legacy traces.
"""
import copy
import json
from pathlib import Path

from framework.bpg import agenticpay_baselines as original

ACTION_SCHEMA = ('Consider five strategies, select one, then return JSON only: '
                 '{"price":number,"accept":boolean,"strategy":"private explanation",'
                 '"message":"your persuasive message to the seller"}. ')
EVALUATION_MARKER = '\nFor this LOCKED first action, simulate a concrete full future dialogue'
SCHEMA = '''
OUTPUT CONTRACT FOR THIS EVALUATION (also applies to a repair):
Return one complete JSON object with only trajectory, predicted_buyer_score,
and uncertainty at top level. Do not return the candidate-generation schema.
trajectory is a nonempty array of compact objects with round, buyer_price,
seller_price, and deal. Simulate ONE concrete continuation, not alternative
branches. Start with the locked first action, then include each subsequent
negotiation round up to exact-price agreement or the deadline; stop at the
first valid deal. Use numeric prices and boolean deal. Keep entries compact,
omit per-round explanations and nested next_action objects, and fit the full
JSON within the existing output limit. predicted_buyer_score is one finite
number in [-15,100] computed using the stated formula; uncertainty is a short
string. Future buyer choices still follow the five-strategy brainstorming
policy and the budget constraint. Do not change the locked first action.
'''


def evaluation_prompt(prompt):
    if EVALUATION_MARKER not in prompt:
        return prompt
    assert prompt.count(ACTION_SCHEMA) == 1, 'Candidate prompt changed; review adapter'
    return prompt.replace(ACTION_SCHEMA,
                          'For future buyer turns, consider five strategies and select one. ', 1) + SCHEMA


class EvaluationModel:
    def __init__(self, model, trace):
        self.model, self.trace = model, trace

    def __getattr__(self, name):
        return getattr(self.model, name)

    def generate(self, prompt, *args, **kwargs):
        effective = evaluation_prompt(prompt)
        raw = self.model.generate(effective, *args, **kwargs)
        if effective != prompt and self.trace:
            with self.trace.open('a') as sink:
                sink.write(json.dumps(dict(prompt=effective, raw=raw, decoding=kwargs),
                                      ensure_ascii=False) + '\n')
        return raw


def install():
    factory = original.make_baseline_respond
    if getattr(factory, '_os_protocol_v2', False):
        return

    def make(mode, task, family, trace_path=None, n=5):
        respond = factory(mode, task, family, trace_path, n)
        if mode != 'os_adapted':
            return respond
        trace = Path(str(trace_path) + '.effective_prompts.jsonl') if trace_path else None

        def wrapped(self, history, state):
            agent = copy.copy(self)
            agent.model = EvaluationModel(self.model, trace)
            return respond(agent, history, state)
        return wrapped

    make._os_protocol_v2 = True
    original.make_baseline_respond = make
