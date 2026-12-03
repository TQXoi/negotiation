"""OS schema v3: concise candidate serialization, unchanged sampling budgets.

This is a new prompt version, never pooled with the failed v2 campaign.
The caller separately installs the public context/confirmation adapter.
"""
import copy
import json
from pathlib import Path

from framework.bpg import agenticpay_baselines as original
from framework.ap_os_protocol_20261103 import ACTION_SCHEMA, EVALUATION_MARKER, evaluation_prompt

CANDIDATE_SCHEMA = (
    'Consider five strategies, select one, then return one complete JSON object only: '
    '{"price":number,"accept":boolean,"strategy":"brief private rationale",'
    '"message":"your persuasive message to the seller"}. '
    'Keep strategy to at most 20 words and message to at most 80 words. '
    'Finish the JSON object within the existing output limit; do not include '
    'extended deliberation or repeat alternative interpretations. '
)


def compact_prompt(prompt):
    if EVALUATION_MARKER in prompt:
        return evaluation_prompt(prompt)
    if ACTION_SCHEMA in prompt:
        assert prompt.count(ACTION_SCHEMA) == 1
        return prompt.replace(ACTION_SCHEMA, CANDIDATE_SCHEMA, 1)
    return prompt


class CompactModel:
    def __init__(self, model, trace):
        self.model, self.trace = model, trace

    def __getattr__(self, name):
        return getattr(self.model, name)

    def generate(self, prompt, *args, **kwargs):
        effective = compact_prompt(prompt)
        raw = self.model.generate(effective, *args, **kwargs)
        if self.trace:
            with self.trace.open('a') as sink:
                sink.write(json.dumps(dict(prompt=effective, raw=raw, decoding=kwargs),
                                      ensure_ascii=False) + '\n')
        return raw


def install():
    factory = original.make_baseline_respond
    if getattr(factory, '_os_protocol_v3', False):
        return

    def make(mode, task, family, trace_path=None, n=5):
        respond = factory(mode, task, family, trace_path, n)
        if mode != 'os_adapted':
            return respond
        trace = Path(str(trace_path) + '.effective_prompts.jsonl') if trace_path else None

        def wrapped(self, history, state):
            agent = copy.copy(self)
            agent.model = CompactModel(self.model, trace)
            return respond(agent, history, state)
        return wrapped

    make._os_protocol_v3 = True
    original.make_baseline_respond = make
