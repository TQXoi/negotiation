"""Normalize only unused payloads in the upstream seller action envelope.

No selected proposal is repaired, invented, or accepted without validation.
An empty ACTIVE order remains an error. Raw normalization events are retained.
"""
import json
from pathlib import Path
from pydantic import model_validator
from magentic_marketplace.marketplace.agents.business.models import BusinessAction

AUDIT_PATH = None


def configure(path):
    global AUDIT_PATH
    AUDIT_PATH = Path(path)


class NormalizedBusinessAction(BusinessAction):
    @model_validator(mode='before')
    @classmethod
    def ignore_inactive_payload(cls, value):
        if not isinstance(value, dict):
            return value
        inactive = {'text': 'order_proposal_message', 'order_proposal': 'text_message'}.get(value.get('action_type'))
        if inactive and value.get(inactive) is not None:
            if AUDIT_PATH is not None:
                with AUDIT_PATH.open('a') as stream:
                    stream.write(json.dumps(dict(inactive_field=inactive, raw=value), ensure_ascii=False)+'\n')
            value = {**value, inactive: None}
        return value

    @model_validator(mode='after')
    def require_active_payload(self):
        active = self.text_message if self.action_type == 'text' else self.order_proposal_message
        if active is None:
            raise ValueError('Selected action must include its active payload')
        if self.action_type == 'text' and not self.text_message.content.strip():
            raise ValueError('Selected text must be non-empty')
        return self
