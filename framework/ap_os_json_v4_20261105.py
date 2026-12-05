"""Explicit OS candidate-format variant. Constrain JSON syntax at decoding time.

No post-hoc repair, price changes, extra model calls, or hidden information.
Evaluation and seller calls retain their existing decoding configuration.
"""
import copy

CANDIDATE_MARKER = 'Consider five strategies, select one, then return one complete JSON object only:'
SCHEMA = {
    'type': 'object',
    'properties': {'price': {'type': 'number'}, 'accept': {'type': 'boolean'},
                   'strategy': {'type': 'string'}, 'message': {'type': 'string'}},
    'required': ['price', 'accept', 'strategy', 'message'],
    'additionalProperties': False,
}


def constrain(payload, *, buyer):
    text = '\n'.join(str(m.get('content', '')) for m in payload.get('messages', []))
    if not buyer or CANDIDATE_MARKER not in text:
        return payload
    result = copy.deepcopy(payload)
    result['guided_json'] = copy.deepcopy(SCHEMA)
    return result
