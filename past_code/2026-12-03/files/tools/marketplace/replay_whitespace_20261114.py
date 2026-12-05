"""Replay one exact failed request; never use test utility to select a fix."""
import json
from pathlib import Path
import sys
import urllib.request


def replay(out):
    from magentic_marketplace.marketplace.agents.customer.models import CustomerAction
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).parent/'fixtures/whitespace_failure_20261114.json'
    payload = fixture.read_bytes()
    (out/'request.json').write_bytes(payload)
    request = urllib.request.Request('http://127.0.0.1:8044/v1/chat/completions',
        data=payload, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        body = response.read()
    (out/'response.json').write_bytes(body)
    data = json.loads(body)
    choice = data['choices'][0]
    assert choice['finish_reason'] == 'stop', choice['finish_reason']
    action = CustomerAction.model_validate_json(choice['message']['content'])
    (out/'passed.json').write_text(json.dumps(dict(
        action=action.model_dump(), usage=data.get('usage'),
        scope='One exact format regression only, not policy evaluation'), indent=2))


if __name__ == '__main__':
    replay(sys.argv[1])
