"""Tests for the track-3 CLI seller shim. A fake backend; no CLI is called, no quota is used."""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import cli_seller_shim_20261122 as shim  # noqa: E402


class Fake:
    def __init__(self, results):
        self.results, self.prompts = list(results), []

    def call(self, prompt):
        self.prompts.append(prompt)
        return self.results.pop(0)


def ok(text):
    return dict(text=text, error=False, usage=dict(input_tokens=10), cost=0, model_usage=None)


@pytest.fixture
def serve(tmp_path, monkeypatch):
    monkeypatch.setattr(shim.time, 'sleep', lambda s: None)
    servers = []

    def start(backend):
        handler, state = shim.make_handler(backend, 'm', str(tmp_path/'log.jsonl'), 2)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f'http://127.0.0.1:{server.server_port}', state
    yield start
    for s in servers:
        s.shutdown()


def post(url, body):
    req = urllib.request.Request(url+'/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def body(content='seller prompt'):
    return dict(model='m', messages=[dict(role='user', content=content)], temperature=0.0, max_tokens=1024)


def test_models_and_a_normal_call(serve, tmp_path):
    fake = Fake([ok('I can offer ### SELLER_PRICE($100) ###')])
    url, _ = serve(fake)
    with urllib.request.urlopen(url+'/v1/models') as r:
        assert json.load(r)['data'][0]['id'] == 'm'
    code, out = post(url, body('the prompt'))
    assert code == 200 and out['choices'][0]['message']['content'].endswith('###') and fake.prompts == ['the prompt']
    row = json.loads((tmp_path/'log.jsonl').read_text())
    assert row['requested_temperature'] == 0.0 and not row['error']


def test_wrong_model_or_shape_is_refused(serve):
    url, _ = serve(Fake([]))
    assert post(url, dict(body(), model='other'))[0] == 400
    assert post(url, dict(body(), messages=[dict(role='system', content='x'), dict(role='user', content='y')]))[0] == 400


def test_retry_then_success(serve):
    fake = Fake([dict(text='', error=True, stderr='boom'), ok('fine')])
    url, _ = serve(fake)
    code, out = post(url, body())
    assert code == 200 and out['choices'][0]['message']['content'] == 'fine' and len(fake.prompts) == 2


def test_usage_limit_stops_everything(serve):
    fake = Fake([dict(text="You've hit your limit · resets 5pm", error=True), ok('never used')])
    url, state = serve(fake)
    assert post(url, body())[0] == 429
    assert post(url, body())[0] == 429 and len(fake.prompts) == 1 and state['stopped']


def test_claude_command_has_no_tools_and_a_neutral_system_prompt():
    cmd = shim.claude_command('claude', 'claude-opus-4-5', 'P')
    assert cmd[cmd.index('--tools')+1] == '' and cmd[cmd.index('--system-prompt')+1] == shim.NEUTRAL_SYSTEM
    assert '--no-session-persistence' in cmd and cmd[cmd.index('--model')+1] == 'claude-opus-4-5'
