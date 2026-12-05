#!/usr/bin/env python
"""Track 3 of 2026-11-22: serve a subscription CLI model as an OpenAI-style seller endpoint.

  python tools/cli_seller_shim_20261122.py --backend claude --model claude-opus-4-5 \
      --served-name claude-opus-4-5 --port 8053 --log runs/.../shim_calls.jsonl

The AgenticPay child process sends every seller turn as ONE user message to
/v1/chat/completions (no system prompt, temperature 0). This shim turns each request
into one non-interactive CLI call on the user's own logged-in subscription and returns
the text in the OpenAI response shape, so the existing runner needs no change.

Backends (no API keys anywhere):
  claude   the Claude Code CLI in print mode: no tools, no MCP servers, no slash
           commands, no session saved, and a one-line neutral system prompt that
           replaces the coding-agent prompt
  codex    `codex exec` with a ChatGPT login: read-only sandbox, ephemeral, run in an
           empty directory. (GPT-5.2 and GPT-5.4 are rejected for ChatGPT logins as of
           2026-11-22; current models only.)

Differences from the paper's API calls, to be reported with any result: temperature
cannot be set (the paper used 0), and the CLI adds its own request framing.

Quota protection: at most --concurrency calls at a time; every call is logged with
latency and the usage the CLI reports; the first call that reports a usage or rate
limit makes the shim refuse all further calls (HTTP 429) until it is restarted, so a
run stops instead of spending more. Responses are also cached by the runner's
AP_RESPONSE_CACHE, so a resumed run never repeats a paid call.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NEUTRAL_SYSTEM = 'You are a helpful assistant. Follow the user\'s instructions exactly.'
LIMIT_WORDS = ('usage limit', 'rate limit', 'limit reached', 'quota', 'too many requests', 'hit your limit')


def claude_command(binary, model, prompt):
    return [binary, '-p', prompt, '--model', model, '--output-format', 'json', '--tools', '', '--strict-mcp-config',
            '--disable-slash-commands', '--no-session-persistence', '--system-prompt', NEUTRAL_SYSTEM]


def codex_command(binary, model, prompt, workdir, last):
    return [binary, 'exec', '--skip-git-repo-check', '--ephemeral', '-s', 'read-only', '-C', workdir, '-m', model,
            '-o', last, prompt]


def parse_claude(stdout):
    d = json.loads(stdout)
    text = d.get('result') or ''
    return dict(text=text, error=bool(d.get('is_error')), usage=d.get('usage'), cost=d.get('total_cost_usd'),
                model_usage=d.get('modelUsage'))


class Backend:
    def __init__(self, kind, binary, model, timeout=600):
        self.kind, self.binary, self.model, self.timeout = kind, binary, model, timeout

    def call(self, prompt):
        if self.kind == 'claude':
            r = subprocess.run(claude_command(self.binary, self.model, prompt), capture_output=True, text=True, timeout=self.timeout,
                               cwd=tempfile.gettempdir())
            try:
                out = parse_claude(r.stdout)
            except json.JSONDecodeError:
                out = dict(text='', error=True, usage=None, cost=None, model_usage=None)
            out['stderr'] = r.stderr[-2000:]
            return out
        if self.kind == 'codex':
            work = tempfile.mkdtemp(prefix='codex_seller_')
            try:
                last = os.path.join(work, 'last.txt')
                r = subprocess.run(codex_command(self.binary, self.model, prompt, work, last), capture_output=True, text=True,
                                   timeout=self.timeout)
                text = Path(last).read_text() if os.path.exists(last) else ''
                return dict(text=text, error=r.returncode != 0 or not text, usage=None, cost=None, model_usage=None,
                            stderr=(r.stdout+r.stderr)[-2000:])
            finally:
                shutil.rmtree(work, ignore_errors=True)
        raise ValueError(self.kind)


def limited(result):
    blob = (result.get('text') or '')+' '+(result.get('stderr') or '')
    return result.get('error') and any(w in blob.lower() for w in LIMIT_WORDS)


def make_handler(backend, served_name, log_path, concurrency, retries=2):
    gate = threading.Semaphore(concurrency)
    state = dict(stopped=None)
    lock = threading.Lock()

    def log(row):
        with lock, open(log_path, 'a') as f:
            f.write(json.dumps(row)+'\n')

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.rstrip('/') == '/v1/models':
                return self._send(200, dict(object='list', data=[dict(id=served_name, object='model')]))
            self._send(404, dict(error='not found'))

        def do_POST(self):
            if self.path.rstrip('/') != '/v1/chat/completions':
                return self._send(404, dict(error='not found'))
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            if req.get('model') != served_name:
                return self._send(400, dict(error=f"this endpoint serves {served_name}, not {req.get('model')}"))
            messages = req.get('messages') or []
            if len(messages) != 1 or messages[0].get('role') != 'user':
                return self._send(400, dict(error='expected exactly one user message, as the AgenticPay child sends'))
            if state['stopped']:
                return self._send(429, dict(error=f"shim stopped after a usage/rate limit: {state['stopped']}"))
            prompt = messages[0]['content']
            with gate:
                for attempt in range(retries+1):
                    start = time.time()
                    try:
                        result = backend.call(prompt)
                    except subprocess.TimeoutExpired:
                        result = dict(text='', error=True, usage=None, cost=None, model_usage=None, stderr='timeout')
                    log(dict(time=start, seconds=round(time.time()-start, 2), attempt=attempt, prompt_chars=len(prompt),
                             error=result['error'], text=result['text'], usage=result.get('usage'), cost=result.get('cost'),
                             model_usage=result.get('model_usage'), stderr=result.get('stderr') if result['error'] else None,
                             requested_temperature=req.get('temperature')))
                    if limited(result):
                        state['stopped'] = (result.get('text') or result.get('stderr') or '')[:300]
                        return self._send(429, dict(error='usage or rate limit reached; shim stopped'))
                    if not result['error'] and result['text'].strip():
                        break
                    time.sleep(10*(attempt+1))
                else:
                    return self._send(502, dict(error='CLI call failed', detail=(result.get('text') or result.get('stderr') or '')[:500]))
            self._send(200, dict(id='cli-shim', object='chat.completion', model=served_name,
                                 choices=[dict(index=0, message=dict(role='assistant', content=result['text']), finish_reason='stop')],
                                 usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)))
    return Handler, state


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backend', choices=['claude', 'codex'], required=True)
    parser.add_argument('--binary', default=None)
    parser.add_argument('--model', required=True)
    parser.add_argument('--served-name', required=True)
    parser.add_argument('--port', type=int, default=8053)
    parser.add_argument('--concurrency', type=int, default=2)
    parser.add_argument('--log', required=True)
    args = parser.parse_args()
    binary = args.binary or shutil.which(args.backend)
    if not binary:
        raise SystemExit(f'{args.backend} CLI not found; pass --binary')
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    handler, _ = make_handler(Backend(args.backend, binary, args.model), args.served_name, args.log, args.concurrency)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler)
    print('serving', args.served_name, 'via', args.backend, binary, 'on', args.port, flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
