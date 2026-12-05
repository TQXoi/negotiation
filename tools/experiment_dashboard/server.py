"""Read-only dashboard for an existing experiment monitor. No model/GPU calls."""
from __future__ import annotations

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
TZ = ZoneInfo('Asia/Shanghai')


def atomic(path, text):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text, encoding='utf-8')
    temp.replace(path)


def public_snapshot(source):
    data = json.loads(source.read_text())
    # Only experiment aggregates and GPU telemetry are sent to the browser.
    data['services'] = {
        'status': data.get('services', {}).get('status'),
        'servers': [dict(role=s['role'], gpu={'index': s['gpu']['index']})
                    for s in data.get('services', {}).get('servers', [])]
    }
    data['gpus'] = [{k: v for k, v in g.items() if k != 'uuid'} for g in data.get('gpus', [])]
    return data


class Dashboard:
    def __init__(self, run):
        self.run = run
        self.out = run / 'dashboard'
        self.history = self.out / 'hourly'
        self.history.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.last_hour = None
        self.last_state = None
        self.bundle = None
        existing = sorted(self.history.glob('*.json'))
        if existing:
            previous = json.loads(existing[-1].read_text())
            self.last_hour = datetime.fromisoformat(previous['time']).astimezone(TZ).strftime('%Y%m%d_%H')
            self.last_state = previous['status'].get('state')

    def refresh(self):
        data = public_snapshot(self.run / 'monitor/latest.json')
        stamp = datetime.fromisoformat(data['time']).astimezone(TZ)
        hour = stamp.strftime('%Y%m%d_%H')
        state = data['status'].get('state')
        # Key by source hour, so a stale monitor never fabricates a new observation.
        if hour != self.last_hour or (self.last_state != state and state != 'running'):
            atomic(self.history / (stamp.strftime('%Y%m%d_%H%M%S') + '.json'),
                   json.dumps(data, ensure_ascii=False))
            self.last_hour, self.last_state = hour, state
        past = [json.loads(p.read_text()) for p in sorted(self.history.glob('*.json'))]
        bundle = dict(current=data, history=past, generated_at=datetime.now(TZ).isoformat(timespec='seconds'))
        payload = json.dumps(bundle, ensure_ascii=False).replace('<', '\\u003c')
        html = (HERE / 'index.html').read_text().replace('__DASHBOARD_DATA__', payload)
        atomic(self.out / 'index.html', html)
        atomic(self.out / 'data.json', json.dumps(bundle, ensure_ascii=False))
        with self.lock:
            self.bundle = bundle

    def watch(self):
        while True:
            try:
                self.refresh()
            except Exception as exc:
                print(f'{datetime.now(TZ).isoformat()} refresh failed: {exc}', flush=True)
            time.sleep(60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--port', default=18745, type=int)
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    dash = Dashboard(args.run.resolve())
    dash.refresh()
    if args.once:
        return

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ('/', '/index.html'):
                body = (dash.out / 'index.html').read_bytes()
                mime = 'text/html; charset=utf-8'
            elif path == '/api/data':
                with dash.lock:
                    body = json.dumps(dash.bundle, ensure_ascii=False).encode()
                mime = 'application/json; charset=utf-8'
            elif path == '/favicon.ico':
                self.send_response(204)
                self.end_headers()
                return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *values):
            if values and str(values[1] if len(values) > 1 else '') != '200':
                super().log_message(fmt, *values)

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    atomic(dash.out / 'server.pid', str(os.getpid()) + '\n')
    threading.Thread(target=dash.watch, daemon=True).start()
    print(f'Experiment dashboard: http://127.0.0.1:{args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
