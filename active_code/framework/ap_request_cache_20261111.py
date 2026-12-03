"""Campaign-local common responses for byte-identical seeded HTTP requests.

This sits below the usage auditor. It never exposes seller prompts or hidden
state to a buyer. Keys include the full request (including model and seed).
Logical usage and actual cache hits must be reported separately.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path


def install(directory):
    import requests
    root = Path(directory); root.mkdir(parents=True, exist_ok=True)
    original = requests.Session.post
    def post(session, url, *args, **kwargs):
        payload = kwargs.get('json')
        if not isinstance(payload, dict) or not str(url).endswith('/chat/completions'):
            return original(session, url, *args, **kwargs)
        key = hashlib.sha256(json.dumps(dict(url=url, payload=payload), sort_keys=True,
                                      ensure_ascii=False).encode()).hexdigest()
        path = root/(key+'.json')
        with (root/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            hit = path.exists()
            if hit:
                body = path.read_bytes()
                response = requests.Response(); response.status_code = 200
                response._content = body; response.headers['Content-Type'] = 'application/json'
                response.url = str(url)
            else:
                response = original(session, url, *args, **kwargs)
                response.raise_for_status()
                obj = response.json()
                if not obj.get('choices'):
                    raise RuntimeError('No choices in model response')
                temp = path.with_suffix('.tmp'); temp.write_bytes(response.content); temp.replace(path)
        audit = os.environ.get('AP_CACHE_AUDIT')
        if audit:
            with open(audit, 'a') as f:
                f.write(json.dumps(dict(key=key, hit=hit, model=payload.get('model'),
                                        seed=payload.get('seed')))+'\n')
        return response
    requests.Session.post = post
