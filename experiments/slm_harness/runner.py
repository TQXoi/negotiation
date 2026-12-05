"""Shared process lock and owned-service verification for the staged campaign."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import urllib.request
from .transport import validate_owned_endpoint


@contextmanager
def run_lock(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with (out/'.arena.lock').open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another arena owns this output directory')
        yield


def verify_servers(config,ownership):
    for profile in config['models'].values():
        entry=validate_owned_endpoint(profile,ownership)
        os.kill(int(entry['pid']),0)
        # Check process identity to avoid accepting a stale manifest after PID reuse.
        proc=Path('/proc')/str(entry['pid'])
        if proc.stat().st_uid!=os.getuid():raise ValueError('Service process is not owned by this user')
        if (proc/'stat').read_text().split()[21]!=str(entry['start_ticks']):raise ValueError('Stale server process identity')
        req=urllib.request.Request(profile['endpoint'].rstrip('/')+'/models')
        with urllib.request.urlopen(req,timeout=10) as response:data=json.load(response)
        if profile['model'] not in {x['id'] for x in data['data']}:raise ValueError('Served model mismatch')
        if str(Path(profile['path']).resolve())!=entry['model_path']:raise ValueError('Weight path mismatch')
