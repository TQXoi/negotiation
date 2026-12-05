"""Resumable bounded research campaign, isolated from frozen wrapup jobs.

252 development episodes; top TWO BPG variants frozen before 280 confirmation
episodes; 56 Llama transfer episodes (one prespecified seed, descriptive).
4 protocol smoke episodes. Total planned 592, no unbounded parameter search.
Own services only; yield at batch boundaries to existing 30B buyer experiment.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import time
import traceback
import urllib.request
from datetime import datetime, timezone

from run_ap_adapter_followups_20261102 import records, audit
from resume_ap_multproduct_20261102 import buyer30b_has_priority

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/ap_research_20261103'
REPORT = ROOT / 'docs/shared/2026-11-03_BPG改进诊断与实验_持续更新_CN.md'
PY = '/work5/qixint/miniconda3/envs/research/bin/python'
ARMS = ['bpg', 'og', 'og_context', 'context', 'belief', 'search', 'response', 'combined', 'handshake']
VARIANTS = ARMS[3:]
BLOCKS = ['primary', 'single_buyer_multi_product']
SERVICES = []
ACTIVE = None
DEADLINE = time.monotonic() + 7 * 86400


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)); tmp.replace(path)


def job(phase, arm, seed, block, smoke=False):
    commands = json.loads((ROOT / 'configs/wrapup_focus_20261102/commands.json').read_text())
    # Frozen unseen_seller plan originally contained Direct/OS/BPG only; OG
    # was a separate add-on. Reuse its primary task list and explicitly route
    # the seller to Llama instead of expecting a nonexistent OG command.
    source_block = 'primary' if block == 'unseen_seller' and arm.startswith('og') else block
    source = next(c for c in commands if c['block'] == source_block and c['arm'] == ('og' if arm.startswith('og') else 'bpg'))
    argv, env = source['argv'].copy(), dict(source['env'])
    dest = OUT / phase / block / arm / str(seed)
    for flag, value in [('--endpoint', 'http://127.0.0.1:8007/v1/chat/completions'),
                        ('--seller-served-model', 'Meta-Llama-3.1-8B-Instruct' if block == 'unseen_seller' else 'Qwen3-14B'),
                        ('--seller-endpoint', 'http://127.0.0.1:8019/v1/chat/completions' if block == 'unseen_seller' else 'http://127.0.0.1:8007/v1/chat/completions'),
                        ('--seed', str(seed)), ('--out', str(dest))]:
        argv[argv.index(flag)+1] = value
    expected = 14
    if smoke:
        tasks = argv[argv.index('--tasks')+1].split(',')
        tasks = [s for s in tasks if Path(s).name.startswith(('Task1_', 'Task3_'))]
        argv[argv.index('--tasks')+1] = ','.join(tasks); expected = 2
    if not arm.startswith('og'):
        env['BPG_AP_DECISIONS'] = str(dest / 'decisions.jsonl')
    if arm not in ('bpg', 'og'):
        argv[1] = str(ROOT / 'tools/agenticpay_research_repro_20261103.py')
        env.update(AP_RESEARCH_VARIANT=arm, AP_RESEARCH_OPENING=str(OUT / 'opening_model'))
    return dict(phase=phase, arm=arm, seed=seed, block=block, expected=expected,
                argv=argv, env=env, out=str(dest))


def groups(jobs):
    out = {}
    for j in jobs:
        key = '/'.join([j['phase'], j['block'], j['arm']])
        g = out.setdefault(key, dict(expected=0, completed=0, invalid=0, scores=[], agreed=0, positive=0, buyer_tokens=0))
        g['expected'] += j['expected']
        for row in records(Path(j['out']) / 'tasks.jsonl'):
            s = row.get('summary') or {}
            if row.get('returncode') != 0 or s.get('error') or 'buyer_score' not in s:
                g['invalid'] += 1; continue
            g['completed'] += 1; g['scores'].append(s['buyer_score'])
            g['agreed'] += bool(s.get('success')); g['positive'] += s['buyer_score'] > 0
            g['buyer_tokens'] += row.get('inference', {}).get('buyer', {}).get('tokens', 0)
    for g in out.values():
        g['mean'] = statistics.mean(g.pop('scores')) if g['completed'] else None
    return out


def publish(stage, jobs, **kwargs):
    status = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                  groups=groups(jobs), **kwargs)
    atomic(OUT / 'status.json', status)
    if REPORT.exists():
        text = REPORT.read_text(); start, end = '<!-- RESEARCH_LIVE_START -->', '<!-- RESEARCH_LIVE_END -->'
        before, tail = text.split(start); _, after = tail.split(end)
        lines = [f"运行状态：`{stage}`；UTC 更新：{status['updated_utc']}。", '',
                 '| 阶段/环境/方法 | 完成/计划 | BuyerScore | 同意 | 正得分 | 执行失败 | 买方 tokens |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for name, g in status['groups'].items():
            mean = f"{g['mean']:.3f}" if g['mean'] is not None else '—'
            lines.append(f"| {name} | {g['completed']}/{g['expected']} | {mean} | {g['agreed']} | {g['positive']} | {g['invalid']} | {g['buyer_tokens']} |")
        REPORT.write_text(before + start + '\n' + '\n'.join(lines) + '\n' + end + after)


def idle_gpus():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    return {r[0] for l in raw.splitlines() if (r := list(map(int, l.split(',')))) and r[1] >= 40000 and r[2] < 1000 and r[3] < 5}


def cleanup():
    global SERVICES
    for proc in SERVICES:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    for proc in SERVICES:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL); proc.wait()
    SERVICES = []


def ensure_services(jobs, transfer=False):
    if buyer30b_has_priority():
        cleanup()
        while buyer30b_has_priority():
            if time.monotonic() > DEADLINE:
                raise TimeoutError('Seven-day resource queue deadline')
            publish('queued_behind_buyer30b', jobs); time.sleep(30)
    need = 2 if transfer else 1
    if len(SERVICES) == need and all(p.poll() is None for p in SERVICES):
        return
    cleanup(); previous = set()
    while time.monotonic() < DEADLINE:
        current = idle_gpus(); stable = sorted(current & previous)
        publish('waiting_for_idle_gpu', jobs, idle_gpus=sorted(current), required=need)
        if len(stable) >= need and not buyer30b_has_priority():
            break
        previous = current; time.sleep(30)
    else:
        raise TimeoutError('Seven-day resource queue deadline')
    specs = [('Qwen3-14B', 8007)] + ([('Meta-Llama-3.1-8B-Instruct', 8019)] if transfer else [])
    metadata = []
    for gpu, (model, port) in zip(stable, specs):
        with socket.socket() as check:
            check.bind(('127.0.0.1', port))
        env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1')
        argv = ['/work5/qixint/venvs/vllm-cu124/bin/python', '-m', 'vllm.entrypoints.openai.api_server',
                '--model', '/work5/qixint/models/' + model, '--served-model-name', model,
                '--host', '127.0.0.1', '--port', str(port), '--tensor-parallel-size', '1',
                '--dtype', 'bfloat16', '--max-model-len', '40960', '--gpu-memory-utilization', '.92',
                '--max-num-seqs', '4', '--enforce-eager', '--disable-log-requests']
        with (OUT / f'server_{port}.log').open('a') as log:
            proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        SERVICES.append(proc); metadata.append(dict(pid=proc.pid, gpu=gpu, model=model, port=port, argv=argv))
    atomic(OUT / 'services.json', metadata)
    for proc, meta in zip(SERVICES, metadata):
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"Owned service exited: {meta['model']}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{meta['port']}/v1/models", timeout=3) as response:
                    assert any(r['id'] == meta['model'] for r in json.load(response)['data'])
                break
            except Exception:
                publish('starting_model_services', jobs); time.sleep(5)
        else:
            raise TimeoutError('Model startup timeout')


def main():
    global ACTIVE
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'runner.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original = json.loads((ROOT / 'configs/wrapup_focus_20261102/plan.json').read_text())
    sources = dict(original['sources'])
    extra = [Path(__file__), ROOT / 'framework/ap_research_20261103.py', ROOT / 'tools/agenticpay_research_repro_20261103.py',
             ROOT / 'tools/fit_ap_opening_20261103.py', ROOT / 'tools/run_ap_adapter_followups_20261102.py',
             ROOT / 'tools/resume_ap_multproduct_20261102.py', *sorted((OUT / 'opening_model').glob('*.json'))]
    sources.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in extra})
    smoke = [job('smoke', a, 202611030, 'single_buyer_multi_product', True) for a in ['combined', 'og_context']]
    development = [job('development', a, 202611031, b) for a in ARMS for b in BLOCKS]
    manifest = dict(sources=sources, smoke=smoke, development=development,
                    selection='Top two BPG research variants by mean BuyerScore across ALL 28 development tasks; ties by declared variant order. No test selection.',
                    confirmation_seeds=[202611032, 202611033], transfer_seed=202611034,
                    caveat='Post-hoc development on previously observed tasks; fresh seeds are not unseen tasks. Llama outputs previously inspected; no Llama fitting or model selection.',
                    maximum_episodes=592)
    path = OUT / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest, 'Manifest changed; create new study'
    else:
        atomic(path, manifest)
    def check():
        for name, digest in sources.items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    jobs = smoke + development
    def run(j):
        global ACTIVE
        check()
        try:
            audit(j); return
        except (AssertionError, FileNotFoundError, KeyError):
            pass
        ensure_services(jobs, transfer=j['block'] == 'unseen_seller')
        dest = Path(j['out']); dest.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(('BPG_AP_', 'AP_RESEARCH_'))}
        env.update(j['env']); env['OPENAI_API_KEY'] = 'dummy'
        # One automatic resume for transport/process failures, with attempts retained.
        for attempt in range(2):
            with (dest / 'driver.log').open('a') as log:
                ACTIVE = subprocess.Popen(j['argv'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                while ACTIVE.poll() is None:
                    publish('running', jobs, phase=j['phase'], block=j['block'], arm=j['arm'], seed=j['seed'], attempt=attempt)
                    time.sleep(15)
                rc = ACTIVE.returncode; ACTIVE = None
            if rc == 0:
                audit(j); check(); return
            publish('retrying_failed_tasks', jobs, failed_job=j, attempt=attempt)
        raise RuntimeError('Job failed after one resume: ' + str(dest))
    try:
        for j in jobs:
            run(j)
        means = {a: statistics.mean(audit(j) for j in development if j['arm'] == a) for a in VARIANTS}
        selected = sorted(VARIANTS, key=lambda a: (-means[a], VARIANTS.index(a)))[:2]
        selection = dict(selected=selected, development_means=means, frozen_before_confirmation=True)
        p = OUT / 'selection.json'
        if p.exists():
            assert json.loads(p.read_text()) == selection
        atomic(p, selection)
        confirm = [job('confirmation', a, seed, b) for seed in [202611032, 202611033]
                   for a in ['bpg', 'og', 'og_context', *selected] for b in BLOCKS]
        # Freeze transfer choice from development as well; no confirmation winner selection.
        transfer = [job('transfer', a, 202611034, 'unseen_seller') for a in ['bpg', 'og', 'og_context', selected[0]]]
        atomic(OUT / 'confirmation_manifest.json', dict(selection=selection, confirmation=confirm, transfer=transfer))
        jobs += confirm + transfer
        for j in confirm + transfer:
            run(j)
        check(); publish('complete', jobs)
    except BaseException:
        publish('needs_attention', jobs, error=traceback.format_exc())
        raise
    finally:
        if ACTIVE is not None and ACTIVE.poll() is None:
            os.killpg(ACTIVE.pid, signal.SIGTERM)
            try:
                ACTIVE.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(ACTIVE.pid, signal.SIGKILL); ACTIVE.wait()
        cleanup()


if __name__ == '__main__':
    main()
