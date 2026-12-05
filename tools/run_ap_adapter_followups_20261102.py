"""Independent, prespecified adapter diagnosis and original-policy task expansion.

Owns a single idle Qwen14 service. Never changes the main unseen-seller experiment.
Development: 4 basic tasks x (full, probe1, probe2, OG), seed 202611024.
Replication: all 14 tasks x (full, selected probe, OG), seed 202611025.
Then original frozen Direct/OS/OG/full on the existing multi-product plan (168).
This is post-hoc development, not a fresh blind benchmark.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import traceback
import urllib.request
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/ap_adapter_diagnosis_20261102'
CFG = ROOT / 'configs/wrapup_focus_20261102'
PY = '/work5/qixint/miniconda3/envs/research/bin/python'
REPORT = ROOT / 'docs/shared/2026-11-02_AgenticPay_Task1-4诊断与adapter验证_CN.md'
START, END = '<!-- ADAPTER_LIVE_START -->', '<!-- ADAPTER_LIVE_END -->'


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def records(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    result = {}
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
        result[(row['family'], row['task'])] = row
    return list(result.values())


def publish(stage, jobs, **kwargs):
    groups = {}
    for job in jobs:
        key = job['phase'] + '/' + job['arm']
        g = groups.setdefault(key, {'expected': 0, 'completed': 0, 'invalid': 0,
                                   'scores': [], 'success': 0, 'buyer_tokens': 0})
        g['expected'] += job['expected']
        for row in records(Path(job['out']) / 'tasks.jsonl'):
            s = row.get('summary') or {}
            valid = row.get('returncode') == 0 and not s.get('error') and 'buyer_score' in s
            if not valid:
                g['invalid'] += 1
                continue
            g['completed'] += 1; g['scores'].append(s['buyer_score'])
            g['success'] += bool(s.get('success'))
            g['buyer_tokens'] += row.get('inference', {}).get('buyer', {}).get('tokens', 0)
    status = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(),
                  pid=os.getpid(), groups=groups, **kwargs)
    atomic(OUT / 'status.json', status)
    if REPORT.exists():
        text = REPORT.read_text()
        if START in text and END in text:
            before, tail = text.split(START); _, after = tail.split(END)
            lines = [f"状态：`{stage}`；UTC 更新时间：{status['updated_utc']}。",
                     '', '| 阶段/方法 | 完成/计划 | BuyerScore | 成功 | 无效任务 | 买方 tokens |',
                     '|---|---:|---:|---:|---:|---:|']
            for key, g in groups.items():
                mean = f"{statistics.mean(g['scores']):.3f}" if g['scores'] else '—'
                lines.append(f"| {key} | {g['completed']}/{g['expected']} | {mean} | {g['success']} | {g['invalid']} | {g['buyer_tokens']} |")
            lines.append('\n未完成组不可排名。开发筛选与重跑不等于新的未见任务确认。')
            REPORT.write_text(before + START + '\n' + '\n'.join(lines) + '\n' + END + after)
    return status


def audit(job):
    rows = records(Path(job['out']) / 'tasks.jsonl')
    assert len(rows) == job['expected'], 'Missing tasks'
    for row in rows:
        assert row['returncode'] == 0 and 'buyer_score' in row['summary'] and not row['summary'].get('error'), row['task']
        for role in ['buyer', 'seller']:
            assert not row['inference'][role]['errors'] and row['inference'][role]['tokens'] > 0, row['task']
    return statistics.mean(r['summary']['buyer_score'] for r in rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'runner.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((CFG / 'plan.json').read_text())
    commands = json.loads((CFG / 'commands.json').read_text())
    sources = dict(plan['sources'])
    for f in [Path(__file__), ROOT / 'framework/ap_probe_adapter.py', ROOT / 'tools/agenticpay_probe_repro.py']:
        sources[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    def check():
        for path, digest in sources.items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, 'Frozen source changed: ' + path
    def job(phase, arm, seed, tasks=None, source_block='primary'):
        source_arm = 'bpg' if arm.startswith('probe') else arm
        c = next(c for c in commands if c['block'] == source_block and c['arm'] == source_arm)
        argv = c['argv'].copy(); env = dict(c['env'])
        dest = OUT / phase / arm / str(seed)
        for flag, val in [('--endpoint', 'http://127.0.0.1:8007/v1/chat/completions'),
                          ('--seller-endpoint', 'http://127.0.0.1:8007/v1/chat/completions'),
                          ('--out', str(dest)), ('--seed', str(seed))]:
            argv[argv.index(flag) + 1] = val
        if tasks is not None:
            argv[argv.index('--tasks') + 1] = ','.join(tasks)
        if arm.startswith('probe'):
            argv[1] = str(ROOT / 'tools/agenticpay_probe_repro.py')
            env['AP_PROBE_ROUNDS'] = arm[-1]
        return dict(phase=phase, arm=arm, seed=seed, argv=argv, env=env,
                    out=str(dest), expected=len(tasks) if tasks is not None else c['expected'])
    primary = next(b for b in plan['blocks'] if b['id'] == 'primary')
    basic = [t for t in primary['tasks'] if int(Path(t).name.split('_')[0][4:]) <= 4]
    dev = [job('development', a, 202611024, basic) for a in ['bpg', 'probe1', 'probe2', 'og']]
    # Freeze both potential replication branches before observing development results.
    replication_options = {a: [job('replication', x, 202611025) for x in ['bpg', a, 'og']] for a in ['probe1', 'probe2']}
    expansion = [job('multi_product_original', c['arm'], c['seed'], source_block='single_buyer_multi_product')
                 for c in commands if c['block'] == 'single_buyer_multi_product']
    manifest = dict(source_sha256=sources, development=dev, replication_options=replication_options,
                    expansion=expansion, selection_rule='Higher development mean of probe1/probe2; tie probe1; no tuning.',
                    caveat='Post-hoc task development; replication uses new seed on previously used tasks. No Llama data used.')
    mp = OUT / 'manifest.json'
    if mp.exists():
        assert json.loads(mp.read_text()) == manifest, 'Run manifest changed'
    atomic(mp, manifest)
    jobs = dev + expansion
    server = None
    try:
        check()
        import socket
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 8007))
        publish('waiting_for_idle_gpu', jobs)
        prev = set(); deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
            current = {r[0] for line in raw.splitlines() if (r := list(map(int, line.split(',')))) and r[1] >= 40000 and r[2] < 1000 and r[3] < 5}
            stable = sorted(current & prev)
            if stable:
                break
            prev = current; time.sleep(30)
        else:
            raise RuntimeError('No idle GPU within one hour')
        env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=str(stable[0]), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1')
        argv = ['/work5/qixint/venvs/vllm-cu124/bin/python', '-m', 'vllm.entrypoints.openai.api_server',
                '--model', '/work5/qixint/models/Qwen3-14B', '--served-model-name', 'Qwen3-14B',
                '--host', '127.0.0.1', '--port', '8007', '--tensor-parallel-size', '1', '--dtype', 'bfloat16',
                '--max-model-len', '40960', '--gpu-memory-utilization', '0.92', '--max-num-seqs', '4', '--enforce-eager', '--disable-log-requests']
        with (OUT / 'server.log').open('a') as log:
            server = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic(OUT / 'server.json', dict(pid=server.pid, gpu=stable[0], argv=argv))
        publish('starting_model_service', jobs)
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError('Model process exited')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8007/v1/models', timeout=3) as r:
                    assert any(x['id'] == 'Qwen3-14B' for x in json.load(r)['data'])
                break
            except Exception:
                time.sleep(5)
        else:
            raise RuntimeError('Model startup timeout')
        def run(j):
            check(); dest = Path(j['out']); dest.mkdir(parents=True, exist_ok=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith('BPG_AP_')}
            env.update(j['env']); env['OPENAI_API_KEY'] = 'dummy'
            with (dest / 'driver.log').open('a') as log:
                proc = subprocess.Popen(j['argv'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    publish('running', jobs, phase=j['phase'], arm=j['arm'], seed=j['seed'])
                    time.sleep(30)
                if proc.returncode:
                    raise RuntimeError('Failed job: ' + str(dest))
            return audit(j)
        scores = {j['arm']: run(j) for j in dev}
        selected = max(['probe1', 'probe2'], key=lambda a: scores[a])
        atomic(OUT / 'selection.json', dict(selected=selected, development_scores=scores,
                                           frozen_before_replication=True))
        replication = replication_options[selected]
        jobs = dev + replication + expansion
        for j in replication + expansion:
            run(j)
        check(); publish('complete', jobs)
    except BaseException:
        publish('needs_attention', jobs, error=traceback.format_exc())
        raise
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == '__main__':
    main()
