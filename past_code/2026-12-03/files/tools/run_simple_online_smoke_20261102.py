"""Real-model development smoke, not a test-set effectiveness experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='openai@http://127.0.0.1:8006/v1:Qwen3-14B')
    p.add_argument('--num', type=int, default=2)
    p.add_argument('--out', default=str(ROOT / 'runs/simple_online_20261102/smoke14b'))
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists():
        raise RuntimeError('Existing run: choose a new output directory; never silently mix source versions')
    files = ['tools/run_simple_online_smoke_20261102.py', 'framework/bpg_online.py', 'Simple_Env/buyer/bpg_online_buyer.py',
             'Simple_Env/buyer/factory.py', 'Simple_Env/eval.py', 'framework/bpg/planner.py',
             'framework/bpg/generator.py', 'framework/bpg/dialogue.py', 'framework/bpg/seller_model.py',
             'experiments/model_clients.py', 'experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py',
             'Simple_Env/research_splits/dev64_from802.jsonl']
    hashes = {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    for f in files:
        target = out / 'snapshot' / f
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes((ROOT/f).read_bytes())
    cmd = [sys.executable, '-u', 'Simple_Env/eval.py', '--buyer-model', a.model,
           '--seller-model', a.model, '--buyer-variants', 'bpg_online_episode',
           '--scenarios-jsonl', 'Simple_Env/research_splits/dev64_from802.jsonl', '--require-scenarios-jsonl',
           '--num-test-instances', str(a.num), '--rollouts-per-instance', '1', '--max-turns', '6',
           '--buyer-temperature', '.7', '--seller-temperature', '.7', '--max-tokens', '4000',
           '--seed', '202611024', '--concurrency', '1', '--episode-retries', '0',
           '--openai-request-timeout', '180', '--redact-private-thought', '--output-dir', str(out)]
    manifest = {'purpose': 'development protocol smoke; no effectiveness claim', 'argv': cmd,
                'source_sha256': hashes, 'offline_artifacts': [], 'expected_episodes': a.num,
                'prediction_temperature': 0, 'trained_weights': False,
                'predictor': 'original pretrained LLM; current episode only',
                'fixed_design': 'GRID, probability anchors, structured schedule search; see source snapshot'}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))

    def status(stage, **kw):
        data = {'stage': stage, 'pid': os.getpid(), 'updated_utc': datetime.now(timezone.utc).isoformat(), **kw}
        temp = out/'status.tmp'; temp.write_text(json.dumps(data, indent=2)); temp.replace(out/'status.json')
        print(json.dumps(data), flush=True)

    status('running')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('NEGOTIATION_BPG_', 'BPG_'))}
    for name in ('NEGOTIATION_RESPONSE_CACHE_JSONL', 'NEGOTIATION_MAX_CONTEXT_TOKENS', 'NEGOTIATION_MAX_OUTPUT_TOKENS'):
        env.pop(name, None)
    env['OPENAI_API_KEY'] = 'dummy'
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['OMP_NUM_THREADS'] = '1'
    env['NEGOTIATION_REQUEST_SEED_BASE'] = '202611024'
    try:
        with (out/'driver.log').open('w') as log:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        changed = [f for f, h in hashes.items() if hashlib.sha256((ROOT/f).read_bytes()).hexdigest() != h]
        episode_path = out/'bpg_online_episode_episodes.jsonl'
        episodes = [json.loads(l) for l in episode_path.read_text().splitlines()] if episode_path.exists() else []
        errors = out/'failed_episodes.jsonl'
        failed = bool(errors.exists() and errors.stat().st_size)
        valid = result.returncode == 0 and not changed and not failed and len(episodes) == a.num
        status('complete' if valid else 'needs_attention', returncode=result.returncode,
               completed_episodes=len(episodes), failures_logged=failed, source_changes=changed)
    except BaseException as exc:
        status('needs_attention', error=repr(exc)); raise


if __name__ == '__main__':
    main()
