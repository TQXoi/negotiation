"""Export selected code and reviewed small artifacts into a new standalone directory.

Run in the development checkout. No model calls, git writes, or network requests.
Upstream source is copied from local clean fixed-commit checkouts only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from curate_code import plan

CHECKPOINTS = [
    'bpg/simple_random128', 'bpg/simple_first128_v2b', 'bpg/simple_first128_v2b_rc',
    'bpg/concession_F_20261124', 'bpg/concession_F2_20261125',
    'bpg/concession_F3_20261125', 'bpg/walk_v3_20261125', 'bpg/arena_refit_v1',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='active_code')
    parser.add_argument('--agenticpay-source', default='/work5/qixint/benchmarks/AgenticPay_paper_1a347cf')
    parser.add_argument('--marketplace-source', default='/work5/qixint/benchmarks/magentic-marketplace')
    args = parser.parse_args()
    dest = Path(args.output).resolve()
    if dest.exists():
        parser.error(f'Output exists: {dest}. Use a new empty destination.')
    data = plan()
    selected = {}

    def add(p, rel=None, origin='project'):
        if p.is_file() and '__pycache__' not in p.parts:
            selected[rel or p.relative_to(ROOT).as_posix()] = (p, origin)

    for row in data['active']:
        add(ROOT/row['path'])
    for rel in ['pyproject.toml', 'LICENSE', 'THIRD_PARTY.md', 'SECURITY.md',
                'README.md', 'CODE_MAP_CN.md', 'AGENT_README_CN.md',
                'tools/maintenance/active_seeds.json']:
        add(ROOT/rel)
    for folder in ['docs/code_guide', 'assets/priors', 'framework/bpg/generator_prompts',
                   'CaSiNo_Env/data/casino']:
        for p in (ROOT/folder).rglob('*'):
            if p.suffix in ('.json', '.jsonl', '.md', '.txt', '.svg'):
                add(p)
    for folder in ['Simple_Env', 'AgenticPay_Env', 'CaSiNo_Env', 'NegotiationArena', 'ANL_Env']:
        for p in (ROOT/folder).glob('*'):
            if p.suffix == '.md' or 'LICENSE' in p.name:
                add(p)
    report = ROOT/'docs/reports/2026-11-30_bpg_complete_report'
    for p in report.glob('*'):
        if p.suffix in ('.md', '.pdf'):
            add(p)
    for p in (report/'assets').glob('*'):
        if p.suffix in ('.png', '.svg'):
            add(p)
    for rel in CHECKPOINTS:
        for p in (ROOT/'checkpoints'/rel).rglob('*'):
            if p.suffix in ('.json', '.npy', '.pkl'):
                add(p, origin='small fitted artifact; not an LLM weight')
    add(ROOT/'checkpoints/simple_random128/scenario_cost_prior_v2_price_only.json',
        origin='default fitted cost prior')
    upstreams = json.loads((ROOT/'docs/code_guide/upstreams.json').read_text())
    for name, source in [('agenticpay', args.agenticpay_source), ('marketplace', args.marketplace_source)]:
        src = Path(source)
        info = next(r for r in upstreams if r['name'] == name)
        commit = subprocess.check_output(['git', '-C', str(src), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != info['commit']:
            raise RuntimeError(f'{name}: expected {info["commit"]}, got {commit}')
        if subprocess.check_output(['git', '-C', str(src), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
            raise RuntimeError(f'{name}: tracked upstream source is modified')
        tracked = subprocess.check_output(['git', '-C', str(src), 'ls-files'], text=True).splitlines()
        for rel in tracked:
            p = src/rel
            keep = rel == 'LICENSE'
            if name == 'agenticpay':
                keep |= rel in ('setup.py', 'requirements.txt', 'README.md')
                keep |= rel.startswith('agenticpay/') and p.suffix == '.py' and '.ipynb_checkpoints' not in p.parts
            else:
                package = 'packages/magentic-marketplace/'
                keep |= rel in (package+'pyproject.toml', package+'README.md', 'README.md')
                keep |= rel.startswith(package+'src/') and p.suffix in ('.py', '.yaml', '.json', '.txt', '.md')
            if keep:
                add(p, info['destination']+'/'+rel, f'{info["url"]}@{commit}')
    dest.mkdir(parents=True)
    records = []
    for rel, (src, origin) in sorted(selected.items()):
        target = dest/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        records.append(dict(path=rel, source=origin, source_path=str(src),
                            size=target.stat().st_size,
                            sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    # Archive plans contain local removed paths for provenance only; the archive
    # itself and all private traces remain outside the published source package.
    (dest/'.gitignore').write_text('__pycache__/\n*.py[cod]\n.pytest_cache/\n.venv/\n.env\nruns/\n*.log\n')
    (dest/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(date='2026-12-03', files=records,
        generated_files=['.gitignore', 'SOURCE_MANIFEST.json'],
        excluded=['model weights', 'raw runs/traces', 'account credentials', 'Claude conversations',
                  'full SimpleEnv training/scenario data', 'unlicensed Agora source', 'past_code']),
        ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(output=str(dest), files=len(records), bytes=sum(r['size'] for r in records))))


if __name__ == '__main__':
    main()
