"""Plan/review/apply a reversible code archive; never delete research data.

Run from any directory. The dependency graph includes Python imports, package
initializers, embedded CHILD Python, and literal script filename references.
This is a conservative static graph, not a claim about runtime coverage.
"""
from __future__ import annotations
import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'past_code/2026-12-03'
MANAGED = ('ANL_Env', 'Simple_Env', 'AgenticPay_Env', 'CaSiNo_Env', 'NegotiationArena',
           'framework', 'experiments', 'tools', 'scripts', 'tests', 'supplementary',
           'bpg_latest_clean')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan():
    files = {p.relative_to(ROOT).as_posix(): p for d in MANAGED
             for p in (ROOT / d).rglob('*') if p.is_file()
             and (p.suffix in ('.py', '.sh') or d in ('bpg_latest_clean', 'supplementary'))
             and '__pycache__' not in p.parts}
    modules = {}
    names = defaultdict(set)
    for rel in files:
        names[Path(rel).name].add(rel)
        if rel.endswith('.py'):
            m = rel[:-3].replace('/', '.')
            if m.endswith('.__init__'):
                m = m[:-9]
            modules[m] = rel
            if m.startswith('NegotiationArena.'):
                modules[m[len('NegotiationArena.'):]] = rel
            if m.startswith('tools.'):
                modules.setdefault(m[len('tools.'):], rel)
    seeds = json.loads((ROOT/'tools/maintenance/active_seeds.json').read_text())['seeds']
    seeds += [r for r in files if r.startswith('tools/maintenance/')]
    reasons = {s: ['explicit entrypoint/package/test'] for s in seeds}
    todo = list(seeds)
    seen = set()

    def retain(rel, reason):
        if rel not in files:
            return
        if rel not in reasons:
            reasons[rel] = []
            todo.append(rel)
        if reason not in reasons[rel]:
            reasons[rel].append(reason)

    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        text = files[rel].read_text()
        for parent in Path(rel).parents:
            retain((parent/'__init__.py').as_posix(), rel)
        trees = []
        if rel.endswith('.py'):
            trees.append(ast.parse(text, filename=rel))
            for node in ast.walk(trees[0]):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and '\n' in node.value:
                    if 'import ' in node.value:
                        try:
                            trees.append(ast.parse(node.value))
                        except SyntaxError:
                            pass
        for tree in trees:
            for node in ast.walk(tree):
                targets = []
                if isinstance(node, ast.Import):
                    targets = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = node.module or ''
                    if node.level:
                        pkg = Path(rel).parent.parts
                        base = '.'.join((*pkg[:len(pkg)-node.level+1], base)).rstrip('.')
                    targets = [base] + [base+'.'+a.name for a in node.names]
                for target in targets:
                    if target in modules:
                        retain(modules[target], rel)
                    # sibling scripts can be imported after a local sys.path insert
                    sibling = (Path(rel).parent/(target.replace('.', '/')+'.py')).as_posix()
                    retain(sibling, rel)
        for basename in set(re.findall(r'[A-Za-z_][A-Za-z_0-9]*\.(?:py|sh)\b', text)):
            for target in names.get(basename, ()):
                # Do not resurrect duplicated reading copies of active code.
                if not target.startswith(('bpg_latest_clean/', 'supplementary/')):
                    retain(target, rel+' (literal filename)')
    archived = sorted(set(files)-set(reasons))
    return dict(schema=1, date='2026-12-03', active=[dict(path=r, sha256=digest(files[r]),
               retained_by=sorted(reasons[r])) for r in sorted(reasons)],
               archive=[dict(path=r, sha256=digest(files[r]),
               reason='outside explicitly retained entrypoints and conservative static dependency closure')
               for r in archived])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--restore', action='store_true')
    args = ap.parse_args()
    manifest = ARCHIVE/'manifest.json'
    if args.restore:
        data = json.loads(manifest.read_text())
        for row in data['archive']:
            src, dst = ARCHIVE/'files'/row['path'], ROOT/row['path']
            if not src.exists():
                continue
            if dst.exists() or digest(src) != row['sha256']:
                raise RuntimeError(f'Refusing overwrite or changed archive: {row["path"]}')
        for row in data['archive']:
            src, dst = ARCHIVE/'files'/row['path'], ROOT/row['path']
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), dst)
        print('Archived files restored. Registry/document snapshots require manual comparison; no current edits overwritten.')
        return
    data = plan()
    out = ROOT/'docs/code_guide/curation_plan.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    print(f'Active code: {len(data["active"])}; archive candidates: {len(data["archive"])}. Plan: {out}')
    if args.apply:
        if manifest.exists():
            raise RuntimeError('Archive already applied; refusing to overwrite manifest')
        # Validate the whole move set before making any move.
        for row in data['archive']:
            if (ARCHIVE/'files'/row['path']).exists():
                raise RuntimeError('Archive destination already exists: '+row['path'])
        for row in data['archive']:
            src, dst = ROOT/row['path'], ARCHIVE/'files'/row['path']
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), dst)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
        print('Applied reversible archive; all data, checkpoints, and run outputs left in place.')


if __name__ == '__main__':
    main()
