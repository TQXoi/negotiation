"""Export four unabridged UTF-8 source-review volumes. Never execute research code.

Run audit_code_review.py first. This script consumes that AST/import inventory,
expands local dependencies, copies whole source bytes, and verifies every block.
"""
from __future__ import annotations
import argparse
import ast
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / 'docs/code_review_export/2026-12-04'
OUT = ROOT / 'code_review_export'
NAMES = [
    '01_repo_map_protocol_and_z3_controller.txt',
    '02_candidate_and_seller_response_model.txt',
    '03_universal_framework_and_offline_calibration.txt',
    '04_cross_env_response_models_ap_arena_casino_agora.txt',
]
SEP = '=' * 80
SECRET = re.compile(rb'(?:-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,})')
ALLOWED_JSON = {
    'active_code/SOURCE_MANIFEST.json',
    'Simple_Env/research_splits/universal_v1/manifest.json',
    'Simple_Env/buyer/continuous_solver/identifiable/frozen_planner.json',
    'runs/agorabench_bpg_20261124/r0/manifest.json',
    'runs/frontier_smoke_20261128/preflight_manifest.json',
}
BASELINES = {'classical_baselines.py', 'opponent_simulation.py', 'prompt_method_baselines_20261126.py',
             'rlvr_paper_baseline.py', 'astra_price.py', 'scheduled_buyer.py',
             'bpg_concession_20261124.py', 'component_ablation_20261128.py'}


def family_volume(name):
    low = name.lower()
    base = Path(name).name
    if any(t in low for t in ('frontier', 'component_ablation', 'component_eval', 'component_pilot', 'replay_component')):
        return 0
    if name.startswith(('AgenticPay_Env/', 'NegotiationArena/', 'CaSiNo_Env/', 'ANL_Env/', 'supplementary/')):
        return 3
    if name.startswith(('framework/ap_', 'framework/anl_', 'framework/marketplace/')):
        return 3
    if name.startswith('framework/bpg/'):
        if base in ('dialogue.py', 'concession_controller_20261124.py', 'concession_v3_20261125.py'):
            return 0
        if base.startswith(('public_fit', 'rl_planner')):return 2
        if base.startswith('agenticpay_'):return 3
        return 1
    if name.startswith('framework/'):return 1
    if name.startswith('Simple_Env/'):
        if name == 'Simple_Env/eval.py' or name.startswith(('Simple_Env/environment/', 'Simple_Env/seller/')) or base in BASELINES:return 0
        if '/price_policy_v03/' in name or '/tools/' in name or '/scripts/' in name or '/tests/' in name or '/rl/' in name or base == 'universal_framework.py':return 2
        return 1
    if name.startswith('experiments/external_comparisons/'):
        return 0 if base == 'run_rlvr_negotiation_paper_eval.py' else 1
    if name.startswith('experiments/'):
        return 1 if base == 'model_clients.py' else 3
    if any(t in low for t in ('agora', 'merit', 'agenticpay', 'arena', 'casino', 'marketplace', 'deliberation', '/anl_', '/ap_')):
        return 3
    return 2


def read_source(path):
    p = ROOT / path
    if '.env' == p.name or p.suffix == '.jsonl' or p.suffix == '.json' and path not in ALLOWED_JSON:
        raise ValueError('Not an allowed source/config: ' + path)
    data = p.read_bytes()
    data.decode('utf-8')
    if SECRET.search(data):raise ValueError('Potential embedded credential; inspect locally: ' + path)
    return data


def block(path, data):
    lines = len(data.splitlines())
    header = f'{SEP}\nFILE: {path} (lines: {lines})\n{SEP}\n'.encode()
    # The separator newline after a non-newline-terminated file is outside its payload.
    footer = ('\nEND_FILE: ' + path + '\nSHA256: ' + hashlib.sha256(data).hexdigest() + '\n\n').encode()
    return header, data, footer


def tree(paths):
    root = {}
    for path in sorted(set(paths)):
        node = root
        for part in Path(path).parts:node = node.setdefault(part, {})
    result = ['.']
    def walk(node, prefix=''):
        items = sorted(node.items())
        for i,(name, children) in enumerate(items):
            last = i == len(items)-1
            result.append(prefix + ('└── ' if last else '├── ') + name + ('/' if children else ''))
            if children:walk(children, prefix + ('    ' if last else '│   '))
    walk(root)
    return '\n'.join(result) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, default=DOC/'import_audit.json')
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    if audit['parse_errors']:raise ValueError('AST audit contains parse errors; resolve before export')
    variants = audit['variants']
    by_name = defaultdict(list)
    for key,row in variants.items():by_name[row['logical']].append(key)
    sets = [set() for _ in NAMES]
    for key,row in variants.items():sets[family_volume(row['logical'])].add(key)
    # The second volume is intentionally self-contained for the complete Simple buyer graph.
    for key,row in variants.items():
        name = row['logical']
        if name.startswith('Simple_Env/buyer/') or name.startswith('framework/') and not name.startswith(('framework/ap_', 'framework/anl_', 'framework/marketplace/')):
            sets[1].add(key)
    # Always follow ALL distinct historical revisions, not only the current selected version.
    for chosen in sets:
        pending = list(chosen)
        while pending:
            key = pending.pop()
            for dep in audit['graphs'].get(key, []):
                for depkey in by_name.get(dep, []):
                    if depkey not in chosen:chosen.add(depkey);pending.append(depkey)
    paths = [{variants[k]['path'] for k in chosen} for chosen in sets]
    # Include all inventoried own shell/TOML entrypoints too (subprocess dispatch is not an import).
    for row in audit['files']:
        if not row['logical'].startswith('@external/') and not row['path'].endswith('.py'):
            paths[family_volume(row['logical'])].add(row['path'])
        # Bundled dependencies: actual AP environment/metrics and Marketplace implementation,
        # including import-time registrations; archived upstream copies remain tree-only.
        if row['logical'].startswith('@external/external_upstreams/'):
            paths[3].add(row['path'])
    nav = ['AGENT_README_CN.md','CODE_MAP_CN.md','README.md','active_code/README.md',
           'active_code/SOURCE_MANIFEST.json','Simple_Env/research_splits/universal_v1/manifest.json']
    paths[0].update(nav)
    paths[0].update(str(p.relative_to(ROOT)) for p in (ROOT/'docs/code_guide').glob('*.md'))
    for folder in ('docs/reviews/2026-11-28_bpg_ablation_frontier','docs/reviews/2026-11-29_bpg_module_ablation'):
        paths[0].update(str(p.relative_to(ROOT)) for p in (ROOT/folder).glob('*.md'))
    # Identify other relevant design/navigation documents by content, without reading any logs.
    for base in ('docs','past_code/2026-12-03/files/docs','active_code/docs'):
        for p in (ROOT/base).rglob('*.md'):
            if 'code_review_export' in p.parts:continue
            txt = p.read_text(encoding='utf-8')
            if any(term in txt for term in ('frontier_smoke_20261128','2026-11-29_bpg_module_ablation','11月29日模块消融')):
                paths[0].add(str(p.relative_to(ROOT)))
    published = Path('/tmp/bpg_publish_20261203/ACTIVE_CODE_CN.md')
    archived_nav = DOC/'published_ACTIVE_CODE_CN.md'
    if published.exists():archived_nav.write_bytes(published.read_bytes())
    if not archived_nav.exists():raise FileNotFoundError('Published ACTIVE_CODE_CN.md is required')
    paths[0].add(str(archived_nav.relative_to(ROOT)))
    paths[0].update({'tools/maintenance/audit_code_review.py',str(Path(__file__).relative_to(ROOT))})
    paths[1].add('active_code/Simple_Env/buyer/factory.py')
    paths[1].add('Simple_Env/buyer/factory.py')
    paths[1].add('Simple_Env/buyer/continuous_solver/identifiable/frozen_planner.json')
    for base in ('framework/bpg/generator_prompts','active_code/framework/bpg/generator_prompts'):
        paths[1].update(str(p.relative_to(ROOT)) for p in (ROOT/base).glob('*.txt'))
    paths[3].add('docs/shared/2026-11-24_AgoraBench接入方案_CN.md')
    paths[3].add('runs/agorabench_bpg_20261124/r0/manifest.json')
    if (ROOT/'runs/frontier_smoke_20261128/preflight_manifest.json').exists():
        paths[0].add('runs/frontier_smoke_20261128/preflight_manifest.json')
    for base in (ROOT/'active_code/external_upstreams').iterdir():
        if not base.is_dir():continue
        for pattern in ('LICENSE*','NOTICE*','requirements*.txt'):
            paths[3].update(str(p.relative_to(ROOT)) for p in base.glob(pattern) if p.is_file())
    # Resource dependencies can be reached from every volume; carry prompts alongside their loader.
    prompt_paths = {str(p.relative_to(ROOT)) for p in (ROOT/'framework/bpg/generator_prompts').glob('*.txt')}
    for group in paths:
        if 'framework/bpg/generator.py' in group:group.update(prompt_paths)
    cache = {path:read_source(path) for path in sorted(set.union(*paths))}
    # Any changed file makes the pre-export AST audit stale. Fail, do not silently mix revisions.
    for row in variants.values():
        if row['path'] in cache and hashlib.sha256(cache[row['path']]).hexdigest() != row['sha256']:
            raise ValueError('Source changed after audit: '+row['path'])
    report = (DOC/'STATIC_REVIEW_CN.md').read_text()
    assert 150 <= len(report.splitlines()) <= 200
    all_tree_paths = [r['path'] for r in audit['files']] + list(cache)
    full_tree = tree(all_tree_paths)
    (DOC/'SOURCE_TREE.md').write_text('```text\n'+full_tree+'```\n')
    alias_lines = []
    representatives = {(r['logical'],r['sha256']):r['path'] for r in variants.values()}
    for row in audit['files']:
        target = representatives.get((row['logical'],row['sha256']))
        if target and row['path'] != target:
            alias_lines.append(f"{row['path']} -> {target} | SHA256={row['sha256']}")
    aliases = '\n'.join(alias_lines)+'\n'
    registry = '\n'.join(f"{r['path']}:{e['line']} | {e['target']} = {e['expression']}" for r in audit['registry'] for e in r['entries'])+'\n'
    # Coverage of the published source manifest, including same-hash aliases.
    manifest_source = json.loads((ROOT/'active_code/SOURCE_MANIFEST.json').read_text())
    exported_hashes = {hashlib.sha256(data).hexdigest() for data in cache.values()}
    source_manifest_coverage = []
    for row in manifest_source['files']:
        if Path(row['path']).suffix not in ('.py','.sh','.toml'):continue
        physical = 'active_code/'+row['path']
        present = (ROOT/physical).is_file()
        sha = hashlib.sha256((ROOT/physical).read_bytes()).hexdigest() if present else None
        source_manifest_coverage.append(dict(path=physical,exported=sha in exported_hashes,manifest_hash_matches=sha==row['sha256']))
    own_coverage = [r for r in audit['files'] if r['path'].endswith('.py') and not r['logical'].startswith('@external/') and r['sha256'] not in exported_hashes]
    assert not own_coverage, 'Unexported own Python source revisions'
    assert all(r['exported'] for r in source_manifest_coverage), 'Published source coverage incomplete'
    OUT.mkdir(exist_ok=True)
    unexpected = [p.name for p in OUT.iterdir() if p.name not in NAMES]
    if unexpected:raise ValueError('Unexpected output directory content: '+str(unexpected))
    summary = []
    all_blocks = []
    inventory = ['# 四卷源码索引与完整性校验','',
        '完整源码，无模型调用。单位 KB=1000 字节；KiB=1024 字节。允许单卷超过 400 KB。',
        '源码块可按 `FILE: 相对路径` 搜索；不同修订版各自保留；跨卷依赖会重复。','']
    for number,(filename,group,chosen) in enumerate(zip(NAMES,paths,sets),1):
        intro = report+'\n' if number==1 else f'第 {number} 卷：{filename}\n完整源码导出；动态状态更新与模型训练请结合第 1 卷静态核查报告区分。\n\n'
        intro += '来源与边界：root 为当前实现；active_code 为发布镜像；past_code/runs/checkpoints 为历史或冻结来源。\n'
        intro += '所有文件均全文收录，不因大小删减；跨卷重复是为了保留可读依赖链。\n'
        intro += 'ACTIVE_CODE_CN.md 的发布副本存为 docs/code_review_export/2026-12-04/published_ACTIVE_CODE_CN.md。\n'
        intro += '它原来自 /tmp/bpg_publish_20261203/ACTIVE_CODE_CN.md，不声称本地根目录存在同名文件。\n\n'
        intro += 'SOURCE INVENTORY（正文前文件清单）\n'
        for path in sorted(group):
            data=cache[path]
            intro+=f'{path} | bytes={len(data)} | lines={len(data.splitlines())} | sha256={hashlib.sha256(data).hexdigest()}\n'
        if number==1:
            intro += '\nCOMPLETE SOURCE TREE（含冻结源码路径；不含数据/权重/静态资源）\n'+full_tree
            intro += '\nSYMLINK BOUNDARIES（不递归读取仓库外路径）\n'
            intro += '\n'.join(f"{r['path']} -> {r['target']}" for r in audit['symlinks'])+'\n'
            intro += '\nIDENTICAL SOURCE ALIASES（相同字节副本，无实现省略）\n'+aliases
            intro += '\nREGISTRY AND CLI EXPRESSIONS（AST 静态表达式，未执行动态注册）\n'+registry
            intro += '\nARCHIVED EXTERNAL SNAPSHOTS\n树中 @external 分类的历史上游仅列目录；当前 bundled AP/Marketplace 上游全文在第 4 卷。\n'
            intro += '外部 Agora/ANL/NegMAS 等由原路径/固定提交/依赖安装提供；不在本仓的代码不冒充已导出。\n'
        intro += '\nLOCAL IMPORT EDGES（所有目标均有全文；版本间不是自动可运行的统一 checkout）\n'
        for key in sorted(chosen):
            row=variants[key]
            for dep in audit['graphs'].get(key,[]):
                for depkey in by_name.get(dep,[]):
                    assert depkey in chosen
                    intro+=f"{row['path']} -> {variants[depkey]['path']}\n"
        intro += '\nUNRESOLVED/EXTERNAL IMPORT ROOTS（候选，不等同缺失核心源码）\n'
        outside = sorted({name for key in chosen for name in audit['external_import_candidates'].get(key,[])})
        intro += '\n'.join(outside)+'\n'
        if number==4:
            intro += '\nCOMPLETE AST OUTLINES（所有定义含装饰器起始与结束行；下方仍收录全文件）\n'
            for key in sorted(chosen):
                row = variants[key]
                if row['logical'] not in ('AgenticPay_Env/buyer/universal_framework.py','NegotiationArena/arena_integration/decision_calibrated_agent.py'):continue
                intro += f"AST: {row['path']} SHA256={row['sha256']}\n"
                intro += '\n'.join(f"{x['kind']} {x['name']} lines {x['start']}-{x['end']}" for x in audit['outlines'][row['sha256']])+'\n'
        intro += '\nSOURCE FILES（全文原始字节）\n\n'
        destination = OUT/filename
        rows=[]
        with destination.open('wb') as handle:
            handle.write(intro.encode())
            for path in sorted(group):
                data=cache[path]
                header,payload,footer=block(path,data)
                handle.write(header)
                start=handle.tell();handle.write(payload);handle.write(footer)
                row=dict(path=path,offset=start,bytes=len(data),lines=len(data.splitlines()),sha256=hashlib.sha256(data).hexdigest())
                rows.append(row)
        output=destination.read_bytes();output.decode('utf-8')
        definitions=0
        for row in rows:
            payload=output[row['offset']:row['offset']+row['bytes']]
            assert payload == (ROOT/row['path']).read_bytes(), row['path']
            assert hashlib.sha256(payload).hexdigest()==row['sha256']
            assert len(payload.splitlines())==row['lines']
            if row['path'].endswith('.py'):
                parsed=ast.parse(payload.decode('utf-8'),filename=row['path'])
                for node in ast.walk(parsed):
                    if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                        assert 1<=node.lineno<=node.end_lineno<=row['lines']
                        definitions+=1
        entry=dict(file=str(destination),bytes=len(output),KB=round(len(output)/1000,3),KiB=round(len(output)/1024,3),source_blocks=len(rows),ast_definitions=definitions,sha256=hashlib.sha256(output).hexdigest())
        summary.append(entry);all_blocks.append(dict(**entry,sources=rows))
        inventory += [f'## {filename}', '',f"{entry['bytes']:,} 字节 / {entry['KB']:,.3f} KB；{len(rows)} 个完整源文件块；{definitions} 个 AST 定义。",'', '| 源文件相对路径 | 字节 | 行数 | SHA-256 |','|---|---:|---:|---|']
        inventory += [f"| {r['path']} | {r['bytes']} | {r['lines']} | {r['sha256']} |" for r in rows]
        inventory.append('')
    verification=dict(status='PASS',volumes=summary,static_report_lines=len(report.splitlines()),
                      physical_python_files_audited=audit['physical_python_files'],distinct_own_python_revisions=len(variants),
                      distinct_exported_paths=len(cache),source_bytes_verified=True,utf8_verified=True,
                      all_ast_definitions_untruncated=True,all_local_graph_edges_in_volume=True,
                      missing_own_python_revisions=own_coverage,source_manifest_coverage=source_manifest_coverage,
                      allowed_json=sorted(ALLOWED_JSON),model_calls=0,
                      limitations=['Static imports do not prove runtime dispatch or installed dependency compatibility.',
                                   'External historical benchmark snapshots are inventoried, not exported wholesale.',
                                   'No datasets or learned model artifacts included; not a runnable release.'])
    (DOC/'source_manifest.json').write_text(json.dumps(all_blocks,ensure_ascii=False,indent=2)+'\n')
    (DOC/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    (DOC/'SOURCE_INVENTORY_CN.md').write_text('\n'.join(inventory)+'\n')
    print(json.dumps(dict(status='PASS',volumes=summary,unique_exported_paths=len(cache),own_revisions=len(variants),manifest_sources=len(source_manifest_coverage)),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
