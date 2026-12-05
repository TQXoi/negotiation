"""Export focused current-source review volumes; no history/test/vendor expansion.

The explicit allowlist is reviewed by module responsibility. Source files are
never split/truncated or padded. Dependencies outside scope are listed, not copied.
"""
from __future__ import annotations
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'code_review_export_filtered'
CONFIG = Path(__file__).with_name('filtered_review_sources_20261204.json')
AUDIT = ROOT / 'docs/code_review_export/2026-12-04/import_audit.json'
MIN_BYTES = 307200  # also >=300 KiB; max is conservatively decimal 500 KB
MAX_BYTES = 500000
NAMES = ['01_active_simple_bpg.txt', '02_active_shared_core.txt',
         '03_active_cross_env.txt', '04_agenticpay_adapter_optional.txt',
         '05_offline_calibration_main_runs.txt']
TITLES = ['SimpleEnv：L3 / Z3 / F3 / online BPG 与薄适配器',
          '通用 belief/planner 内核与 SimpleEnv/CaSiNo 适配',
          'AP / Arena / ANL / Marketplace 的当前核心',
          'AgenticPay 大适配器（独立可选卷，当前根目录版本）',
          '离线拟合、离线检查、主实验与必要诊断入口']
DENY_PARTS = {'past_code','checkpoints','runs','active_code','tests','__pycache__','external_upstreams'}
SECRET = re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}')
SEP = '='*80


def permitted(path):
    p = Path(path)
    return (not p.is_absolute() and '..' not in p.parts and not DENY_PARTS.intersection(p.parts)
            and not path.startswith('docs/') and not p.name.startswith('test_')
            and p.suffix in ('.py','.txt') and p.parts[0] in
            {'framework','Simple_Env','AgenticPay_Env','NegotiationArena','CaSiNo_Env','ANL_Env','tools'})


def main():
    groups = json.loads(CONFIG.read_text())
    assert len(groups)==5
    all_paths = [p for group in groups for p in group]
    assert len(all_paths)==len(set(all_paths)), 'Do not duplicate files across volumes'
    assert all(permitted(p) for p in all_paths), 'Excluded category entered the allowlist'
    assert {p.as_posix() for p in (ROOT/'framework').rglob('*.py') if '__pycache__' not in p.parts} == {
        str(ROOT/p) for p in all_paths if p.startswith('framework/') and p.endswith('.py')}
    data={p:(ROOT/p).read_bytes() for p in all_paths}
    for p,raw in data.items():
        raw.decode('utf-8')
        if SECRET.search(raw):raise ValueError('Possible literal credential: '+p)
        if p.endswith('.py'):ast.parse(raw.decode('utf-8'),filename=p)
    audit=json.loads(AUDIT.read_text())
    local_edges={r['logical']:audit['graphs'][k] for k,r in audit['variants'].items() if r['path']==r['logical']}
    # A logical module with identical content may have a different import location.
    # Keep both paths in the index, but only one source body, even across volumes.
    first={};canonical={};physical_groups=[]
    volumes={p:i for i,g in enumerate(groups) for p in g}
    for g in groups:
        bodies=[]
        for p in g:
            sha=hashlib.sha256(data[p]).hexdigest()
            canonical[p]=first.setdefault(sha,p)
            if canonical[p]==p:bodies.append(p)
        physical_groups.append(bodies)
    mapping='\n'.join(f'{p} -> {NAMES[volumes[canonical[p]]]} :: FILE: {canonical[p]}' for p in sorted(all_paths))
    overview='''当前主线精简审阅包，日期 2026-12-04。
范围：仅当前根目录 framework、选定环境适配器和 tools 拟合/检查/主实验入口。
不含历史归档、冻结快照、发布镜像、测试、排版脚本、第三方源码、数据、权重或账号。
只保留每个文件的当前版本；源文件全文不截断；完全相同的内容只收录一次。
这不是整个仓库的可运行打包：基线、底层环境协议、模型客户端等范围外依赖以路径列出。
不会为了补齐兼容 import 再复制历史模块或整个第三方包；跨卷依赖按下方总索引定位。
同一文件内仍被保留的旧分支不做算法重写，尤其第 4 卷是当前 AP 文件全文，并非伪称新实现。
读取外部数据/checkpoint/prior 的路径原样保留，但其内容未导出；本次没有模型调用。
五卷建议分三次提交：01+02；03+04；05。单次至多两份 TXT。
关键区别：L3 在线更新后验而非响应模型权重；online BPG 每轮预测；Z3/F3 使用让步控制器。
旧 frozen/no_action 开关是机制消融，不等同完整移除 B/P/G；前沿小测不等同完整对局评测。
'''
    rendered=[];entries=[]
    for i,(name,group,bodies) in enumerate(zip(NAMES,groups,physical_groups)):
        intro=f'{name}\n{TITLES[i]}\n\n'+overview+'\nVOLUME CONTENTS\n'
        for p in group:
            intro += f"{p} | {len(data[p])} bytes | {len(data[p].splitlines())} lines | SHA256 {hashlib.sha256(data[p]).hexdigest()}"
            if canonical[p]!=p:intro+=f' | identical body: {canonical[p]} in {NAMES[volumes[canonical[p]]]}'
            intro+='\n'
        intro+='\nCROSS-VOLUME SOURCE MAP（短路径总索引，无历史树或快照清单）\n'+mapping+'\n'
        external=[]
        for p in group:
            for dep in local_edges.get(p,[]):
                if dep not in volumes:external.append((p,dep))
        intro+='\nLOCAL DEPENDENCIES OUTSIDE THIS REVIEW SCOPE（未声称闭包完整）\n'
        intro+='\n'.join(f'{src} -> {dep}' for src,dep in sorted(set(external)))+'\n'
        if i==3:
            p='AgenticPay_Env/buyer/universal_framework.py'
            intro+='\nAP CURRENT ADAPTER AST OUTLINE（随后为全文件）\n'
            parsed=ast.parse(data[p].decode())
            for n in sorted((n for n in ast.walk(parsed) if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))),key=lambda n:n.lineno):
                intro+=f'{type(n).__name__} {n.name}: {n.lineno}-{n.end_lineno}\n'
        payload=bytearray(intro.encode());blocks=[]
        for p in bodies:
            raw=data[p]
            payload.extend(f'\n{SEP}\nFILE: {p} (lines: {len(raw.splitlines())})\n{SEP}\n'.encode())
            offset=len(payload);payload.extend(raw)
            payload.extend(f'\nEND_FILE: {p}\n'.encode())
            blocks.append(dict(path=p,offset=offset,bytes=len(raw),lines=len(raw.splitlines()),sha256=hashlib.sha256(raw).hexdigest()))
        assert MIN_BYTES<=len(payload)<=MAX_BYTES,(name,len(payload))
        entries.append(dict(file=name,title=TITLES[i],bytes=len(payload),KB=round(len(payload)/1000,3),KiB=round(len(payload)/1024,3),
                            selected_paths=len(group),full_source_blocks=len(blocks),sha256=hashlib.sha256(payload).hexdigest(),sources=blocks,
                            outside_scope_local_dependencies=[dict(source=s,dependency=d) for s,d in sorted(set(external))]))
        rendered.append(bytes(payload))
    OUT.mkdir(exist_ok=True)
    # All volumes must fit before writing any; no padding, no source truncation.
    for e,payload in zip(entries,rendered):
        dest=OUT/e['file'];dest.write_bytes(payload);back=dest.read_bytes();back.decode('utf-8')
        assert hashlib.sha256(back).hexdigest()==e['sha256']
        for row in e['sources']:
            block=back[row['offset']:row['offset']+row['bytes']]
            assert block==data[row['path']]==(ROOT/row['path']).read_bytes()
            if row['path'].endswith('.py'):
                tree=ast.parse(block.decode())
                assert all(n.end_lineno<=row['lines'] for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)))
    assert sorted(p.name for p in OUT.glob('*.txt'))==NAMES
    original=sum(p.stat().st_size for p in (ROOT/'code_review_export').glob('*.txt'))
    total=sum(e['bytes'] for e in entries)
    manifest=dict(status='PASS',date='2026-12-04',scope='current focused source review; not a dependency-complete runtime package',
                  min_bytes=MIN_BYTES,max_bytes=MAX_BYTES,volumes=entries,selected_paths=len(all_paths),
                  aliases={p:c for p,c in canonical.items() if p!=c},excluded_directory_categories=sorted(DENY_PARTS|{'docs'}),
                  total_bytes=total,previous_export_bytes=original,reduction_percent=round(100*(1-total/original),2),
                  utf8_verified=True,source_byte_hash_line_and_ast_verified=True,no_disallowed_file_blocks=True,model_calls=0)
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    lines=['# 当前主线精简审阅包','',overview,'', '| 分批 | TXT 文件 | KB（1000 bytes） | 源文件块 |','|---|---|---:|---:|']
    for i,e in enumerate(entries):lines.append(f"| {i//2+1} | {e['file']} | {e['KB']} | {e['full_source_blocks']} |")
    lines+=['',f"总计 {total:,} 字节，比上一版减少 {manifest['reduction_percent']}%。每卷均为 300–500 KB 范围内（同时满足 300 KiB 下限），无填充与源码截断。",'',
            '验证：UTF-8、逐块字节/SHA-256/行数、完整 AST 范围、排除目录、跨卷无重复源码正文均通过。',
            '源码内容中的路径/注释可能提及 runs 或 checkpoints，这是依赖说明，并非导出了那些目录的文件。','',
            '精确源文件、偏移及范围外依赖见 manifest.json；每卷也附清单与全包跨卷索引。旧版大文件保留原目录，仅作为原始导出记录；后续审阅使用本目录。','',
            '复现脚本：tools/maintenance/export_filtered_review_20261204.py；显式清单：tools/maintenance/filtered_review_sources_20261204.json。']
    (OUT/'README_CN.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('volumes','aliases')},ensure_ascii=False,indent=2))
    for e in entries:print(e['file'],e['bytes'],e['full_source_blocks'])

if __name__=='__main__':main()
