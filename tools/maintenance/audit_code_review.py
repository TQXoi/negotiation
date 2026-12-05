"""Read-only AST/import inventory, including archived and frozen project sources.

No modules are imported/executed. No datasets, credentials or model weights read.
"""
from __future__ import annotations
import argparse, ast, hashlib, json, os, re
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PRUNE={'.git','__pycache__','node_modules','webapp','.venv','venv','.pytest_cache','code_review_export'}
OWN=('Simple_Env/','AgenticPay_Env/','CaSiNo_Env/','NegotiationArena/','framework/','experiments/','tools/','tests/','ANL_Env/','supplementary/')

def logical(rel):
    if '/negotiation_final/' in rel:
        return rel.split('/negotiation_final/',1)[1]
    for prefix in ('active_code/','past_code/2026-12-03/files/','past_code/2026-12-03/snapshots/'):
        if rel.startswith(prefix):rel=rel[len(prefix):];break
    if rel.startswith('bpg_latest_clean/'):return rel[len('bpg_latest_clean/'):]
    for marker in ('/source_snapshot/','/snapshot/'):
        if marker in rel:return rel.split(marker,1)[1]
    if rel.startswith('external_upstreams/') or rel.startswith('checkpoints/'):
        return '@external/'+rel
    return rel

def priority(rel):
    return (0 if not rel.startswith(('active_code/','past_code/','runs/','checkpoints/')) else
            1 if rel.startswith('past_code/2026-12-03/files/') else
            2 if rel.startswith('active_code/') else 3 if '/snapshots/' in rel else 4,rel)

def outline(tree):
    rows=[]
    def walk(node,prefix=''):
        for child in ast.iter_child_nodes(node):
            if isinstance(child,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                name=prefix+child.name
                start=min([child.lineno]+[x.lineno for x in child.decorator_list])
                rows.append(dict(kind=type(child).__name__,name=name,start=start,end=child.end_lineno))
                walk(child,name+'.')
            else:walk(child,prefix)
    walk(tree)
    return sorted(rows,key=lambda r:r['start'])

def audit(root=ROOT):
    files=[];trees={};outlines={};errors=[];symlinks=[];registry=[];texts={}
    for base,dirs,names in os.walk(root,followlinks=False):
        dirs[:]=sorted(d for d in dirs if d not in PRUNE)
        for d in dirs:
            p=Path(base)/d
            if p.is_symlink():symlinks.append(dict(path=str(p.relative_to(root)),target=str(p.resolve())))
        for name in sorted(names):
            p=Path(base)/name
            if p.suffix not in ('.py','.sh','.toml'):continue
            rel=p.relative_to(root).as_posix();data=p.read_bytes();sha=hashlib.sha256(data).hexdigest()
            row=dict(path=rel,logical=logical(rel),sha256=sha,bytes=len(data),lines=len(data.splitlines()))
            files.append(row)
            if p.suffix!='.py':continue
            if sha not in trees:
                try:
                    text=data.decode('utf-8');tree=ast.parse(text,filename=rel)
                    trees[sha]=tree;texts[sha]=text;outlines[sha]=outline(tree)
                except (SyntaxError,UnicodeError) as exc:errors.append(dict(path=rel,error=str(exc)));continue
    grouped=defaultdict(list)
    for row in files:
        if row['path'].endswith('.py'):grouped[row['logical']].append(row)
    selected={name:sorted(rows,key=lambda r:priority(r['path']))[0] for name,rows in grouped.items()}
    modules={}
    for name,row in selected.items():
        if not name.startswith(OWN):continue
        mod=name[:-3].replace('/','.')
        if mod.endswith('.__init__'):mod=mod[:-9]
        modules[mod]=name
        for prefix in ('NegotiationArena.','tools.','ANL_Env.'):
            if mod.startswith(prefix):modules.setdefault(mod[len(prefix):],name)
        if mod.startswith('supplementary.LLM_Deliberation_integration.'):
            modules.setdefault('astra_integration.'+mod.split('LLM_Deliberation_integration.',1)[1],name)
    graphs={};externals={};variants={}
    for name,rows in grouped.items():
        if name.startswith('@external/'):continue
        # Every distinct source revision participates, not only the current copy.
        for row in sorted(rows,key=lambda r:priority(r['path'])):
            key=name+'@'+row['sha256']
            if key in graphs or row['sha256'] not in trees:continue
            tree=trees[row['sha256']];text=texts[row['sha256']]
            variants[key]=row
            ts=[tree]
            for node in ast.walk(tree):
                if isinstance(node,ast.Constant) and isinstance(node.value,str) and 'import ' in node.value:
                    try:ts.append(ast.parse(node.value))
                    except SyntaxError:pass
            deps=set();outside=set();candidates=[]
            for t in ts:
                for node in ast.walk(t):
                    if isinstance(node,ast.Import):candidates.extend(a.name for a in node.names)
                    elif isinstance(node,ast.ImportFrom):
                        base=node.module or ''
                        if node.level:
                            parts=Path(name).parent.parts
                            base='.'.join((*parts[:len(parts)-node.level+1],base)).rstrip('.')
                        candidates.extend([base]+[base+'.'+a.name for a in node.names])
                    elif isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='import_module':
                        if node.args and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str):candidates.append(node.args[0].value)
            # Fragmentary CHILD strings sometimes cannot be parsed independently.
            candidates+=re.findall(r'(?:from|import)\s+((?:framework|Simple_Env|AgenticPay_Env|CaSiNo_Env|arena_integration|experiments)\.[A-Za-z0-9_.]+)',text)
            for mod in candidates:
                sibling=(Path(name).parent/(mod.replace('.','/')+'.py')).as_posix()
                if mod in modules:deps.add(modules[mod])
                elif sibling in selected:deps.add(sibling)
                # Imported attributes are not separate missing modules.
                elif not any(mod.startswith(m+'.') for m in modules):outside.add(mod)
            for parent in Path(name).parents:
                init=(parent/'__init__.py').as_posix()
                if init in selected:deps.add(init)
            graphs[key]=sorted(deps);externals[key]=sorted(outside)
            if '/buyer/' in name or Path(name).name=='factory.py' or 'eval' in Path(name).stem or name.endswith('run_opponent_simulation_setting.py'):
                entries=[]
                for n in ast.walk(tree):
                    if isinstance(n,(ast.Assign,ast.AnnAssign)):
                        value=n.value
                        targets=n.targets if isinstance(n,ast.Assign) else [n.target]
                        labels=[ast.unparse(t) for t in targets]
                        if any('variant' in x.lower() or 'BUYER_CLASSES' in x or 'VARIANTS' in x for x in labels):
                            entries.append(dict(line=n.lineno,target=','.join(labels),expression=ast.unparse(value) if value is not None else "<annotation only>"))
                    elif isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument':
                        if any(isinstance(a,ast.Constant) and isinstance(a.value,str) and a.value.startswith('--') and any(x in a.value for x in ('method','variant','buyer-impl','buyer-kind','arms')) for a in n.args):
                            entries.append(dict(line=n.lineno,target='CLI',expression=ast.unparse(n)))
                    elif isinstance(n,ast.If) and Path(name).name=='factory.py':
                        entries.append(dict(line=n.lineno,target='factory dispatch condition',expression=ast.unparse(n.test)))
                if entries:registry.append(dict(path=row['path'],logical=name,entries=entries))
    return dict(schema=1,date='2026-12-04',files=files,selected=selected,variants=variants,graphs=graphs,
                external_import_candidates=externals,outlines=outlines,registry=registry,parse_errors=errors,
                symlinks=symlinks,pruned_directories=sorted(PRUNE),
                physical_python_files=sum(r['path'].endswith('.py') for r in files),unique_python_contents=len(trees))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    result=audit();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(physical_python_files=result['physical_python_files'],unique_python_contents=result['unique_python_contents'],logical_modules=len(result['selected']),parse_error_count=len(result['parse_errors'])),ensure_ascii=False))
if __name__=='__main__':main()
