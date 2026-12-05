import argparse
import json
from pathlib import Path
from .data import atomic_json, immutable_json


def main():
    parser=argparse.ArgumentParser(description='Local, bounded SLM harness arena. Default backend is mock.')
    parser.add_argument('command',choices=('plan','run','summarize','preflight','serve','replay','casino'))
    parser.add_argument('--config',default=str(Path(__file__).parent/'configs/phase1.json'))
    parser.add_argument('--stage',default='smoke');parser.add_argument('--backend',choices=('mock','live'),default='mock')
    parser.add_argument('--out',required=True);parser.add_argument('--server-manifest')
    parser.add_argument('--reference',default='direct');parser.add_argument('--input');parser.add_argument('--arm',default='numeric')
    parser.add_argument('--vllm-python',default='/work5/qixint/venvs/vllm-cu124/bin/python')
    parser.add_argument('--gpus',default='2,0');parser.add_argument('--items',type=int,default=2)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());out=Path(args.out)
    ownership=json.loads(Path(args.server_manifest).read_text()) if args.server_manifest else None
    if args.backend=='live' and args.command in ('run','casino') and ownership is None:parser.error('--server-manifest required for live inference')
    if args.command=='plan':
        from .runner import prepare,run_lock
        manifest,_=prepare(config,args.stage,args.backend)
        with run_lock(out):immutable_json(out/'manifest.json',manifest)
        result=dict(output=str(out/'manifest.json'),**manifest['upper_bounds'],split=manifest['split'])
    elif args.command=='run':
        from .runner import run
        result=run(config,args.stage,args.backend,out,ownership)
    elif args.command=='summarize':
        from .metrics import summarize
        result=summarize(out,args.reference);atomic_json(out/'summary.json',result)
    elif args.command=='preflight':
        from .serve import preflight
        result=preflight(config);atomic_json(out/'preflight.json',result)
    elif args.command=='serve':
        from .serve import serve
        serve(config,out,args.vllm_python,tuple(map(int,args.gpus.split(','))));return
    elif args.command=='replay':
        from .replay import run_replay
        from .data import split_plan
        if not args.input:parser.error('--input required')
        # Whole predeclared development fold, no historical First-128 labels.
        c=json.loads(json.dumps(config));_,audit=split_plan(c,'smoke');c['stages']['replay']={'items':audit['dev_count']}
        chosen,_=split_plan(c,'replay');ids={str(r['item_id']) for r in chosen}
        if args.backend=='live' and args.arm in ('level','delta','forecast') and ownership is None:parser.error('--server-manifest required for language replay')
        result=run_replay(config,out,args.input,args.arm,ids,args.backend,ownership)
    else:
        from .casino import run_casino
        result=run_casino(config,out,args.backend,ownership,args.items)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.command=='run' and result.get('stopped_on_error'):raise SystemExit(2)


if __name__=='__main__':main()
