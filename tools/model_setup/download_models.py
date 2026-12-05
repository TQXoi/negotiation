"""Download pinned official HF weights directly to local_dir; verify content hashes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--revision',required=True)
    p.add_argument('--root',default='/work5/qixint/models');p.add_argument('--evidence',required=True);p.add_argument('--reserve-gib',type=float,default=10)
    a=p.parse_args();out=Path(a.evidence).resolve();out.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HOME']=str(out/'hf_cache');os.environ['HF_HUB_DISABLE_XET']='1';os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
    from huggingface_hub import HfApi,snapshot_download
    api=HfApi();info=api.model_info(a.repo,revision=a.revision,files_metadata=True)
    if info.sha!=a.revision:raise RuntimeError('Revision mismatch')
    files=[f for f in info.siblings if '/' not in f.rfilename and f.rfilename!='.gitattributes']
    root=Path(a.root);dest=root/a.repo.split('/')[-1];root.mkdir(parents=True,exist_ok=True)
    required=sum(max(0,(f.size or 0)-((dest/f.rfilename).stat().st_size if (dest/f.rfilename).exists() else 0)) for f in files)
    if shutil.disk_usage(root).free-required<a.reserve_gib*2**30:raise RuntimeError('Insufficient free disk after safety reserve')
    state=dict(repo=a.repo,revision=info.sha,destination=str(dest),source=api.endpoint,total_bytes=sum(f.size or 0 for f in files),status='downloading',started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    state_path=out/(dest.name+'.json');write(state_path,state);print(json.dumps(state),flush=True)
    try:
        snapshot_download(repo_id=a.repo,revision=info.sha,local_dir=str(dest),allow_patterns=[f.rfilename for f in files],max_workers=2)
        state['status']='verifying';write(state_path,state);hashes={}
        for f in files:
            path=dest/f.rfilename
            if path.stat().st_size!=f.size:raise RuntimeError('File size mismatch: '+f.rfilename)
            h=hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda:handle.read(8*1024*1024),b''):h.update(block)
            actual=h.hexdigest()
            if f.lfs and actual!=f.lfs.sha256:raise RuntimeError('SHA256 mismatch: '+f.rfilename)
            hashes[f.rfilename]=dict(bytes=f.size,sha256=actual,remote_lfs_sha256=f.lfs.sha256 if f.lfs else None)
            print('VERIFIED '+f.rfilename,flush=True)
        state.update(status='verified',files=hashes,completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),disk_free_bytes=shutil.disk_usage(root).free)
        write(state_path,state);write(dest/'model_provenance.json',state)
        print('COMPLETE '+str(dest),flush=True)
    except BaseException as exc:
        state.update(status='incomplete',error_type=type(exc).__name__);write(state_path,state);raise

if __name__=='__main__':main()
