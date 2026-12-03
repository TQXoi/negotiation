"""OS v3 prompts/adapters plus v4 guided JSON candidate decoding."""
import hashlib
import json
from pathlib import Path
import sys
import agenticpay_os_wrapup_repro_20261105 as previous

ROOT=Path(__file__).resolve().parents[1]
INJECTION = '''
from framework.ap_os_json_v4_20261105 import constrain as _constrain_candidate
_before_guided_post = requests.Session.post
def _guided_post(session, url, *args, **kwargs):
    original = kwargs.get("json") or {}
    if url == endpoint:
        updated = _constrain_candidate(original, buyer=not getattr(_role, "seller", False))
        if updated is not original:
            kwargs["json"] = updated
            with open(trace_path + ".guided_json.jsonl", "a") as sink:
                sink.write(json.dumps({"model": updated.get("model"), "schema": updated["guided_json"],
                    "temperature": updated.get("temperature"), "max_tokens": updated.get("max_tokens")}) + "\\n")
    return _before_guided_post(session, url, *args, **kwargs)
requests.Session.post = _guided_post
'''


def patch_child(source):
    anchor='requests.Session.post = _audit_post'
    assert source.count(anchor)==1
    return source.replace(anchor,anchor+'\n'+INJECTION)


def main():
    out=Path(sys.argv[sys.argv.index('--out')+1]);out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'framework/ap_os_json_v4_20261105.py']
    manifest=dict(version='os_v4_guided_candidate_json',parent='os_v3_context_handshake',
        constrained_decoding=True,candidate_sampling_distribution_changed=True,
        posthoc_repair=False,extra_model_calls=0,token_temperature_and_n_changes=False,
        do_not_pool_with_v3=True,sources={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    p=out/'guided_decoding_manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:p.write_text(json.dumps(manifest,indent=2))
    original=previous.baseline.child
    previous.baseline.child=lambda:patch_child(original())
    previous.main()


if __name__=='__main__':main()
