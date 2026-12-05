"""Separate v4 campaign after a selected malformed candidate invalidated v3."""
import copy
import hashlib
from pathlib import Path
import resume_buyer30b_os_timeout_20261105 as previous

base=previous.base
OUT=base.ROOT/'runs/buyer30b_os_json_v4_20261105'


def build_manifest():
    m=previous.build_manifest()
    for phase in ['formal','smoke']:
        for c in m[phase]:
            dest=OUT/phase/c['block']/c['arm']/str(c['seed'])
            c['out']=str(dest);base.setarg(c['argv'],'--out',dest)
            c['argv'][1]=str(base.ROOT/'tools/agenticpay_os_json_v4_repro_20261105.py')
    extra=copy.deepcopy(m['smoke'][0]);extra.update(seed=202611021,expected=1)
    dest=OUT/'smoke'/extra['block']/extra['arm']/str(extra['seed'])
    extra['out']=str(dest);base.setarg(extra['argv'],'--out',dest)
    base.setarg(extra['argv'],'--seed',extra['seed'])
    base.setarg(extra['argv'],'--tasks','only_multi_seller/Task7_s3_short_term_rental_negotiation.py')
    m['smoke'].insert(0,extra);m['expected_smoke']=3
    m['os']='v4 guided candidate JSON + v3 prompts, public context and handshake'
    m['new_protocol']=dict(reason='One malformed candidate was selected after fallback in v3; keep that batch invalid.',
        version='v4',changes=['guided JSON candidate decoding'],new_formal_cohort=True,
        preserve_all_prior_attempts=True,may_change_sampling_distribution=True,extra_model_calls=0,
        same_n_temperature_token_caps_models_and_seeds=True)
    for p in [Path(__file__),base.ROOT/'framework/ap_os_json_v4_20261105.py',
              base.ROOT/'tools/agenticpay_os_json_v4_repro_20261105.py',base.ROOT/'tests/test_os_json_v4_20261105.py']:
        m['sources'][str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
    return m


def main():
    base.OUT=OUT
    base.REPORT=base.ROOT/'docs/shared/2026-11-05_30B买方OS_v4格式约束_实时结果_CN.md'
    base.build_manifest=build_manifest
    base.freeze=lambda version,sources,metadata:previous.ORIGINAL_FREEZE('buyer30b_os_json_v4_20261105',sources,metadata)
    # Keep the inherited progress table, but clearly identify the changed decoding version.
    publish=base.publish
    def tagged_publish(*args,**kwargs):
        publish(*args,**kwargs)
        with base.REPORT.open('a') as f:
            f.write('\n本目录为 OS v4：在 v3 上增加候选 JSON 约束解码，可能改变采样分布；'
                    '不与 v3 合并。N、温度、token 上限、模型和谈判轮数不变，无额外修复调用。\n')
    base.publish=tagged_publish
    base.main()


if __name__=='__main__':main()
