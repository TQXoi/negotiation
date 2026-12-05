"""Small frozen-request diagnostic, not another full benchmark campaign."""
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
import run_ap_public_portfolio_20261110 as engine
from service_diagnostic_20261116 import service

OUT=ROOT/'runs/marketplace_transport_diagnostic_20261116_r0'
REPORT=ROOT/'docs/shared/2026-11-16_Marketplace五组中断与格式诊断_CN.md'
FIXTURE=ROOT/'tools/marketplace/fixtures/transport_diagnostic_20261116.json'
GENERIC=('\nOUTPUT FORMAT: Return a compact JSON object matching one schema branch. '
    'Sending messages requires at least one actual text or payment; include the recipient and content. '
    'For search include the query and a positive page number. Use check_messages to read replies. '
    'Omit fields absent from the selected branch. Keep reason to one sentence. Avoid repetition.')
ROLE=('\nSELLER OUTPUT: Return one BusinessAction object. Use text for a question or refusal, '
    'and order_proposal for a purchasable quote. Use actual menu prices and report unavailable '
    'requirements truthfully. Do not output buyer search or payment actions. The following '
    'JSON Schema defines the exact output fields: ')
RESULTS=[]


def publish(stage,**extra):
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    engine.save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),updated_cst=now,results=RESULTS,**extra))
    lines=['# Marketplace 五组实验中断与格式诊断','',f'北京时间 {now}；状态 {stage}。','',
        '## 当前可报告结果','',
        '五组 20261116_r0 在首个开发 seed 的 OS 阶段停止。official、fixed_batch、OG-adapted '
        '均完成 3 客户、效用 0、成交 0/3；OS 未完成，BPG 尚未执行。'
        '这些零分不能用作方法排名：此前能成交的 fixed_batch 也退化，说明必须排查新适配。'
        '固定询问的 18 次卖方响应全部是 text，没有结构化订单。'
        'OS 的失败输出出现字符串中嵌入重复 JSON 片段、4096 token 截断和超出剩余模拟轮数。', '',
        '## 本轮限定诊断','',
        '暂停整批重跑。固定两个历史上成功生成订单的卖方请求，每个比较五种 schema/提示组合；'
        '固定一个失败的 OS 评估请求，比较原版和显式格式、字符串/轮数上限版本。共 12 个单请求，无格式重试。'
        '模型仍 Qwen3-14B，统一 guidance 紧凑 JSON 解码；只诊断接口，不统计为谈判收益。'
        '这里使用历史固定请求和已见场景，不属于新泛化实验；不得据此挑选有利交易结果。', '',
        '| 请求 | 版本 | HTTP | 结束原因 | 动作/轨迹数 | 输出 token |',
        '|---|---|---:|---|---|---:|']
    for r in RESULTS:
        lines.append(f'| {r["case"]} | {r["variant"]} | {r.get("http_status")} | {r.get("finish_reason")} | {r.get("action_type") or r.get("trajectory_length")} | {r.get("completion_tokens")} |')
    lines+=['','诊断不自动触发整批实验。须先检查订单字段、OS 模拟有效性和完整交易链，再冻结新配置。','',
            '```json',json.dumps(extra,ensure_ascii=False,indent=2),'```','',f'原始记录：{OUT}']
    tmp=REPORT.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(REPORT)


def request(case,variant,payload):
    dest=OUT/'requests'/f'{case}_{variant}'
    dest.mkdir(parents=True,exist_ok=False)
    engine.save(dest/'request.json',payload)
    req=urllib.request.Request('http://127.0.0.1:8045/v1/chat/completions',
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=240) as response:
            status=response.status;body=response.read()
    except urllib.error.HTTPError as error:
        status=error.code;body=error.read()
    (dest/'response.json').write_bytes(body)
    d=json.loads(body);row=dict(case=case,variant=variant,http_status=status)
    if d.get('choices'):
        c=d['choices'][0];row.update(finish_reason=c.get('finish_reason'),
            completion_tokens=(d.get('usage') or {}).get('completion_tokens'))
        try:
            parsed=json.loads(c['message']['content'])
            row.update(action_type=parsed.get('action_type'),trajectory_length=len(parsed.get('trajectory',[])))
            if 'order_proposal_message' in parsed and parsed['order_proposal_message']:
                order=parsed['order_proposal_message']
                row.update(item_count=len(order.get('items',[])),price=order.get('total_price'))
        except (ValueError,TypeError):row['invalid_json']=True
    else:row['error']=d
    RESULTS.append(row);engine.save(OUT/'results.json',RESULTS);publish('diagnosing',case=case,variant=variant)


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    engine.OUT=OUT;engine.publish=publish
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    sources=[Path(__file__),FIXTURE,ROOT/'tools/marketplace/service_diagnostic_20261116.py',
        ROOT/'tools/marketplace/serve_compact_20261115_r1.py',ROOT/'tools/marketplace/fixtures/action_envelopes_20261116.json']
    engine.save(OUT/'manifest.json',dict(sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        diagnostic_only=True,max_requests=12,no_retries=True,max_model_len=8192,max_output_tokens=4096))
    for p in sources:
        q=OUT/'source_snapshot'/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(p.read_bytes())
    try:
        deadline=time.monotonic()+24*3600
        while True:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            rows=[tuple(map(int,l.split(','))) for l in raw.splitlines()]
            if any(i!=4 and m<1000 and total>=40000 and u<5 for i,m,total,u in rows):break
            if time.monotonic()>deadline:raise TimeoutError('No idle GPU')
            publish('waiting_for_idle_gpu');time.sleep(20)
        service(engine,'Qwen3-14B',8045)
        wire=json.loads((ROOT/'tools/marketplace/fixtures/action_envelopes_20261116.json').read_text())['BusinessEnvelope']
        for case in json.loads(FIXTURE.read_text()):
            if case['id'].startswith('seller'):
                original=case['request']
                oldtext=original['messages'][0]['content']
                context=oldtext.split('\nOUTPUT FORMAT:',1)[0]
                for variant in ['legacy_old_prompt','branch_old_prompt','branch_generic_prompt','branch_role_schema','legacy_role_schema']:
                    payload=copy.deepcopy(original)
                    schema=payload['response_format']['json_schema']['schema']
                    if variant.startswith('branch'):
                        schema=wire
                        payload['response_format']['json_schema'].update(name='BusinessEnvelope',schema=wire)
                    text=oldtext
                    if variant=='branch_generic_prompt':text=context+GENERIC
                    if variant.endswith('role_schema'):text=context+ROLE+json.dumps(schema)
                    payload['messages']=[dict(role='user',content=text)]
                    request(case['id'],variant,payload)
            else:
                for variant in ['original','bounded_explicit_schema']:
                    payload=copy.deepcopy(case['request'])
                    if variant!='original':
                        text=payload['messages'][0]['content']
                        m=re.search(r'at most (\d+) future turns',text)
                        remaining=int(m.group(1)) if m else 24
                        schema=payload['response_format']['json_schema']['schema']
                        schema['properties']['trajectory']['maxItems']=remaining
                        schema['$defs']['ImaginedTurn']['properties']['text']['maxLength']=240
                        text+='\nSIMULATION OUTPUT SCHEMA: '+json.dumps(schema)+(
                            '\nEach text is a short natural-language turn, NOT nested JSON. '
                            'Do not add fields such as recipient or reason inside text. '
                            'Stop at the terminal outcome and report it once.')
                        payload['messages']=[dict(role='user',content=text)]
                    request(case['id'],variant,payload)
        publish('complete')
    except BaseException:
        publish('needs_attention',error=traceback.format_exc());raise
    finally:engine.cleanup()


if __name__=='__main__':main()
