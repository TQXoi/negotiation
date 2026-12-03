"""Tests for tools/run_agorabench_bpg_20261124.py with fake models (no server, no network)."""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import run_agorabench_bpg_20261124 as ab  # noqa: E402


def test_parsing_and_outcome():
    assert ab.parse_action('Thought: maybe [DEAL] later\nTalk: hi\nAction: [BUY] $480') == ('BUY', 480.)
    assert ab.parse_action('Talk: no\nAction: [REJECT]') == ('REJECT', None)
    r = ab.rebuild('Thought: I will [DEAL] soon\nTalk: [QUIT]? no. $300 please\nAction: [BUY] $310', 'BUY', 300.)
    assert '[DEAL]' not in r and '[QUIT]' not in r.split('Action')[0] and r.endswith('Action: [BUY] $300.00')
    turns = [('Action: [BUY] $250', 'Action: [SELL] $520'), ('Action: [DEAL] $520', 'Talk: thanks')]
    assert ab.outcome(turns, 400, 500, 10) == dict(kind='deal', by='buyer', price=520., turn=2)
    assert ab.outcome([('Action: [BUY] $300', 'Action: [DEAL] $300')], 400, 500, 10)['price'] == 300.
    assert ab.outcome([('Action: [BUY] $300', 'Action: [QUIT]')], 400, 500, 10)['kind'] == 'quit'
    assert ab.outcome([('Action: [BUY] $300', 'Thought: [DEAL]? no\nAction: [SELL] $500')], 400, 500, 10)['kind'] == 'substring_end'
    assert abs(ab.ab_metric(450, 500, 550, 400) - (1.0139*.5 + 0.8812*(100/150) + 1.1049)) < 1e-9
    assert ab.ab_metric(390, 500, 550, 400) == 1.0139+0.8812+1.1049 and ab.ab_metric(None, 500, 550, 400) == 0.


def test_public_history():
    conv = [dict(role='system', content='s'), dict(role='user', content='Hi'),
            dict(role='user', content='Talk: 550.\nAction: [SELL] $550'),
            dict(role='assistant', content='Thought: x\nTalk: 250?\nAction: [BUY] $250'),
            dict(role='user', content='Talk: no.\nAction: [REJECT]'),
            dict(role='assistant', content='Thought: x\nTalk: 280?\nAction: [BUY] $280'),
            dict(role='user', content='Talk: 520.\nAction: [SELL] $520')]
    h, ask, t = ab.public_history(conv)
    assert t == 2 and ask == 520.
    assert [(x['role'], x['round']) for x in h] == [('seller', 0), ('buyer', 1), ('seller', 1), ('buyer', 2), ('seller', 2)]
    assert 'SELLER_PRICE($550.00)' in h[2]['content']          # REJECT holds the last ask


RUN = textwrap.dedent('''
    import json, sys, re
    sys.path.insert(0, {tools!r}); sys.path.insert(0, {root!r})
    import run_agorabench_bpg_20261124 as ab
    from pathlib import Path
    class Seller:
        def __init__(self): self.prompts = []
        def __call__(self, messages, seed=None):
            self.prompts.append(messages)
            assert "cost is $400" in messages[0]["content"]
            offers = [float(x) for m in messages if m["role"] == "user" for x in re.findall(r"\\[BUY\\] \\$(\\d+(?:\\.\\d+)?)", m["content"])]
            if offers and offers[-1] >= 430: return "Thought: fine [ok]\\nTalk: deal\\nAction: [DEAL] ${{:.2f}}".format(offers[-1])
            return "Thought: hold\\nTalk: Best I can do.\\nAction: [SELL] ${{}}".format(550 - 20*len(offers))
    class Buyer:
        def __init__(self): self.systems = []
        def __call__(self, messages, seed=None):
            self.systems.append(messages[0]["content"])
            m = re.findall(r"offer exactly \\$(\\d+(?:\\.\\d+)?)", messages[0]["content"])
            return "Thought: I may deal later\\nTalk: How about it?\\nAction: [BUY] ${{}}".format(m[-1] if m else 1)
    out = {{}}
    for arm in ["og", "bpg", "og_ab"]:
        rows = ab.run_arm(Path({out!r}), arm, "vanilla", ["Camera"], 2, 10, Buyer(), Seller(), dict(buyer="Qwen3-14B", seller="Qwen3-30B"))
        out[arm] = rows
    print(json.dumps(out))
''')


def test_end_to_end_with_fake_models(tmp_path):
    code = RUN.format(tools=str(ROOT/'tools'), root=str(ROOT), out=str(tmp_path/'r'))
    p = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, capture_output=True, text=True, env={'PATH': '/usr/bin:/bin'})
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    for arm in ['og', 'bpg', 'og_ab']:
        assert len(out[arm]) == 2 and all(r['kind'] == 'deal' for r in out[arm]), out[arm]
    og = out['og'][0]
    # our OG offers 500*(0.5+0.5*t/9); the ask is 550-20t; at t=7 the ask 410 <= offer 444.44 -> the buyer accepts 410
    # (the fake buyer LLM ignores the accept instruction, so the Action is overridden once)
    assert og['by'] == 'buyer' and abs(og['price'] - 410.) < .01 and og['buyer_turns'] == 8 and og['overrides'] == 1
    # og_ab: AgoraBench's own schedule 500*(0.5+0.5*t/10): first >= 430 is t=8 -> 450
    assert out['og_ab'][0]['by'] == 'seller' and abs(out['og_ab'][0]['price'] - 450.) < .01
    assert not og['below_cost'] and og['score_valid'] == og['score_ab']
    tr = [json.loads(x) for x in (tmp_path/'r/bpg/vanilla/Camera/transcripts.jsonl').read_text().splitlines()]
    assert all('[DEAL]' not in t[0].split('Action')[0] for s in tr for t in s['turns'])   # buyer Thought sanitized
    assert (tmp_path/'r/og_ab/vanilla/Camera/Qwen3-14B_Qwen3-30B.txt').exists()
