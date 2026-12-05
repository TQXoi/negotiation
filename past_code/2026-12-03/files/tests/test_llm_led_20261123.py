"""Tests for the LLM-led BPG (2026-11-23) with a scripted stand-in for the LLM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework.bpg.dialogue import Episode, SellerResponse, Utterance  # noqa: E402
from framework.bpg.generator import TemplateGenerator  # noqa: E402
from framework.bpg.llm_led_20261123 import LLMLedAgent, LLMLedBelief, LLMLedParams, Reading  # noqa: E402
from framework.bpg.planner import NegotiationState  # noqa: E402

FLOORS = [0.31, 0.40, 0.43, 0.50, 0.65, 0.66]


class FakeRunner:
    def __init__(self, reading, candidates, choice):
        self.reading, self.candidates, self.choice = reading, candidates, choice
        self.calls = []

    def one(self, prompt, max_tokens=256, temperature=0.0, seed=0):
        self.calls.append(prompt[:60])
        if "Focus on the seller's latest message" in prompt:
            return json.dumps(self.reading)
        if "Propose" in prompt:
            return json.dumps({"candidates": self.candidates})
        if "Choose this turn's move" in prompt:
            return self.choice
        raise AssertionError("unexpected prompt")


def _ep():
    resp = SellerResponse(1, 1, "counter", 95.0, "I can't go below $95, that's already a great price.", 40.0, None,
                          None, 1, 0)
    return Episode(key="k", item_id="it", category="c", title="Widget", budget=100.0, list_price=125.0, max_turns=6,
                   variant="sim", source="sim",
                   dialogue=[Utterance("buyer", 1, "Would you take $40?", "offer", 40.0),
                             Utterance("seller", 1, resp.talk, "counter", 95.0)],
                   responses=[resp])


STATE = NegotiationState(round_id=2, max_turns=6, budget=100.0, list_price=125.0, title="Widget", my_offers=[40.0],
                         seller_counter=95.0, seller_counters=[95.0], transcript="...")
CANDS = [{"action": "OFFER", "price": 50, "reason": "small step"},
         {"action": "OFFER", "price": 60, "reason": "bigger step"},
         {"action": "ACCEPT", "price": None, "reason": "close now"},
         {"action": "OFFER", "price": 150, "reason": "over budget"}]
READ = {"stance": "firm", "stated_floor": 95, "lowest_now_low": 85, "lowest_now_high": 95, "reason": "names $95"}


def test_reading_parse_is_robust():
    r = Reading.parse('noise {"stance": "FINAL", "stated_floor": "$1,200", "lowest_now_low": 900, "lowest_now_high": 800}')
    assert r.stance == "final" and r.stated_floor == 1200.0 and (r.low, r.high) == (800.0, 900.0)
    assert Reading.parse("not json").stance == "neutral"


def test_stated_floor_and_range_move_the_curve():
    b0 = LLMLedBelief(LLMLedParams(), list_level=1.25)
    b1 = LLMLedBelief(LLMLedParams(), list_level=1.25)
    b1.apply_reading(Reading(stance="final", stated_floor=90.0, low=88.0, high=95.0), 2, 6, 100.0)
    assert abs(b1.summary_for(6, 6)["q50"] - 0.90) < abs(b0.summary_for(6, 6)["q50"] - 0.90)
    assert abs(b1.summary_for(2, 6)["q50"] - 0.915) < 0.08


def test_agent_follows_the_llm_choice_and_scores_candidates():
    runner = FakeRunner(READ, CANDS, '{"choice": 2, "reason": "balance"}')
    out = LLMLedAgent(runner, TemplateGenerator(), support_floors=FLOORS).act(_ep(), STATE)
    plan = out["plan"]
    assert plan["action"] == "OFFER" and plan["price"] == 60.0
    cands = plan["diagnostics"]["candidates"]
    assert all("p_accept" in c and "exp_saving" in c for c in cands)
    acc = [c for c in cands if c["action"] == "ACCEPT"][0]
    assert acc["legal_price"] == 95.0 and abs(acc["exp_saving"] - 0.05) < 1e-6
    over = [c for c in cands if c["price"] == 150][0]
    assert over["legal_price"] <= 100.0 and over["violations"]
    assert out["belief_mode"] == "llm_led" and out["belief"]["readings"]


def test_unparseable_choice_falls_back_to_best_scored():
    runner = FakeRunner(READ, CANDS, "I think option two")
    out = LLMLedAgent(runner, TemplateGenerator(), support_floors=FLOORS).act(_ep(), STATE)
    cands = out["plan"]["diagnostics"]["candidates"]
    best = max(cands, key=lambda c: c["exp_saving"])
    assert out["plan"]["price"] == best["legal_price"]


def test_no_cost_label_is_read():
    ep = _ep()
    ep2 = Episode(**{**ep.__dict__, "seller_reservation": 12.0})
    runner = FakeRunner(READ, CANDS, '{"choice": 1}')
    a = LLMLedAgent(runner, TemplateGenerator(), support_floors=FLOORS)
    assert np.array_equal(a.belief(ep).log_post, a.belief(ep2).log_post)
