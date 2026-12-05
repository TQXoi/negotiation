"""Simple_Env buyers for BPG with an in-dialogue belief over the seller's expected price (2026-11-23).

See framework/bpg/threshold_seller_20261123.py.  Nothing is fitted offline: the belief starts flat
(optionally floored by a per-item cost prior from the strong model, which only states cost) and is
updated from this dialogue's public turns.  The generator and the offer floors are the same as the
main BPG arm (``bpgF_dt_reader_cal``: prompt "gen_firm", counter option on).

These classes are not in Simple_Env/buyer/factory.py; ``register`` adds them at run time
(tools/simple_threshold_eval_20261123.py), so no existing file is modified.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Dict, Optional

from framework.bpg.generator import LLMGenerator
from framework.bpg.llm import LLMRunner
from framework.bpg.threshold_seller_20261123 import ROUND_AWARE, ThresholdAgent, ThresholdParams
from Simple_Env.buyer.bpg_buyer import DEFAULT_MODEL, FIRM, BPGBuyer

ROOT = Path(__file__).resolve().parents[2]
#: Lowest offer per ordinal: 5th percentile of logged *buyer* offers (no seller data, no cost labels).
SUPPORT = ROOT / "checkpoints/bpg/simple_first128_v2b/offer_support.json"
ANON_PRIOR = Path(os.environ.get("BPG_COST_PRIOR", str(ROOT / "assets/priors/cost_quantiles.jsonl")))   # named items, batched

_LOCK = threading.Lock()
_RUNNERS: Dict[str, LLMRunner] = {}


def _runner() -> LLMRunner:
    spec = os.environ.get("NEGOTIATION_BPG_MODEL", DEFAULT_MODEL)
    with _LOCK:
        if spec not in _RUNNERS:
            _RUNNERS[spec] = LLMRunner(spec, os.environ.get("NEGOTIATION_BPG_CACHE", "runs/bpg/online_llm_cache.jsonl"),
                                       workers=8)
        return _RUNNERS[spec]


class ThresholdBPGBuyer(BPGBuyer):
    variant_name = "bpgT_dt"
    belief_mode = "threshold"
    use_cost_floor = False
    params = ThresholdParams()

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_):
        self.variant = self.variant_name
        cost_prior = None
        if self.use_cost_floor:
            from framework.bpg.ladder_20261123 import LLMQuantilePrior
            if not ANON_PRIOR.exists():
                raise FileNotFoundError(f"{ANON_PRIOR} is needed for {self.variant_name}")
            cost_prior = LLMQuantilePrior(ANON_PRIOR)
        floors = json.loads(SUPPORT.read_text())["q05_by_ordinal"]
        gen = LLMGenerator.from_prompt_name(_runner(), FIRM.split(":", 1)[1])
        self.agent = ThresholdAgent(gen, support_floors=floors, params=self.params, cost_prior=cost_prior,
                                    counter_option=True)
        self._episode_seed = 0


class ThresholdBPGCostFloorBuyer(ThresholdBPGBuyer):
    variant_name = "bpgT_dt_costfloor"
    use_cost_floor = True


class RoundAwareBuyer(ThresholdBPGBuyer):
    """T2: round-aware prior on the expected-price curve (opens near list price, concedes late)."""
    variant_name = "bpgT2_dt"
    params = ROUND_AWARE


class RoundAwareCostFloorBuyer(RoundAwareBuyer):
    variant_name = "bpgT2_dt_costfloor"
    use_cost_floor = True


class LLMLedBuyer(ThresholdBPGBuyer):
    """LLM-led BPG (framework/bpg/llm_led_20261123.py): our own LLM reads the seller, proposes and chooses
    the move; the framework keeps the expected-price curve consistent and scores the candidates."""
    variant_name = "bpgLLM_led"

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_):
        from framework.bpg.llm_led_20261123 import LLMLedAgent
        self.variant = self.variant_name
        floors = json.loads(SUPPORT.read_text())["q05_by_ordinal"]
        runner = _runner()
        gen = LLMGenerator.from_prompt_name(runner, FIRM.split(":", 1)[1])
        self.agent = LLMLedAgent(runner, gen, support_floors=floors)
        self._episode_seed = 0


#: Walk-away model fitted on the public actions of logged dialogues on the 802 training items (no cost labels),
#: written by tools/offline_walk_check_20261124.py (2026-11-24).
WALK_HAZARD = ROOT / "runs/simple/ladder_20261124_walk/offline_r0/walk_hazard_all802.json"


class WalkAwareBuyer(ThresholdBPGBuyer):
    """T2W (2026-11-24): T2 + walk-away risk by round / gap / no-move, and seller patience learned in the dialogue."""
    variant_name = "bpgT2W_dt"
    params = ROUND_AWARE

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_):
        from framework.bpg.walk_hazard_20261124 import WalkAwareAgent, WalkHazard
        super().__init__(client, max_tokens, temperature, top_p)
        if not WALK_HAZARD.exists():
            raise FileNotFoundError(f"{WALK_HAZARD} is needed for {self.variant_name}")
        old = self.agent
        self.agent = WalkAwareAgent(old.generator, WalkHazard.load(WALK_HAZARD),
                                    support_floors=old.planner.support_floors, params=self.params,
                                    cost_prior=old.cost_prior, counter_option=True)


class WalkAwareCostFloorBuyer(WalkAwareBuyer):
    """T_floorW: T_floor (flat curve prior + cost-prior floor) + the walk-away model."""
    variant_name = "bpgTW_dt_costfloor"
    params = ThresholdParams()
    use_cost_floor = True


THRESHOLD_VARIANTS = {c.variant_name: c for c in (ThresholdBPGBuyer, ThresholdBPGCostFloorBuyer,
                                                    RoundAwareBuyer, RoundAwareCostFloorBuyer, LLMLedBuyer,
                                                    WalkAwareBuyer, WalkAwareCostFloorBuyer)}


def register(buyer_classes: Optional[dict] = None) -> dict:
    """Add the threshold variants to Simple_Env's buyer registry (in memory only)."""
    if buyer_classes is None:
        from Simple_Env.buyer import factory
        buyer_classes = factory.BUYER_CLASSES
    buyer_classes.update(THRESHOLD_VARIANTS)
    return buyer_classes
