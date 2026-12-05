"""Simple_Env adapter for the principled BPG buyer (framework/bpg).

The adapter only translates: Simple_Env history -> ``Episode`` (Thought blocks
stripped, seller cost hidden) and ``NegotiationState``; ``Plan`` + talk ->
the Thought/Talk/Action message the environment parses.  All decisions live
in ``framework/bpg``.

Artifacts come from ``NEGOTIATION_BPG_ARTIFACTS`` (default: the random-128
held-out fit), the LLM endpoint from ``NEGOTIATION_BPG_MODEL``.
"""

from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import (
    format_action_message,
    parse_action,
)
from framework.bpg.agent import BPGAgent, BPGComponents
from framework.bpg.dialogue import episode_from_simple_history
from framework.bpg.llm import LLMRunner
from framework.bpg.planner import NegotiationState

DEFAULT_ARTIFACTS = "checkpoints/bpg/simple_random128"
DEFAULT_PRIOR = "checkpoints/simple_random128/scenario_cost_prior_v2_price_only.json"
DEFAULT_MODEL = "openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base"

_SHARED: Dict[str, BPGComponents] = {}
_LOCK = threading.Lock()


def _components(art: Optional[str] = None) -> BPGComponents:
    art = art or os.environ.get("NEGOTIATION_BPG_ARTIFACTS", DEFAULT_ARTIFACTS)
    with _LOCK:
        if art not in _SHARED:
            runner = LLMRunner(os.environ.get("NEGOTIATION_BPG_MODEL", DEFAULT_MODEL),
                               os.environ.get("NEGOTIATION_BPG_CACHE", "runs/bpg/online_llm_cache.jsonl"),
                               workers=8)
            # Each artifact directory carries the prior fitted on its own fit pool, so a
            # split's components can never be mixed with another split's prior.
            own_prior = os.path.join(art, "scenario_cost_prior.json")
            prior = own_prior if os.path.exists(own_prior) else os.environ.get("NEGOTIATION_BPG_PRIOR", DEFAULT_PRIOR)
            _SHARED[art] = BPGComponents.load(art, prior, runner)
        return _SHARED[art]


class BPGBuyer:
    variant_name = "bpg_dt"
    planner_kind = "dt"
    generator_kind = "llm"
    belief_mode = "full"
    counter_option = False
    log_policy_prompt = False
    artifacts: Optional[str] = None      # per-variant override of NEGOTIATION_BPG_ARTIFACTS

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_: Any):
        self.variant = self.variant_name
        self.agent = BPGAgent(_components(self.artifacts), planner_kind=self.planner_kind,
                              generator_kind=self.generator_kind, belief_mode=self.belief_mode,
                              counter_option=self.counter_option,
                              log_policy_prompt=self.log_policy_prompt)
        self._episode_seed = 0

    def act(self, *, scenario, history, round_id, max_turns) -> Tuple[Any, Dict[str, Any]]:
        sc = asdict(scenario)
        sc["max_turns"] = max_turns
        ep = episode_from_simple_history(sc, history)
        my_offers = [u.price for u in ep.dialogue if u.role == "buyer" and u.action == "offer" and u.price is not None]
        counters = [r.price for r in ep.responses if r.action == "counter" and r.price is not None]
        last_seller = ep.responses[-1] if ep.responses else None
        # The environment lets the buyer [DEAL] the seller's latest [SELL] price,
        # even if a plain [REJECT] came after it.
        standing = counters[-1] if counters else None
        state = NegotiationState(
            round_id=round_id, max_turns=max_turns, budget=float(scenario.buyer_budget),
            list_price=float(scenario.reference_price), title=str(scenario.title),
            my_offers=my_offers, seller_counter=standing, seller_counters=counters,
            transcript=ep.transcript(), last_seller_talk=last_seller.talk if last_seller else "",
        )
        truth = float(scenario.seller_cost) / float(scenario.buyer_budget) if self.belief_mode == "oracle" else None
        if self.belief_mode.startswith("noisy:"):
            # noisy oracle (E1): centre = true r + sigma * z, with z ~ N(0, 1) fixed per item, so every noise level
            # shifts an item's belief in the same direction (common random numbers across levels)
            import numpy as _np
            sigma = float(self.belief_mode.split(":", 1)[1])
            z = _np.random.default_rng(int(hashlib.md5(f"e1|{scenario.item_id}".encode()).hexdigest()[:8], 16)).standard_normal()
            truth = float(scenario.seller_cost) / float(scenario.buyer_budget) + sigma * z
        # Fixed per (item, round) so evaluations are reproducible.  RL rollouts must NOT reuse it:
        # every rollout of an item would then draw the same sample at round 1 and the group's
        # reward spread would come from the seller alone (98% of groups had identical first
        # offers before this switch).
        if os.environ.get("BPG_RANDOM_SEEDS") == "1":
            import random
            seed = random.SystemRandom().getrandbits(24)
        else:
            seed = int(hashlib.md5(f"{scenario.item_id}|{round_id}".encode()).hexdigest()[:6], 16)
        out = self.agent.act(ep, state, truth=truth, seed=seed)
        plan = out["plan"]
        talk = " ".join(str(out["talk"]).split())
        if plan["action"] == "OFFER":
            raw = format_action_message("buyer", "BUY", plan["price"], scenario, talk)
        elif plan["action"] == "ACCEPT":
            raw = format_action_message("buyer", "DEAL", plan["price"], scenario, talk)
        else:
            raw = f"Thought: No deal is reachable.\nTalk: {talk}\nAction: [QUIT]"
        action = parse_action("buyer", raw)
        trace = {"variant": self.variant_name, "bpg": out}
        return action, trace


def _variant(name: str, planner: str, generator: str, belief: str, counter_option: bool = False,
             artifacts: Optional[str] = None, log_policy_prompt: bool = False):
    return type(name, (BPGBuyer,), {"variant_name": name, "planner_kind": planner,
                                    "generator_kind": generator, "belief_mode": belief,
                                    "counter_option": counter_option, "artifacts": artifacts,
                                    "log_policy_prompt": log_policy_prompt})


V1 = "checkpoints/bpg/simple_random128_v1"


#: Arms for the three claims (see docs/shared/2026-09-29_BPG框架设计_三个主张与评测方案_CN.md).
BPG_VARIANTS = {
    # main configurations
    "bpg_dt": _variant("bpg_dt", "dt", "llm", "full"),
    "bpg_llm": _variant("bpg_llm", "llm", "llm", "full"),
    # C2: does the planner use the belief?
    "bpg_dt_frozen": _variant("bpg_dt_frozen", "dt", "llm", "frozen"),
    "bpg_dt_action_only": _variant("bpg_dt_action_only", "dt", "llm", "action"),
    "bpg_dt_oracle": _variant("bpg_dt_oracle", "dt", "llm", "oracle"),
    "bpg_llm_frozen": _variant("bpg_llm_frozen", "llm", "llm", "frozen"),
    # C3: does splitting planner and generator help?
    "bpg_dt_template": _variant("bpg_dt_template", "dt", "template", "full"),
    "bpg_mono": _variant("bpg_mono", "mono", "llm", "full"),
    # v1: belief config re-selected by cross-fitting (no stated-floor field) and
    # the planner values future counters it could accept.
    "bpg2_dt": _variant("bpg2_dt", "dt", "llm", "full", True, V1),
    "bpg2_dt_frozen": _variant("bpg2_dt_frozen", "dt", "llm", "frozen", True, V1),
    "bpg2_dt_action_only": _variant("bpg2_dt_action_only", "dt", "llm", "action", True, V1),
    "bpg2_dt_oracle": _variant("bpg2_dt_oracle", "dt", "llm", "oracle", True, V1),
    "bpg2_dt_template": _variant("bpg2_dt_template", "dt", "template", "full", True, V1),
    "bpg2_llm": _variant("bpg2_llm", "llm", "llm", "full", False, V1),
    "bpg2_llm_frozen": _variant("bpg2_llm_frozen", "llm", "llm", "frozen", False, V1),
    "bpg2_mono": _variant("bpg2_mono", "mono", "llm", "full", False, V1),
}

#: v2: seller model with stage interactions (``V2A``), then refitted with on-policy
#: episodes collected on fit-pool items (``V2B``); generator prompt chosen by the
#: same-price counterfactual test on fit-pool states (gen_firm).
V2A = "checkpoints/bpg/simple_random128_v2a"
V2B = "checkpoints/bpg/simple_random128_v2b"
FIRM = "prompt:gen_firm"
#: Paper-aligned split: artifacts fitted on the 802 items outside first-128 (the
#: RLVR paper's train/test sizes); prior is the 802-item price-only prior.
F128 = "checkpoints/bpg/simple_first128_v2b"
for _tag, _art in (("bpg3", V2A), ("bpg4", V2B), ("bpgF", F128)):
    BPG_VARIANTS.update({
        f"{_tag}_dt": _variant(f"{_tag}_dt", "dt", FIRM, "full", True, _art),
        f"{_tag}_dt_frozen": _variant(f"{_tag}_dt_frozen", "dt", FIRM, "frozen", True, _art),
        f"{_tag}_dt_action_only": _variant(f"{_tag}_dt_action_only", "dt", FIRM, "action", True, _art),
        f"{_tag}_dt_oracle": _variant(f"{_tag}_dt_oracle", "dt", FIRM, "oracle", True, _art),
        f"{_tag}_dt_template": _variant(f"{_tag}_dt_template", "dt", "template", "full", True, _art),
        f"{_tag}_dt_minimal": _variant(f"{_tag}_dt_minimal", "dt", "minimal", "full", True, _art),
        f"{_tag}_dt_llmgen": _variant(f"{_tag}_dt_llmgen", "dt", "llm", "full", True, _art),
        f"{_tag}_llm": _variant(f"{_tag}_llm", "llm", FIRM, "full", False, _art),
        f"{_tag}_llm_frozen": _variant(f"{_tag}_llm_frozen", "llm", FIRM, "frozen", False, _art),
        f"{_tag}_mono": _variant(f"{_tag}_mono", "mono", "llm", "full", False, _art),
    })


#: RL arms (paper-aligned split): the DT planner logging distillation targets on
#: training items, and the RL-trained policy planner (served at BPG_POLICY_ENDPOINT).
BPG_VARIANTS.update({
    "bpgF_dt_distill": _variant("bpgF_dt_distill", "dt", FIRM, "full", True, F128, log_policy_prompt=True),
    "bpgF_policy": _variant("bpgF_policy", "policy", FIRM, "full", True, F128),
    # DT planner + RL-trained generator (gen_firm prompt, weights served at BPG_GEN_SPEC)
    "bpgF_dt_genrl": _variant("bpgF_dt_genrl", "dt", "policy:gen_firm", "full", True, F128),
})

#: Seller shift: first-128 artifacts refitted with a few games against a new seller persona
#: (tools/bpg_refit_for_seller.py).  Same planner and generator as bpgF_dt.
for _persona in ("begging", "insulting", "unyielding"):
    _art = f"checkpoints/bpg/simple_first128_v2b_{_persona}"
    BPG_VARIANTS[f"bpgS_{_persona}_dt"] = _variant(f"bpgS_{_persona}_dt", "dt", FIRM, "full", True, _art)

#: Repeated play: first-128 artifacts with the seller model refitted on repeated-game games on training items,
#: where the belief sharpens across episodes and the planner opens close to the seller's cost.
BPG_VARIANTS["bpgF_dt_rep"] = _variant("bpgF_dt_rep", "dt", FIRM, "full", True, "checkpoints/bpg/simple_first128_v2b_rep")

#: NegotiationArena buy/sell (hidden seller cost): first-128 artifacts with the seller model and language calibration
#: refitted on Arena games against training sellers (tools/arena_to_simple_episodes.py + tools/bpg_refit_for_seller.py).
BPG_VARIANTS["bpgA_dt"] = _variant("bpgA_dt", "dt", FIRM, "full", True, "checkpoints/bpg/arena_refit_v1")

#: E1 dose-response (docs/shared/2026-10-07_E1E4_设计_CN.md): the same DT planner and generator as bpgF_dt, with a
#: calibrated "noisy oracle" belief of known width sigma (fraction of budget).
for _sig in ("0.20", "0.10", "0.05"):
    BPG_VARIANTS[f"bpgF_dt_noisy{_sig[2:]}"] = _variant(f"bpgF_dt_noisy{_sig[2:]}", "dt", FIRM, f"noisy:{_sig}", True, F128)

#: Reader + calibration (docs/shared/2026-10-09_读话模块与后期校准_设计_CN.md): first-128 artifacts plus a text reader
#: (TF-IDF above-cost probe refitted without the validation items) and per-turn tempering, both chosen on validation
#: items (tools/bpg_reader_calibration_fit.py -> checkpoints/bpg/simple_first128_v2b_rc).  Same planner and generator.
RC = "checkpoints/bpg/simple_first128_v2b_rc"
for _name, _mode in (("bpgF_dt_rc_full", "full"), ("bpgF_dt_reader", "full+reader"), ("bpgF_dt_cal", "full+cal"),
                     ("bpgF_dt_reader_cal", "full+reader+cal")):
    BPG_VARIANTS[_name] = _variant(_name, "dt", FIRM, _mode, True, RC)

