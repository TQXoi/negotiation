"""The BPG buyer: belief -> planner -> generator, environment-free.

An environment adapter hands the agent an ``Episode`` (public messages only)
and a ``NegotiationState``; the agent returns a locked ``Plan`` and the words to
say.  Arms used by the three claims are configurations of this one class:

* ``belief_mode``: ``full`` (actions + language), ``action`` (no language),
  ``frozen`` (prior only, never updated), ``oracle`` (true r; upper bound).
* ``planner_kind``: ``dt`` (decision-theoretic), ``llm`` (LLM planner),
  ``mono`` (one LLM decides and speaks at once -- the no-split control).
* ``generator_kind``: ``llm`` or ``template``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .belief import BeliefBase, BeliefConfig, FixedBelief, GridBelief, TemperedBelief, gaussian_prior
from .dialogue import Episode
from .evidence import LanguageEvidence, LanguageEvidenceModel, extraction_prompt
from .generator import LLMGenerator, MinimalGenerator, TemplateGenerator
from .llm import LLMRunner
from .planner import DecisionPlanner, LLMPlanner, NegotiationState, Plan, enforce
from .seller_model import GRID, SellerResponseModel

MONO_SUFFIX = """Rules: an OFFER must be at least your previous offer and at most your budget; you may only accept the seller's standing counter; quitting ends with no deal.
Write the buyer's next message yourself: 1 to 3 natural, courteous sentences that respond to the seller and make the seller as willing as possible to agree, never revealing your budget. Then give the action.
Reply in exactly this format:
Talk: <what the buyer says>
Action: <one of: [BUY] $PRICE | [DEAL] $PRICE | [QUIT]>"""

_MONO_ACTION_RE = re.compile(r"\[(BUY|OFFER|DEAL|ACCEPT|QUIT)\]\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)?", re.IGNORECASE)
_MONO_TALK_RE = re.compile(r"Talk\s*:\s*(.*?)(?=^\s*Action\s*:|\Z)", re.IGNORECASE | re.DOTALL | re.MULTILINE)


@dataclass
class BPGComponents:
    seller_model: SellerResponseModel
    language_model: Optional[LanguageEvidenceModel]
    belief_config: BeliefConfig
    prior_mean_sd: Any          # callable(list_price, category) -> (mean, sd)
    runner: LLMRunner
    support_floors: Optional[List[float]] = None
    #: optional text reader (AboveCostProbe) and its likelihood exponent, from <artifacts>/reader.json
    probe: Any = None
    probe_exponent: float = 0.0
    #: optional per-turn tempering {belief kind: {k: beta}}, from <artifacts>/belief_calibration.json
    calibration: Optional[Dict[str, Dict[str, float]]] = None

    @classmethod
    def load(cls, artifacts: str | Path, prior_path: str | Path, runner: LLMRunner) -> "BPGComponents":
        import json

        from framework.reservation_belief import ScenarioCostPrior

        art = Path(artifacts)
        prior = ScenarioCostPrior(prior_path)
        lm_path = art / "language_evidence.json"
        cfg_path = art / "belief_config.json"
        sup_path = art / "offer_support.json"
        probe, probe_exp, calib = None, 0.0, None
        if (art / "reader.json").exists():
            from framework.reservation_belief import AboveCostProbe
            rd = json.loads((art / "reader.json").read_text())
            probe, probe_exp = AboveCostProbe(art / rd["probe"]), float(rd["exponent"])
        if (art / "belief_calibration.json").exists():
            calib = json.loads((art / "belief_calibration.json").read_text())["beta"]
        return cls(
            probe=probe, probe_exponent=probe_exp, calibration=calib,
            support_floors=json.loads(sup_path.read_text())["q05_by_ordinal"] if sup_path.exists() else None,
            seller_model=SellerResponseModel.load(art / "seller_model.pkl"),
            language_model=LanguageEvidenceModel.load(lm_path) if lm_path.exists() else None,
            belief_config=BeliefConfig.from_dict(json.loads(cfg_path.read_text())["config"]) if cfg_path.exists() else BeliefConfig(),
            prior_mean_sd=lambda lp, cat: (prior.mean(lp, cat), prior.residual_sd),
            runner=runner,
        )


class BPGAgent:
    def __init__(self, comps: BPGComponents, planner_kind: str = "dt", generator_kind: str = "llm",
                 belief_mode: str = "full", counter_option: bool = False, log_policy_prompt: bool = False):
        self.log_policy_prompt = log_policy_prompt
        self.log_gen_prompt = False
        self._policy_planner = None
        self.c = comps
        self.planner_kind = planner_kind
        self.belief_mode = belief_mode
        self.dt = DecisionPlanner(comps.seller_model, support_floors=comps.support_floors,
                                  counter_option=counter_option)
        self.llm_planner = LLMPlanner(comps.runner, comps.seller_model)
        if generator_kind == "llm":
            self.generator = LLMGenerator(comps.runner)
        elif generator_kind.startswith("prompt:"):
            self.generator = LLMGenerator.from_prompt_name(comps.runner, generator_kind.split(":", 1)[1])
        elif generator_kind.startswith("policy:"):
            # RL-trained generator served separately (BPG_GEN_SPEC, e.g. openai@http://127.0.0.1:8010/v1:genpol_it3);
            # the prompt template is unchanged, only the weights differ.  Its prompt is logged for training.
            import os
            gen_runner = LLMRunner(os.environ["BPG_GEN_SPEC"],
                                   os.environ.get("BPG_GEN_CACHE", "runs/bpg/gen_rl/gen_cache.jsonl"), workers=8)
            self.generator = LLMGenerator.from_prompt_name(gen_runner, generator_kind.split(":", 1)[1])
            self.log_gen_prompt = True
        elif generator_kind == "minimal":
            self.generator = MinimalGenerator()
        else:
            self.generator = TemplateGenerator()

    # -- belief ------------------------------------------------------------
    def evidence_for(self, ep: Episode) -> List[LanguageEvidence]:
        prompts = [extraction_prompt(r, ep) for r in ep.responses]
        texts = self.c.runner.many(prompts, max_tokens=160) if prompts else []
        return [LanguageEvidence.from_text(t) for t in texts]

    def belief(self, ep: Episode, truth: Optional[float] = None) -> Tuple[BeliefBase, List[str], List[Dict]]:
        mean, sd = self.c.prior_mean_sd(ep.list_price, ep.category)
        prior = gaussian_prior(mean, sd)
        if self.belief_mode == "oracle":
            assert truth is not None, "oracle belief needs the true reservation"
            return FixedBelief(np.exp(-0.5 * ((GRID - truth) / 0.01) ** 2)), [], []
        if self.belief_mode.startswith("noisy:"):
            # E1 dose-response: a calibrated belief of known accuracy.  ``truth`` is already the noisy centre
            # (true r + sigma * z, z fixed per item), and the width is sigma, so the truth ~ N(centre, sigma^2).
            sigma = float(self.belief_mode.split(":", 1)[1])
            return FixedBelief(np.exp(-0.5 * ((GRID - truth) / sigma) ** 2) + 1e-12), [], []
        if self.belief_mode == "frozen":
            return FixedBelief(prior), [], []
        # "full", optionally with "+reader" (text reader as an extra likelihood factor) and "+cal" (per-turn tempering)
        flags = set(self.belief_mode.split("+")[1:])
        base_mode = self.belief_mode.split("+")[0]
        use_language = base_mode == "full" and self.c.language_model is not None
        b = GridBelief(prior, self.c.seller_model, self.c.language_model if use_language else None,
                       config=self.c.belief_config)
        notes: List[str] = []
        evidence = self.evidence_for(ep) if use_language else [None] * len(ep.responses)
        use_reader = "reader" in flags and self.c.probe is not None
        for resp, ev in zip(ep.responses, evidence):
            b.observe(resp, ep, ev, extra_factor=self.reader_factor(resp, ep) if use_reader else None)
            if ev is not None and (ev.offer_assessment != "not_mentioned" or ev.firmness != "neutral"
                                   or ev.stated_floor is not None):
                bits = [f"round {resp.round}: seller"]
                if ev.offer_assessment != "not_mentioned":
                    bits.append(f"called the offer '{ev.offer_assessment}'")
                if ev.firmness != "neutral":
                    bits.append(f"sounded {ev.firmness}")
                if ev.stated_floor is not None:
                    bits.append(f"stated a floor of ${ev.stated_floor:.2f}")
                if ev.quote:
                    bits.append(f'("{ev.quote[:80]}")')
                notes.append(" ".join(bits))
        if "cal" in flags and self.c.calibration:
            betas = self.c.calibration.get("full+reader" if use_reader else "full", {})
            if betas:
                k = min(len(ep.responses), max(int(x) for x in betas))
                beta = float(betas.get(str(k), 1.0))
                return TemperedBelief(b, np.log(np.maximum(prior, 1e-300)), beta), notes, b.ledger
        return b, notes, b.ledger

    def reader_factor(self, resp, ep: Episode) -> Optional[np.ndarray]:
        """Text reader as a likelihood factor: q = P(our offer >= cost | the seller's reply), compared with the
        reader's base rate, raised to the exponent chosen on held-out items."""
        if resp.buyer_offer is None or resp.action == "accept":
            return None
        x = resp.buyer_offer / ep.budget
        ask = resp.price / ep.budget if resp.price is not None else 1.0
        q = self.c.probe.predict(f"Talk: {resp.talk}", resp.round, x, resp.action in ("reject", "walk"), ask)
        q = min(max(q, 1e-3), 1 - 1e-3)
        br = self.c.probe.base_rate
        return self.c.probe_exponent * np.where(GRID <= x, np.log(q / br), np.log((1 - q) / (1 - br)))

    # -- act ---------------------------------------------------------------
    def act(self, ep: Episode, state: NegotiationState, truth: Optional[float] = None,
            seed: int = 0) -> Dict[str, Any]:
        belief, notes, ledger = self.belief(ep, truth)
        seller_prices = [r.price for r in ep.responses if r.price is not None]
        out: Dict[str, Any] = {"belief": belief.summary(), "belief_mode": self.belief_mode,
                               "planner": self.planner_kind, "ledger": ledger[-6:]}
        if self.planner_kind == "mono":
            plan, talk = self._monolithic(belief, state, notes, seed)
            out.update(plan=plan.to_dict(), talk=talk, generator="monolithic")
            return out
        if self.planner_kind == "policy":
            plan, policy_info = self._policy().plan(self.dt, belief, state, seed=seed)
            plan.talking_points = self._talking_points(state, notes)
            out.update(policy_info)
        else:
            plan = self.dt.plan(belief, state) if self.planner_kind == "dt" else self.llm_planner.plan(belief, state, notes)
        if self.planner_kind == "dt":
            plan.talking_points = self._talking_points(state, notes)
        plan = enforce(plan, state)
        if self.planner_kind == "policy" and "explore_z" in out:
            # with exploration, train on the action actually executed (after the legality checks)
            from .rl_planner import action_text
            out["policy_output"] = action_text(plan, state.budget)
        if self.planner_kind == "dt" and self.log_policy_prompt:
            # the same compact state the RL policy sees, with the DT decision as a distillation target
            from .rl_planner import action_text, compact_prompt
            out["policy_prompt"], _ = compact_prompt(self.dt, belief, state)
            out["dt_target"] = action_text(plan, state.budget)
        gen = self.generator.generate(plan, state, seller_prices, seed=seed)
        out.update(plan=plan.to_dict(), talk=gen.talk, generator=gen.source, generator_problems=gen.problems)
        if self.log_gen_prompt and isinstance(self.generator, LLMGenerator):
            out["gen_prompt"] = self.generator.prompt(plan, state)
        return out

    def _policy(self):
        """RL-trained planner served at BPG_POLICY_ENDPOINT (OpenAI chat API)."""
        if self._policy_planner is None:
            import os
            from .rl_planner import PolicyPlanner
            self._policy_planner = PolicyPlanner(
                os.environ.get("BPG_POLICY_ENDPOINT", "http://127.0.0.1:8010/v1/chat/completions"),
                os.environ.get("BPG_POLICY_MODEL", "policy"),
                temperature=float(os.environ.get("BPG_POLICY_TEMPERATURE", "1.0")))
        return self._policy_planner

    @staticmethod
    def _talking_points(state: NegotiationState, notes: List[str]) -> List[str]:
        """Facts from the dialogue the generator may cite; never the budget."""
        points = []
        if len(state.my_offers) >= 2:
            points.append(f"the buyer has already moved from ${state.my_offers[0]:.2f} to ${state.my_offers[-1]:.2f}")
        if len(state.seller_counters) >= 2 and state.seller_counters[-1] >= state.seller_counters[-2]:
            points.append("the seller has not moved on their price")
        if state.round_id >= state.max_turns - 1:
            points.append("time is running out, and the buyer can close immediately")
        return points[:3]

    def _monolithic(self, belief: BeliefBase, state: NegotiationState, notes: List[str],
                    seed: int) -> Tuple[Plan, str]:
        body = self.llm_planner.prompt(belief, state, notes)
        body = body[: body.index("Rules: an OFFER")] + MONO_SUFFIX
        text = self.c.runner.one(body, max_tokens=300, temperature=0.7, seed=seed)
        talk_m = _MONO_TALK_RE.search(text)
        talk = talk_m.group(1).strip() if talk_m else text.split("Action")[0].strip()
        act_m = None
        for m in _MONO_ACTION_RE.finditer(text):
            act_m = m
        if act_m is None:
            plan = Plan("OFFER", None, violations=["unparseable monolithic action"])
        else:
            verb = act_m.group(1).upper()
            price = float(act_m.group(2).replace(",", "")) if act_m.group(2) else None
            plan = Plan({"BUY": "OFFER", "OFFER": "OFFER", "DEAL": "ACCEPT", "ACCEPT": "ACCEPT",
                         "QUIT": "WALK"}[verb], price)
        stated = plan.price
        plan = enforce(plan, state)
        plan.diagnostics["raw"] = text[:600]
        plan.diagnostics["stated_price"] = stated
        return plan, talk or "Let's continue."
