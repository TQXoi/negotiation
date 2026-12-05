"""Simple_Env buyers for the concession-skeleton BPG (2026-11-24).

Design: docs/shared/2026-11-24_BPG让步骨架新结构与两基线_设计_CN.md; code framework/bpg/concession_controller_20261124.py.

  bpgCZ  zero-fit: hand-set controller, flat belief over the seller's expected-price curve, no walk model, no
         offer floors from logs.  Uses only the item's public information, the strong model's cost estimate
         (it only states cost) and our own LLM's reading of the seller's public messages.
  bpgCF  full-fit from public dialogue + final outcomes only (no cost labels, no seller Thought):
         checkpoints/bpg/concession_F_20261124/ written by tools/fit_public_20261124.py.

  bpgCZ2 / bpgCF2  v2 (2026-11-25, M1-M4: language as change, hand-set rising walk risk for Z / excess walk signal
         and walk cap, opening 0.4 x cost for Z, minimum step 0.01 B).  Z2 is hand-set (tools/fit_public_v2_20261125.py
         Z2_PARAMS); F2 re-searches only the controller on F's public-data simulator:
         checkpoints/bpg/concession_F2_20261125/.

  bpgCZ3 / bpgCF3  v3 (2026-11-25, M2a-M2c): v2 + walk model on round / no-move / offer vs the strong model's cost
         estimate + early accept when the walk risk makes accepting the standing ask better than continuing.
         framework/bpg/concession_v3_20261125.py; F3 checkpoint checkpoints/bpg/concession_F3_20261125/.

Generator: the same LLM generator as the other BPG arms (prompt "gen_firm").  ``register`` adds the variants at
run time (tools/simple_threshold_eval_20261123.py); no existing file is modified.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from framework.bpg.concession_controller_20261124 import ConcessionAgent, ControllerParams
from framework.bpg.generator import LLMGenerator
from Simple_Env.buyer.bpg_buyer import FIRM, BPGBuyer
from Simple_Env.buyer.bpg_threshold_20261123 import ANON_PRIOR, _runner

ROOT = Path(__file__).resolve().parents[2]
F_CKPT = ROOT / "checkpoints/bpg/concession_F_20261124"


def _cost_quantiles():
    from framework.bpg.ladder_20261123 import LLMQuantilePrior
    if not ANON_PRIOR.exists():
        raise FileNotFoundError(f"{ANON_PRIOR} (strong-model cost estimates) is needed")
    return LLMQuantilePrior(ANON_PRIOR).q


class ConcessionZeroFitBuyer(BPGBuyer):
    variant_name = "bpgCZ"

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_):
        from framework.bpg.public_fit_20261124 import flat_belief
        self.variant = self.variant_name
        runner = _runner()
        gen = LLMGenerator.from_prompt_name(runner, FIRM.split(":", 1)[1])
        self.agent = ConcessionAgent(gen, flat_belief, _cost_quantiles(), ControllerParams(), runner=runner,
                                     name="concession_zero_fit")
        self._episode_seed = 0


class ConcessionPublicFitBuyer(BPGBuyer):
    variant_name = "bpgCF"

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_):
        from framework.bpg.public_fit_20261124 import PublicFit
        if not (F_CKPT / "fit.json").exists():
            raise FileNotFoundError(f"{F_CKPT} missing: run tools/fit_public_20261124.py first")
        self.variant = self.variant_name
        fit = PublicFit.load(F_CKPT)
        runner = _runner()
        gen = LLMGenerator.from_prompt_name(runner, FIRM.split(":", 1)[1])
        self.agent = ConcessionAgent(gen, fit.belief, _cost_quantiles(), fit.controller, runner=runner,
                                     name="concession_public_fit")
        self._episode_seed = 0


F2_CKPT = ROOT / "checkpoints/bpg/concession_F2_20261125"


class ConcessionZeroFitV2Buyer(BPGBuyer):
    variant_name = "bpgCZ2"

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_):
        import sys
        sys.path.insert(0, str(ROOT / "tools"))
        from fit_public_v2_20261125 import Z2_PARAMS
        from framework.bpg.public_fit_20261124 import flat_walk_belief
        self.variant = self.variant_name
        runner = _runner()
        gen = LLMGenerator.from_prompt_name(runner, FIRM.split(":", 1)[1])
        self.agent = ConcessionAgent(gen, flat_walk_belief, _cost_quantiles(), Z2_PARAMS, runner=runner,
                                     name="concession_zero_fit_v2")
        self._episode_seed = 0


class ConcessionPublicFitV2Buyer(BPGBuyer):
    variant_name = "bpgCF2"

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_):
        from framework.bpg.public_fit_20261124 import PublicFit
        if not (F2_CKPT / "fit.json").exists():
            raise FileNotFoundError(f"{F2_CKPT} missing: run tools/fit_public_v2_20261125.py first")
        self.variant = self.variant_name
        fit = PublicFit.load(F2_CKPT)
        runner = _runner()
        gen = LLMGenerator.from_prompt_name(runner, FIRM.split(":", 1)[1])
        self.agent = ConcessionAgent(gen, fit.belief, _cost_quantiles(), fit.controller, runner=runner,
                                     name="concession_public_fit_v2")
        self._episode_seed = 0


F3_CKPT = ROOT / "checkpoints/bpg/concession_F3_20261125"


class ConcessionZeroFitV3Buyer(BPGBuyer):
    variant_name = "bpgCZ3"

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_):
        from framework.bpg.concession_v3_20261125 import Z3_PARAMS, z3_belief_factory
        self.variant = self.variant_name
        runner = _runner()
        gen = LLMGenerator.from_prompt_name(runner, FIRM.split(":", 1)[1])
        cq = _cost_quantiles()
        self.agent = ConcessionAgent(gen, z3_belief_factory(cq), cq, Z3_PARAMS, runner=runner,
                                     name="concession_zero_fit_v3")
        self._episode_seed = 0


class ConcessionPublicFitV3Buyer(BPGBuyer):
    variant_name = "bpgCF3"

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_):
        from framework.bpg.concession_v3_20261125 import f3_belief_factory
        if not (F3_CKPT / "fit.json").exists():
            raise FileNotFoundError(f"{F3_CKPT} missing: run tools/fit_public_v3_20261125.py first")
        self.variant = self.variant_name
        runner = _runner()
        gen = LLMGenerator.from_prompt_name(runner, FIRM.split(":", 1)[1])
        cq = _cost_quantiles()
        factory, ctrl = f3_belief_factory(F3_CKPT, cq)
        self.agent = ConcessionAgent(gen, factory, cq, ctrl, runner=runner, name="concession_public_fit_v3")
        self._episode_seed = 0


CONCESSION_VARIANTS = {c.variant_name: c for c in (ConcessionZeroFitBuyer, ConcessionPublicFitBuyer,
                                                   ConcessionZeroFitV2Buyer, ConcessionPublicFitV2Buyer,
                                                   ConcessionZeroFitV3Buyer, ConcessionPublicFitV3Buyer)}


def register(buyer_classes: Optional[dict] = None) -> dict:
    if buyer_classes is None:
        from Simple_Env.buyer import factory
        buyer_classes = factory.BUYER_CLASSES
    buyer_classes.update(CONCESSION_VARIANTS)
    return buyer_classes
