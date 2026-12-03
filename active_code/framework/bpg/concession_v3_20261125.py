"""Concession controller v3 arms Z3 / F3 (2026-11-25): v2 rules + v3 walk model + early accept (M2a-M2c).

Design doc §12.  Z3 is hand-set (no fitting: flat prior, ``HANDSET_V3`` walk model).  F3 = F's public-data prior
(checkpoints/bpg/concession_F_20261124) + the v3 walk model fitted on training-item public dialogue
(checkpoints/bpg/walk_v3_20261125) + controller searched on the public-data simulator
(tools/fit_public_v3_20261125.py -> checkpoints/bpg/concession_F3_20261125).

M2c (concede faster while below the cost estimate) is not a separate rule: with the v3 walk model the excess walk
signal and the walk cap already grow when the offer is below the strong model's cost estimate.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .concession_controller_20261124 import ControllerParams
from .threshold_seller_20261123 import ThetaGrid, ThresholdParams
from .walk_hazard_v3_20261125 import HANDSET_V3, BeliefFactoryV3, WalkHazardV3

V2_RULES = dict(language_mode="change", hazard_mode="excess", min_step=0.01)
EARLY = dict(accept_early_from=3, accept_horizon=1, accept_q=0.5)
Z3_PARAMS = ControllerParams(k_open=0.4, w_h=10.0, h_ref=0.03, walk_cap_tol=0.03, **V2_RULES, **EARLY)


def z3_belief_factory(cost_q: Dict[str, Tuple[float, float, float]]) -> BeliefFactoryV3:
    return BeliefFactoryV3(HANDSET_V3, ThresholdParams(), cost_q, logprior=None)


def save_f3(out: Path, params: ThresholdParams, logpi: np.ndarray, hazard: WalkHazardV3, controller: ControllerParams,
            meta: Dict) -> None:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "theta_logprior.npy", logpi.astype(np.float32))
    hazard.save(out / "walk_hazard_v3.json")
    (out / "fit.json").write_text(json.dumps({"s": params.s, "rho": params.rho, "controller": controller.to_dict(),
                                              "meta": meta}, indent=1, ensure_ascii=False))


def load_f3(out: Path):
    out = Path(out)
    d = json.loads((out / "fit.json").read_text())
    params = ThresholdParams(s=d["s"], rho=d["rho"])
    return (params, np.load(out / "theta_logprior.npy").astype(np.float64), WalkHazardV3.load(out / "walk_hazard_v3.json"),
            ControllerParams(**d["controller"]), d["meta"])


def f3_belief_factory(ckpt: Path, cost_q) -> Tuple[BeliefFactoryV3, ControllerParams]:
    params, logpi, hazard, ctrl, _ = load_f3(ckpt)
    return BeliefFactoryV3(hazard, params, cost_q, logprior=logpi), ctrl
