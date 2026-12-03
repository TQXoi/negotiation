"""Current SimpleEnv registry. Historical registry: past_code/2026-12-03/snapshots/.

Concession/threshold and prompt-method families register through their evaluation
entrypoints. Algorithm implementations are unchanged by the 2026-12-03 curation.
"""
from experiments.model_clients import ModelClient
from .direct_prompt import DirectPromptBuyer
from .cot_prompt import CoTPromptBuyer
from .belief_prompt import BeliefPromptBuyer
from .rlvr_paper_baseline import (RLVRPaperUntrainedBuyer,
    RLVRPaperUntrainedNoValidatorBuyer, DirectPromptNoValidatorBuyer)
from .opponent_simulation import OpponentSimulationBuyer
from .bpg_buyer import BPG_VARIANTS
from .bpg_online_buyer import BPGOnlineBuyer
from .bpg_online_search_buyer import ONLINE_SEARCH_VARIANTS
from .classical_baselines import CLASSICAL_VARIANTS
from .astra_price import ASTRA_VARIANTS

BUYER_CLASSES = {
    "direct_prompt": DirectPromptBuyer,
    "prompt_only": DirectPromptBuyer,
    "cot_prompt": CoTPromptBuyer,
    "belief_prompt": BeliefPromptBuyer,
    "belief_only": BeliefPromptBuyer,
    "direct_prompt_novalidator": DirectPromptNoValidatorBuyer,
    "rlvr_paper_untrained": RLVRPaperUntrainedBuyer,
    "rlvr_paper_untrained_novalidator": RLVRPaperUntrainedNoValidatorBuyer,
    "opponent_simulation": OpponentSimulationBuyer,
}
BUYER_CLASSES.update(BPG_VARIANTS)
BUYER_CLASSES[BPGOnlineBuyer.variant_name] = BPGOnlineBuyer
BUYER_CLASSES.update(ONLINE_SEARCH_VARIANTS)
BUYER_CLASSES.update(CLASSICAL_VARIANTS)
BUYER_CLASSES.update(ASTRA_VARIANTS)

def make_buyer(
    variant: str,
    client: ModelClient,
    max_tokens: int,
    temperature: float,
    top_p: float,
    candidate_offer_k: int = 3,
    planner_client: ModelClient | None = None,
    continuous_planner_params_json: str | None = None,
):
    try:
        cls = BUYER_CLASSES[variant]
    except KeyError as exc:
        raise ValueError(f"Unknown Simple_Env buyer variant: {variant}. Available: {sorted(BUYER_CLASSES)}") from exc
    return cls(
        client=client,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        candidate_offer_k=candidate_offer_k,
        planner_client=planner_client,
        continuous_planner_params_json=continuous_planner_params_json,
    )
