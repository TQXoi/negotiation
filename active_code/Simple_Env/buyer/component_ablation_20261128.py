"""Register new component interventions without changing old variant behaviour."""
from framework.bpg.component_ablation_20261128 import ARMS, ComponentAblationAgent
from framework.bpg.generator import LLMGenerator, TemplateGenerator
from Simple_Env.buyer.bpg_buyer import BPGBuyer, FIRM
from Simple_Env.buyer.bpg_concession_20261124 import _cost_quantiles
from Simple_Env.buyer.bpg_threshold_20261123 import _runner


class ComponentBuyer(BPGBuyer):
    def __init__(self, client=None, **kwargs):
        self.variant=self.variant_name
        runner=_runner()
        cq=_cost_quantiles() if ARMS[self.variant].prior else {}
        generator=(LLMGenerator.from_prompt_name(runner,FIRM.split(':',1)[1])
                   if ARMS[self.variant].llm_generator else TemplateGenerator())
        self.agent=ComponentAblationAgent(generator,
                                          cq,self.variant,runner=runner)
        self._episode_seed=0


def register(buyer_classes=None):
    if buyer_classes is None:
        from Simple_Env.buyer.factory import BUYER_CLASSES
        buyer_classes=BUYER_CLASSES
    buyer_classes.update({name:type(name,(ComponentBuyer,),{'variant_name':name}) for name in ARMS})
    return buyer_classes
