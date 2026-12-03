import hashlib
from dataclasses import asdict
import numpy as np

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import format_action_message, parse_action
from framework.bpg.planner import Plan, enforce
from framework.bpg.generator import LLMGenerator
from framework.bpg_online import TracedClientRunner
from framework.bpg_online_search import ConsistentOnlinePlanner, schedules, forecast_prompt, parse_forecast
from Simple_Env.buyer.bpg_online_buyer import BPGOnlineBuyer, public_state


class ConsistentOnlineBuyer(BPGOnlineBuyer):
    variant_name = 'bpg_online_consistent'
    planner_class = ConsistentOnlinePlanner


class ScheduleOnlineBuyer:
    variant_name = 'bpg_online_schedules'
    fixed_og = False

    def __init__(self, client, max_tokens=4000, temperature=.7, top_p=1., **kwargs):
        self.client, self.max_tokens = client, max_tokens
        self.temperature, self.top_p, self.variant = temperature, top_p, self.variant_name

    def act(self, *, scenario, history, round_id, max_turns):
        state = public_state(scenario, history, round_id, max_turns)
        runner = TracedClientRunner(self.client, self.top_p)
        seed = int(hashlib.sha256(f'{scenario.item_id}|{round_id}'.encode()).hexdigest()[:7],16)
        paths = np.asarray(schedules(state))
        errors=[]; forecast=None; values=None
        if self.fixed_og:
            best=0
        else:
            prompt=forecast_prompt(state,paths.tolist())
            for attempt in range(2):
                raw=runner.one(prompt,max_tokens=self.max_tokens,temperature=0.,seed=seed+attempt)
                try:
                    forecast=parse_forecast(raw,paths.shape);break
                except (ValueError,KeyError,TypeError) as exc:
                    errors.append(str(exc))
                    if attempt==1:raise ValueError(f'Forecast invalid: {exc}; calls={runner.calls!r}') from exc
                    prompt=forecast_prompt(state,paths.tolist())+'\nPrevious invalid response:\n'+raw+'\nSchema error: '+str(exc)+'\nReturn corrected complete JSON.'
            values=np.sum(forecast*(1-paths/state.budget),axis=1)
            best=int(np.argmax(values))
        price=float(paths[best,0]);action='OFFER'
        ask=state.seller_counter
        # Immediate acceptance is certain if the ask is within budget. For the
        # forecast arm compare its known savings with every predicted plan.
        if ask is not None and ask<=state.budget and (
            ask<=price or (self.fixed_og and round_id==max_turns) or
            (not self.fixed_og and 1-ask/state.budget>=float(values[best]))):
            action,price='ACCEPT',ask
        plan=enforce(Plan(action,price,diagnostics={'paths':paths.tolist(),'chosen':best,
            'values':values.tolist() if values is not None else None}),state)
        gen=LLMGenerator(runner,temperature=self.temperature).generate(plan,state,state.seller_counters,seed)
        message=format_action_message('buyer','BUY' if plan.action=='OFFER' else 'DEAL',plan.price,scenario,' '.join(gen.talk.split()))
        return parse_action('buyer',message),{'variant':self.variant,'bpg':{
            'offline_artifacts':[],'public_state':asdict(state),'plan':plan.to_dict(),
            'forecast':forecast.tolist() if forecast is not None else None,
            'prediction_validation_errors':errors,'generator':asdict(gen),'calls':runner.calls}}


class OGSharedBuyer(ScheduleOnlineBuyer):
    variant_name='og_shared_narrator'
    fixed_og=True


ONLINE_SEARCH_VARIANTS={x.variant_name:x for x in (ConsistentOnlineBuyer,ScheduleOnlineBuyer,OGSharedBuyer)}
