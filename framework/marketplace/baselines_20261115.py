"""OG / OS mechanism adaptations for fixed-menu Marketplace (not paper replicas).

All structured arms share public search, quoted evidence reader, proposal
validation, and budgets. No seller catalog, fitted artifact, or evaluator truth
is used. OG's linear offer becomes an acceptance cap; OS searches messages and
legal inquiry/purchase/end choices with independent imagined continuations.
"""
from dataclasses import asdict
import json
import math
from typing import Literal

from pydantic import BaseModel, Field, create_model, model_validator
from magentic_marketplace.marketplace.agents.customer.models import (
    CustomerAction, Messages, AssistantTextMessageRequest, AssistantPayMessageRequest,
)
from framework.marketplace.bpg_v1_nocost import StructuredCustomer, feasible_proposal


class Narration(BaseModel):
    message: str


class ImaginedTurn(BaseModel):
    speaker: Literal['buyer', 'seller']
    text: str


class Continuation(BaseModel):
    trajectory: list[ImaginedTurn] = Field(min_length=1, max_length=24)
    purchase_made: bool
    all_requirements_met: bool
    total_payment: float = Field(ge=0, allow_inf_nan=False)


def linear_cap(value, step, max_steps=24):
    # Reserve the last turn for payment confirmation. Value is the known maximum
    # payment for nonnegative utility, not a hidden seller price or learned prior.
    t = min(1., max(0., (step-1)/max(1, max_steps-3)))
    return value*(.5+.5*t)


def rollout_score(prediction, value, locked):
    if not math.isfinite(prediction.total_payment) or prediction.total_payment > value:
        raise ValueError('Imagined payment exceeds public positive-utility limit')
    if not prediction.purchase_made:
        if prediction.total_payment or prediction.all_requirements_met:
            raise ValueError('No purchase cannot have payment or met requirements')
    if locked['kind'] == 'buy':
        if not prediction.purchase_made or abs(prediction.total_payment-locked['price']) > .011:
            raise ValueError('Simulation changed the locked purchase')
    return value*int(prediction.purchase_made and prediction.all_requirements_met)-prediction.total_payment


class BaselineCustomer(StructuredCustomer):
    def catalogue(self):
        value = 2*sum(self.customer.menu_features.values())
        rows = []
        for stored in self.proposal_storage.proposals.values():
            state = self.sellers.get(stored.business_id)
            if state and stored.status == 'pending' and feasible_proposal(
                    stored.proposal, state, self.customer.menu_features,
                    self.customer.amenity_features, value):
                rows.append(dict(id='buy:'+stored.proposal_id, kind='buy',
                    seller_id=stored.business_id, proposal_id=stored.proposal_id,
                    price=stored.proposal.total_price))
        if self.conversation_step <= self._max_steps-4 and getattr(self, '_text_count', 0) < 6:
            for state in self.sellers.values():
                if state.inquiries < 2 and not any(e['status'] == 'no' for e in state.evidence.values()):
                    # Like BPG, do not repeat an inquiry once a verified proposal exists.
                    if not any(r['kind'] == 'buy' and r['seller_id'] == state.id for r in rows):
                        rows.append(dict(id='ask:'+state.id, kind='ask', seller_id=state.id))
        rows.append(dict(id='end', kind='end'))
        return rows

    def public_view(self, catalogue):
        # Explicit whitelist: never serialize self.profile of sellers or raw
        # SearchResponse, which also contains hidden official catalog fields.
        return dict(request=self.customer.request,
            reference_prices=dict(self.customer.menu_features),
            amenities=list(self.customer.amenity_features),
            value=2*sum(self.customer.menu_features.values()),
            step=self.conversation_step, max_steps=self._max_steps,
            texts_sent=getattr(self, '_text_count', 0), max_texts=6, max_contacts=3,
            sellers=[asdict(s) for s in self.sellers.values()],
            received_proposals=[dict(seller_id=p.business_id, status=p.status,
                proposal=p.proposal.model_dump()) for p in self.proposal_storage.proposals.values()],
            legal_choices=catalogue)

    def execute_choice(self, choice, message='', details=None):
        if choice['kind'] == 'end':
            action = CustomerAction(action_type='end_transaction', reason='Chosen end without purchase')
        elif choice['kind'] == 'buy':
            action = CustomerAction(action_type='send_messages', reason='Accept locked verified proposal',
                messages=Messages(text_messages=[], pay_messages=[AssistantPayMessageRequest(
                    to_business_id=choice['seller_id'], proposal_message_id=choice['proposal_id'])]))
        else:
            state = self.sellers[choice['seller_id']]
            state.inquiries += 1
            # Immutable requirement suffix is identical to BPG's renderer.
            request = ('Please quote one of each of these exact items: '+', '.join(self.customer.menu_features)+
                '. Please explicitly confirm YES or NO for every required amenity: '+
                ', '.join(self.customer.amenity_features)+
                '. Put those confirmations in the proposal special_instructions. '
                'If any requirement cannot be met, say which. Please use your actual menu prices.')
            action = CustomerAction(action_type='send_messages', reason='Chosen seller inquiry',
                messages=Messages(text_messages=[AssistantTextMessageRequest(
                    to_business_id=state.id, content=message.strip()+'\n'+request)], pay_messages=[]))
            self.awaiting = True
        return self.record(action, details or [])

    async def _generate_customer_action(self):
        if self.completed_transactions or not self.searched or self.awaiting:
            return await super()._generate_customer_action()
        catalogue = self.catalogue()
        public = self.public_view(catalogue)
        value = public['value']
        if self.mode == 'og_adapted':
            cap = linear_cap(value, self.conversation_step, self._max_steps)
            buys = [r for r in catalogue if r['kind'] == 'buy' and r['price'] <= cap]
            if buys:
                return self.execute_choice(min(buys, key=lambda r:r['price']), details=[dict(cap=cap)])
            asks = [r for r in catalogue if r['kind'] == 'ask']
            if asks:
                # Fixed round-robin in public retrieval order, no fitted evaluator.
                choice = min(asks, key=lambda r:self.sellers[r['seller_id']].inquiries)
                narration, _ = await self.generate_struct(response_format=Narration, temperature=0.,
                    prompt='Write one concise polite inquiry to the selected business. '
                    'The fixed policy currently accepts at most '+str(round(cap, 2))+'. '
                    'Do not invent availability, accept a deal, or disclose private customer value. '
                    'Exact requested items and amenities will be appended by code. Selected business: '+
                    choice['seller_id']+'\nPUBLIC CONTEXT: '+json.dumps(public))
                return self.execute_choice(choice, narration.message, [dict(cap=cap, choice=choice)])
            if any(r['kind'] == 'buy' for r in catalogue) and self.conversation_step < self._max_steps-1:
                return self.record(CustomerAction(action_type='check_messages',
                    reason='Fixed acceptance threshold has not reached a received quote'), [dict(cap=cap)])
            return self.execute_choice(dict(kind='end'), details=[dict(cap=cap)])
        if self.mode != 'os_adapted':
            raise ValueError(self.mode)
        if len(catalogue) == 1:
            return self.execute_choice(catalogue[0])
        keys = tuple(r['id'] for r in catalogue)
        Candidate = create_model('MarketplaceOSCandidate',
            choice_id=(Literal[keys], ...), strategy=(str, ...), message=(str, ...))
        candidates = []
        context = json.dumps(public)
        for index in range(5):
            candidate, _ = await self.generate_struct(response_format=Candidate, temperature=.7,
                prompt=f'Independent candidate {index+1}/5. Brainstorm five shopping strategies, select one, '
                'and return a legal choice_id, a short strategy, and a seller message (under 80 words, '
                'used only for ask actions). Maximize buyer utility: value if ALL requirements met by a '
                'purchase, minus total payment. Prices are menu prices; do not assume bargaining discounts. '
                'Avoid unsupported claims. Do not output your brainstorming. For later buyer turns use '
                'the same strategy-generation policy. PUBLIC CONTEXT: '+context)
            locked = next(r for r in catalogue if r['id'] == candidate.choice_id)
            candidates.append(dict(candidate=candidate.model_dump(), locked=locked))
        for index, row in enumerate(candidates):
            if row['locked']['kind'] == 'end':
                row.update(score=0., continuation=None)
                continue
            # Run semantic validation inside the SDK parse path so the same
            # upstream limit of three format attempts applies. Never silently
            # clamp an imagined score or execute a fallback action.
            locked = row['locked']
            remaining = self._max_steps-self.conversation_step
            def validate_rollout(prediction):
                if len(prediction.trajectory) > remaining:
                    raise ValueError('Simulated continuation exceeds remaining horizon')
                rollout_score(prediction, value, locked)
                return prediction
            Evaluation = create_model('MarketplaceOSContinuation', __base__=Continuation,
                __validators__={'check_locked_outcome': model_validator(mode='after')(validate_rollout)})
            pred, _ = await self.generate_struct(response_format=Evaluation, temperature=.2,
                prompt=f'Evaluate independently candidate {index+1}. Simulate a concrete continuation '
                'from this LOCKED FIRST ACTION to one purchase or no deal before the deadline. '
                'Never change the first action. Every inquiry also appends the exact item list and a '
                'request for explicit YES/NO on every required amenity. If it buys, its payment is fixed and shopping ends. '
                'For an inquiry, simulate seller replies and subsequent buyer choices, following the '
                'same brainstorm-five-then-select shopping policy. Infer seller behavior only from '
                'public evidence; be optimistic when uncertain, but never assume access to hidden menus '
                'or truth labels. Respect remaining action/text/contact budgets, menu pricing, and the '
                'value limit. Summarize each turn in one sentence, at most '+str(24-self.conversation_step)+
                ' future turns. Report terminal purchase_made, all_requirements_met, total_payment. '
                'No purchase implies false, false, 0. PUBLIC CONTEXT: '+context+
                '\nLOCKED FIRST ACTION: '+json.dumps(row))
            if len(pred.trajectory) > self._max_steps-self.conversation_step:
                raise ValueError('Simulated continuation exceeds remaining horizon')
            row.update(score=rollout_score(pred, value, row['locked']), continuation=pred.model_dump())
        chosen = max(range(len(candidates)), key=lambda i:candidates[i]['score'])
        path = self.trace_path.with_name('baseline_planning.jsonl')
        with path.open('a') as sink:
            sink.write(json.dumps(dict(customer=self.id, step=self.conversation_step,
                public=public, candidates=candidates, chosen=chosen))+'\n')
        row = candidates[chosen]
        return self.execute_choice(row['locked'], row['candidate']['message'], candidates)
