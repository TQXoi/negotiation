"""Make protocol-required payloads part of the decoding schema.

No generated action, price, recipient, or message is repaired. Valid wire
objects map directly to the upstream types; empty sends have no legal branch.
"""
from typing import Literal
from pydantic import BaseModel, Field, RootModel
from magentic_marketplace.marketplace.agents.customer.models import (
    CustomerAction, AssistantTextMessageRequest, AssistantPayMessageRequest,
)
from magentic_marketplace.marketplace.agents.business.models import (
    BusinessAction, ServiceTextMessageRequest, ServiceOrderProposalMessageRequest,
)


class SearchAction(BaseModel):
    action_type: Literal['search_businesses']
    reason: str
    search_query: str = Field(min_length=1)
    search_page: int = Field(ge=1)


class TextPayload(BaseModel):
    text_messages: list[AssistantTextMessageRequest] = Field(min_length=1)
    pay_messages: list[AssistantPayMessageRequest]


class PayPayload(BaseModel):
    text_messages: list[AssistantTextMessageRequest]
    pay_messages: list[AssistantPayMessageRequest] = Field(min_length=1)


class SendTextAction(BaseModel):
    action_type: Literal['send_messages']
    reason: str
    messages: TextPayload


class SendPayAction(BaseModel):
    action_type: Literal['send_messages']
    reason: str
    messages: PayPayload


class CheckAction(BaseModel):
    action_type: Literal['check_messages']
    reason: str


class EndAction(BaseModel):
    action_type: Literal['end_transaction']
    reason: str


class CustomerEnvelope(RootModel[SearchAction | SendTextAction | SendPayAction | CheckAction | EndAction]):
    def to_action(self):
        return CustomerAction.model_validate(self.root.model_dump())


class SellerText(BaseModel):
    action_type: Literal['text']
    text_message: ServiceTextMessageRequest


class SellerOrder(BaseModel):
    action_type: Literal['order_proposal']
    order_proposal_message: ServiceOrderProposalMessageRequest


class BusinessEnvelope(RootModel[SellerText | SellerOrder]):
    def to_action(self):
        return BusinessAction.model_validate(self.root.model_dump())
