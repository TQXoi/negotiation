"""Validated public-language evidence; never changes formal offer legality."""
import math
import re
from .core import json_object

NUMBER=re.compile(r'(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|\.\d)')
ROLES={'verbal_counter_ask','floor_claim','buyer_offer_echo','reference_price','none'}
STANCES={'conceding','firm','hostile'}
HOSTILE=re.compile(r'\b(?:ridiculous|insult|insulting|joke|pathetic|laughing|charity|dignity|pity|waste of time|get out|get lost|audacity|absurd|offensive)\b',re.I)
CONCEDING=re.compile(r'\b(?:meet you|work with you|fair enough|reasonable|deal closer|come down|flexible|meet halfway)\b',re.I)


def price_tokens(text):
    # A percentage is a number in Talk, but not a dollar-denominated counter-ask.
    return [m for m in NUMBER.finditer(text) if not re.match(r'\s*(?:%|percent\b)',text[m.end():],re.I)]


def should_read(talk):
    return bool(NUMBER.search(talk) or HOSTILE.search(talk) or CONCEDING.search(talk)
                or re.search(r'\b(?:firm|final|lowest|take|cannot|can.t|won.t|refuse)\b',talk,re.I))


def validate_reading(data,talk,previous,reference):
    result=dict(mentioned_price=None,price_role='none',quote='',stance='firm',usable=False,stance_usable=False)
    if not isinstance(data,dict):return dict(result,error='reader_schema')
    role=data.get('price_role');price=data.get('mentioned_price');quote=data.get('quote','');stance=data.get('stance')
    if role not in ROLES or stance not in STANCES or not isinstance(quote,str) or not quote or quote not in talk:
        return dict(result,error='unverified_quote_or_schema')
    result.update(quote=quote,stance=stance,price_role=role)
    if role=='none':
        result['stance_usable']=True;return result
    if type(price) not in (int,float) or not math.isfinite(price) or price<=0:
        return dict(result,error='invalid_price')
    # Exact numeral token must occur inside the exact cited public substring.
    tokens=[m.group() for m in price_tokens(quote)]
    public_numbers=[float(m.group().replace(',','')) for m in price_tokens(talk)]
    if price not in public_numbers or not any(float(t.replace(',',''))==price for t in tokens):return dict(result,error='unverified_price')
    result['mentioned_price']=price
    if previous is not None and abs(price-previous)<.005:
        result['price_role']='buyer_offer_echo';result['stance_usable']=True;return result
    if role in ('buyer_offer_echo','reference_price'):
        result['stance_usable']=True;return result
    if role=='verbal_counter_ask' and not ((previous is None or price>previous) and price<=1.5*reference):
        return dict(result,error='implausible_ask')
    # Extreme floor claims carry no evidence either.
    if role=='floor_claim' and price>1.5*reference:return dict(result,error='implausible_floor_claim')
    result['usable']=result['stance_usable']=role in ('verbal_counter_ask','floor_claim');return result


def regex_read(talk,previous,reference):
    # Validate stance separately from prices; numbers are not a prerequisite.
    hostile=HOSTILE.search(talk);conceding=CONCEDING.search(talk)
    stance='hostile' if hostile else 'conceding' if conceding else 'firm'
    match=hostile or conceding
    stance_quote=match.group() if match else talk[:160]
    candidates=[]
    for match in price_tokens(talk):
        price=float(match.group().replace(',',''));start=max(0,match.start()-100)
        # Clause-local cues prevent "your offer $30, I can do $70" mixing roles.
        prefix=re.split(r'[.!?;,:—–]|--|\bbut\b',talk[start:match.start()],flags=re.I)[-1].lower()
        role='none'
        if re.search(r'\b(?:your offer|you offered|you.re offering|your bid)\b',prefix):role='buyer_offer_echo'
        elif re.search(r'\b(?:how about|can do|take|asking|ask is|offer you|sell for|let it go for|price is|price of|want|get it for|come down to|let.?s meet at|meet at|aim for|i.?ll accept|will accept|settle for|meet me at)\b',prefix):role='verbal_counter_ask'
        elif re.search(r'\b(?:cost|floor|minimum|lowest|bottom line|less than|below)\b',prefix):role='floor_claim'
        elif re.search(r'\b(?:list|retail|original|reference)\b',prefix):role='reference_price'
        # The quote must also include the stance cue, wherever it occurs.
        data=dict(mentioned_price=price,price_role=role,quote=talk,stance=stance)
        candidates.append(validate_reading(data,talk,previous,reference))
    for role in ('verbal_counter_ask','floor_claim','buyer_offer_echo','reference_price'):
        found=[v for v in candidates if v['price_role']==role and not v.get('error')]
        if found:
            result=found[-1]
            if not result.get('stance_usable') and stance_quote:
                result=dict(result,stance_usable=True,stance_quote=stance_quote)
            return result
    return validate_reading(dict(mentioned_price=None,price_role='none',quote=stance_quote,stance=stance),talk,previous,reference)


def read(talk,previous,reference,mode,client=None):
    if mode=='regex':return regex_read(talk,previous,reference)
    if mode!='slm' or not should_read(talk):return dict(usable=False,price_role='none',skipped=True)
    try:
        raw=client.ask('verbal_read',dict(talk=talk,previous_buyer_offer=previous,reference_price=reference),temperature=0.,max_tokens=4000)
        return validate_reading(json_object(raw),talk,previous,reference)
    except (ValueError,TypeError,KeyError) as exc:
        return dict(usable=False,price_role='none',error=str(exc))
