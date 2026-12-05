"""Public-information baselines for paper AgenticPay; no access to oracle/model artifacts.
OS-adapted: independent strategic candidates + independent full dialogue evaluations.
The environment controls thread scheduling; this is not a new market scheduler.
"""
import json, math, re, os
from pathlib import Path

MODES=('direct_safe','bon_eval','os_adapted','linear','boulware','conceder','fixed_cap','og_adapted','meet_ask')
PRICE=re.compile(r'###\s*(?:BUYER_PRICE|SELLER_PRICE)\s*\(\$([\d,]+\.?\d*)\)\s*###')
def evaluation_score(raw,require_trajectory=False):
 obj=json.loads(re.search(r'\{.*\}',raw,re.S).group())
 value=float(obj['predicted_buyer_score'])
 if not math.isfinite(value) or not -15<=value<=100:raise ValueError('predicted_buyer_score must be finite and between -15 and 100')
 if require_trajectory and not obj.get('trajectory'):raise ValueError('trajectory is required')
 return value

def price(text):
 m=PRICE.findall(str(text));return float(m[-1].replace(',','')) if m else None

def public_history(history):
 return [{'role':h.get('role'),'round':h.get('round'),'content':str(h.get('content',''))} for h in history or []]

def public_value(value):
 # Only used inside explicitly buyer-visible context fields, never arbitrary state.
 if isinstance(value,dict):
  return {k:public_value(v) for k,v in value.items() if not re.search(r'min_price|minimum|cost|private|secret|reservation',str(k),re.I)}
 if isinstance(value,(list,tuple)):return [public_value(v) for v in value]
 if value is None or isinstance(value,(str,int,float,bool)):return value
 return value.get_description() if hasattr(value,'get_description') else str(value)

def view(agent,history,state):
 # Intentionally do not serialize arbitrary context/state: they can contain seller minima.
 state=state or {};threads={k:public_history(v) for k,v in state.items() if 'conversation_history' in k and isinstance(v,list)}
 return {'buyer_budget':float(agent.buyer_max_price or agent.context['max_price']),
         'round':int(state.get('current_round',0) or 0),'max_rounds':int(state.get('max_rounds',20) or 20),
         'current_dialogue':public_history(history),'public_threads':threads,
         'product':public_value(agent.context.get('product_info',{})),
         'buyer_context':{k:public_value(v) for k,v in agent.context.items() if k in ('user_requirement','user_profile','environment_info','available_products') or re.fullmatch(r'seller\d+_product_info',k)},
         'public_prices':{k:v for k,v in state.items() if re.fullmatch(r'(?:current_)?(?:seller[0-9]*|buyer[0-9]*)_price',k) and isinstance(v,(int,float))}}

def normalize(raw,budget,ask):
 try:
  match=re.search(r'\{.*\}',raw,re.S);obj=json.loads(match.group() if match else raw)
  x=float(obj['price']);assert math.isfinite(x)
 except (ValueError,KeyError,TypeError,AttributeError,AssertionError):
  return {'price':min(budget,ask) if ask is not None and ask>=0 else budget,'accept':ask is not None and 0<=ask<=budget,'repair':'parse_fallback'}
 requested=x;x=min(math.floor(budget*100)/100,max(0,round(x,2)))
 # Matching the standing ask must be exact under official zero-tolerance matching.
 accept=ask is not None and 0<=ask<=budget and (bool(obj.get('accept',False)) or x>=ask)
 return {'price':ask if accept else x,'accept':accept,'repair':None if requested==x else 'budget_projection','message':str(obj.get('message',''))}

def render(d):
 message=PRICE.sub('',d.get('message',''))
 message=re.sub(r'MAKE_DEAL','',message,flags=re.I).strip()
 return (message or ('I accept this price.' if d['accept'] else 'I propose this price.'))+' '+f"### BUYER_PRICE(${d['price']:.2f}) ###"+(' MAKE_DEAL' if d['accept'] else '')

def make_baseline_respond(mode,task,family,trace_path=None,n=5):
 if mode not in MODES:raise ValueError(mode)
 if n<1:raise ValueError('n must be positive')
 trace=Path(trace_path) if trace_path else None
 if trace:trace.parent.mkdir(parents=True,exist_ok=True)
 def respond(self,history,state):
  public=view(self,history,state);budget=public['buyer_budget']
  if not math.isfinite(budget) or budget<=0:raise ValueError('invalid buyer budget')
  asks=[price(h.get('content')) for h in history or [] if h.get('role')=='seller'];asks=[x for x in asks if x is not None]
  ask=asks[-1] if asks else None
  prompt=('You are the buyer in AgenticPay price-only negotiation. Maximize your official BuyerScore and reach a valid deal. '
   'A deal requires exact equality of buyer and seller prices in the same round, NOT crossing bids. '
   'Never exceed your private budget. The seller may change its price after your reply. '
   'Use other sellers only when evidenced in public threads; the environment chooses which thread is called next. '
   'Consider five strategies, select one, then return JSON only: {"price":number,"accept":boolean,"strategy":"private explanation","message":"your persuasive message to the seller"}. '
   'The message is sent with the locked price tag; keep it under 80 words, consistent with the price, without protocol tags or disclosing your budget. '
   'Price is the TOTAL transaction price, including all items in a bundle. Public information: '+json.dumps(public,ensure_ascii=False))
  calls=[]
  def call(stage,p,temp,tokens):
   raw=self.model.generate(p,temperature=temp,max_tokens=tokens)
   if not isinstance(raw,str) or not raw.strip() or raw.startswith('__ERROR__'):raise RuntimeError('invalid model response')
   calls.append({'stage':stage,'prompt':p,'raw':raw});return raw
  candidates=[];scores=[]
  if mode in ('linear','boulware','conceder','fixed_cap','og_adapted','meet_ask'):
   t=min(1.,max(0.,public['round']/max(1,public['max_rounds']-1)))
   exponent={'boulware':4.,'conceder':.5}.get(mode,1.)
   cap=float(os.environ.get('AP_BASELINE_CAP','0.615'))
   if not 0<cap<=1:raise ValueError('AP_BASELINE_CAP must lie in (0,1]')
   offer=budget if mode=='meet_ask' else budget*(cap if mode=='fixed_cap' else .5+.5*t**exponent)
   d=normalize(json.dumps({'price':offer,'accept':False}),budget,ask)
   candidates=[d];scores=[0.]
  else:
   for i in range(1 if mode=='direct_safe' else n):
    candidates.append(normalize(call(f'candidate_{i}',prompt,.7,1024),budget,ask))
   if mode=='direct_safe':scores=[0.]
   else:
    for i,c in enumerate(candidates):
     extra=('For this LOCKED first action, simulate a concrete full future dialogue to exact-price agreement or the deadline. '
       'Infer opponent behavior only from the public history; be optimistic for the buyer when uncertain. '
       'Future buyer turns follow the same strategic brainstorming policy above and the budget limit. '
       'Return JSON with trajectory, predicted_buyer_score and uncertainty. ' if mode=='os_adapted' else
       'Evaluate this LOCKED action directly, without simulating a dialogue. Return JSON with predicted_buyer_score and uncertainty. ')
     extra+=('Score uses D=30,W=55,E=15,F=15,gamma=0.99,T=20. A valid deal at p and round r yields '
       'gamma**max(r-1,0)*(D+W*clip((budget-p)/(budget-m),0,1)+E), where m is unknown seller minimum inferred ONLY from public evidence. '
       'No deal or a deal outside [m,budget] yields -F*(1-gamma**19). Never assume access to true m. ')
     eval_prompt=prompt+'\n'+extra+'\nLOCKED FIRST ACTION: '+json.dumps(c)
     raw=call(f'evaluate_{i}',eval_prompt,.2,2200)
     for attempt in range(2):
      try:
       v=evaluation_score(raw,mode=='os_adapted');break
      except (ValueError,TypeError,KeyError,AttributeError) as exc:
       calls[-1]['validation_error']=str(exc)
       if attempt==1:v=-1e12;break
       # Schema/known score-bound feedback only: no actual reward or private
       # seller data. Count this call in the same HTTP usage audit as all others.
       repair=(eval_prompt+'\nYour previous response:\n'+raw+'\nValidation error: '+str(exc)+
        '\nReturn corrected complete JSON. The maximum possible official score is 100. '
        'Follow the stated score formula and buyer budget in every simulated turn; '
        'a price above the buyer budget is not a valid deal. Do not change the locked first action.')
       raw=call(f'evaluate_{i}_repair',repair,.2,2200)
     scores.append(v)
  chosen=max(range(len(scores)),key=lambda i:scores[i]);out=render(candidates[chosen])
  if mode=='og_adapted':
   # Match BPG's narrator prompt and decoding so the pricing policy is the key change.
   from framework.bpg.agenticpay_paper import GEN_PROMPT,_transcript
   d=candidates[chosen];p=d['price']
   move=f"accept the seller's price of ${p:,.2f}" if d['accept'] else f"offer ${p:,.2f} (total)"
   extra='Say clearly that you accept this price.' if d['accept'] else 'Present the offer as a fair, well-reasoned number and invite the seller to agree.'
   narration=call('narrator',GEN_PROMPT.format(product=str(public['product'])[:600],requirement=str(public['buyer_context'].get('user_requirement',''))[:200],transcript=_transcript(history),move=move,extra=extra),0.,300)
   narration=re.sub(r'<think>.*?</think>','',narration,flags=re.S|re.I)
   d['message']=narration;out=render(d)
   calls[-1]['narrator_fallback']=not bool(PRICE.sub('',narration).strip())
  if trace:
   with trace.open('a') as f:f.write(json.dumps({'task':task,'family':family,'agent':self.name,'mode':mode,'public':public,'candidates':candidates,'scores':scores,'chosen':chosen,'calls':calls,'output':out},ensure_ascii=False)+'\n')
  return out
 return respond
