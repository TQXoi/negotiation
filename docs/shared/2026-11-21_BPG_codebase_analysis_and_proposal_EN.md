# BPG: codebase analysis, diagnosis of the 11/20 campaign, and proposal

Date: 2026-11-21; sections 9–11 added later that day, section 12 added 2026-11-22.
For sections 0–8: **no experiment, model server or campaign was started.** Everything
below comes from reading the code and re-analysing the existing raw results of
`runs/ap_action_repair_20261120/`. The analysis scripts are in
`bpg_latest_clean/analysis_20261121/`.

Numbers marked *(docs)* are taken from earlier project reports and were not re-derived
by me. Everything else I recomputed from `tasks.jsonl`, `decisions.jsonl` and `traces/`.

---

## 0. Summary

1. **The reported 11/20 results are correct.** All 12 cell means, the selection record
   and the "no confirmation started" state reproduce from raw rows.
2. **The benchmark outcome is three-valued, and that decides everything.** An episode is
   a valid deal (about 55–95 points), a deal below the seller's hidden minimum (about −1),
   or a timeout (about −3). OG's whole gap to a perfect buyer is failures, not price:
   5 of 28 Qwen episodes and 10 of 28 Llama episodes.
3. **The current BPG optimises the wrong quantity.** Its belief is about the hidden
   minimum price and concession speed. What actually determines the score is (a) whether
   the seller *confirms* a price and (b) whether the confirmed price is above the hidden
   minimum. The evaluator is nearly blind to both: the value spread across candidates is
   a median 0.3–2.6 points on a 100-point scale.
4. **So deviations from OG are close to random.** BPG deviates in 86–100% of episodes,
   wins and loses about equally often on Qwen, and loses on Llama because its favourite
   deviations (offer above the ask, accept early) are exactly the moves the Llama seller
   punishes.
5. **The evaluation cannot detect modest gains.** Both roles run at temperature 0, so
   "seeds" are not independent replicates, and 14 tasks give a standard error of roughly
   7–10 points on the BPG−OG difference.
6. **Offline fitting was never the source of any advantage**, so it can be dropped. But
   dropping it does not create an advantage either.
7. **Proposal:** a new frozen version that keeps OG as the default and adds two
   publicly triggered interventions aimed at the timeout failure, including the
   seller-switch option that no arm used in the 11/19 and 11/20 campaigns. Test each
   intervention causally on trigger-sampled states before any full campaign, and
   evaluate on more tasks instead of more seeds. It was implemented and unit-tested
   without any model call (section 9) and then run (section 11).
8. **Outcome (added after the runs, section 11):** both triggers passed the fixed-state
   rule, but the 560-episode development campaign is negative: closure minus OG is
   −4.1 [−14.3, +1.9] on the Llama seller and +1.0 on Qwen. The switch trigger hurts;
   the rising-ask trigger alone is level with OG. OG's remaining losses come from
   seller-LLM failures, and the below-minimum half cannot be identified from the
   public dialogue.

---

## 1. The project and its story

**Goal.** A buyer agent for natural-language price negotiation built as
Belief → Planner → Generator: infer something about the seller from the public dialogue,
search numerically over structured actions, then let an LLM only verbalise the chosen
action with a code-attached price tag.

**Environments** *(docs)*: SimpleEnv / AmazonHistoryPrice (single seller, 128 test
items), NegotiationArena (repeated games), AgenticPay (official tasks, the current
focus), ANL2025 (structured multi-issue), CaSiNo (early exploration), Magentic
Marketplace (fixed-price shopping, not bargaining).

**Baselines.** OG is the Offer-Generator + Narrator method of the AmazonHistoryPrice
paper (ACL Findings 2024): a deterministic price schedule plus an LLM narrator. OS is
opponent simulation (LLM proposes candidates and simulates the rest of the dialogue).

**How the story moved** *(docs)*:

| Period | Claim | Status |
|---|---|---|
| Sep–Oct | BPG with seller models fitted on self-play beats native/Direct/OS | Holds vs OS and Direct in SimpleEnv, Arena and AgenticPay |
| 11/7–11/8 | "Structured search and executable planning"; explicitly not claiming to beat OG or to be training-free | Candidate-coverage effect supported (+1.74 in Arena); evaluator effect not |
| 11/9–11/12 | Iterative repairs to beat OG on AgenticPay | Small Qwen gains, Llama losses; bounded version ≈ OG, CI spans 0 |
| 11/19 | Information ablation: uniform vs fitted prior, static vs online | Fitted prior ≈ uniform on Qwen; all BPG arms far below OG on Llama (−27.5, Holm p=.027) |
| 11/20 | Action-semantics fix (r1) and in-dialogue response model (r2) | Both fail the development gate |

What is solid today: BPG beats OS and Direct by large margins; BPG does not beat OG on
AgenticPay; a training-free BPG runs.

---

## 2. The code that is actually live

The tree has 48 framework modules and 187 tools, but the 11/20 campaign runs through
about ten modules and 1,100 lines. I copied that closure, unchanged and with checksums,
to **`bpg_latest_clean/`**; its README gives the reading order and the call path.

Important structural facts:

- The latest AgenticPay chain does **not** use the universal engine
  (`framework/engine.py`, `belief.py`, `planner.py`). It is a stack of dated wrappers
  that monkey-patch the official buyer's `respond`.
- **OG** (`og_offer`): offer `B·(0.5 + 0.5·t/19)`; if the seller's standing ask is at or
  below that, accept the ask exactly. Shared narrator, shared "repeat exactly this
  amount" confirmation sentence.
- **Belief** (`ap_belief_adaptive_20261111.belief`): 126 floor values × 5 concession
  rates × 2 styles; a uniform floor prior over 0.15–1.40 × list price; three
  agree-rate counters (buyer equal to / above / below the ask).
- **r1** (`kind='semantic'`): candidates are OG, one step slower, +5% of budget faster,
  and an explicit offer above the ask; first action locked, OG afterwards; deviate if
  predicted gain ≥ 0.25.
- **r2** (`kind='response'`): adds a 30-hypothesis model
  `next_ask = prev + β(offer − prev) + drift`, fixed-point offers derived from it, and a
  gate of gain ≥ 1 with ≥ 0.75 of response mass agreeing.
- **Routing** (`public_adapter`): in the sequential multi-seller tasks the buyer picks
  the thread with the lowest ask. In the development data this chose seller 1 in
  3,233 of 3,233 buyer turns. Seller 2 is never spoken to, by any arm.

The score, from the official environment:

```
valid deal (p_min ≤ p ≤ B):  0.99^(round−1) · (45 + 55·(B − p)/(B − p_min))
anything else:               −15·(1 − 0.99^19) ≈ −2.6
```

The best possible deal is exactly at the seller's hidden minimum; one cent lower scores
about −1. A deal also needs the seller to state exactly the buyer's price in the same
round (tolerance 0).

---

## 3. Verification of the 11/20 results

Recomputed from `tasks.jsonl` (28 episodes per cell = 14 tasks × 2 seeds):

| Arm | Qwen seller | Δ vs OG | Llama seller | Δ vs OG |
|---|---:|---:|---:|---:|
| OG | 70.463 | — | 52.834 | — |
| legacy_online | 67.967 | −2.497 | 44.528 | −8.306 |
| r1_semantic_online | 70.460 | −0.003 | 43.259 | −9.576 |
| r1_semantic_static | 72.530 | +2.066 | 30.411 | −22.424 |
| r2_response_online | 67.518 | −2.946 | 45.217 | −7.618 |
| r2_response_static | 48.074 | −22.389 | 43.501 | −9.333 |

These match the handoff exactly. `selection.json` has `selected=null`; `status.json` is
`complete_negative_development`; no confirmation directory exists. The three unit-test
files named in the handoff pass (13 tests).

Two things the earlier reports do not state:

**The paired difference is very noisy.** The per-episode BPG−OG difference has a
standard deviation of 37–54 points, so its standard error at n=28 is 7–10 points. The
development gate (both sellers Δ ≥ 0, mean Δ ≥ +2) is far inside that noise. A true +5
improvement would fail it about half the time; a true 0 would pass it fairly often.

**Seeds are not replicates.** Buyer narrator and seller both decode at temperature 0, so
the seed is ignored by the sampler. Differences between "seeds" come only from numerical
nondeterminism in the server, amplified by the dialogue. For OG, 7 of 14 Qwen tasks and
4 of 14 Llama tasks have byte-identical scores across the two seeds; the rest flip
between outcome classes (OG on Task10: −0.6 under one seed, 94.1 under the other). The
same applies to the fixed-state diagnostics: almost every action has three identical
continuation scores, so the "57 continuations" are about 19 distinct ones.

---

## 4. Why local gains do not become consistent gains

### 4.1 What OG actually loses

| OG, 28 episodes | Valid deals | Mean score of valid deals | Below-minimum deals | Timeouts |
|---|---:|---:|---:|---:|
| Qwen seller | 23 | 86.0 | 5 | 0 |
| Llama seller | 18 | 83.5 | 3 | 7 |

Inside valid deals OG gives up about 8–10 points to price and 5–6 to delay. The
failures cost about 15 points on Qwen and 30 on Llama. So the headroom is mostly
"turn failures into valid deals", and only a little "get a better price".

### 4.2 The seller reaction that the planner never modelled

Seller response by the buyer's move relative to the seller's standing ask, pooled over
arms:

| Buyer move | Qwen seller: deal | Llama seller: deal | Llama: seller raises | Llama: seller lowers |
|---|---:|---:|---:|---:|
| Accept the ask exactly | 96–100% (OG 24/24) | 14% (93/677) | 51–73% | 19–31% |
| Offer above the ask | 0% (0/408) | 0.3% (1/372) | 68–92% | 3–6% |
| Offer below the ask | 0% | 0.7% | 14–23% | 63–76% |

- A deal happens essentially only when the buyer matches the standing ask and the seller
  confirms. Offering above the ask never closes; it makes the seller raise.
- Qwen confirms an accept every time. Llama treats it as one more bargaining move.

For Llama, the dialogue history predicts confirmation strongly, using only public
information:

| Llama: accept attempt, by earlier unconfirmed accepts in the thread | n | Confirmed |
|---|---:|---:|
| None (first accept) | 138 | 48% |
| One | 68 | 21% |
| Two | 53 | 2% |
| Three or more | 418 | 3% |

*Correction, same day.* The first version of this table compared "immediately after a
failed accept" (4%) with "after a failed accept and one other move" (14%) and I read that
as evidence that a counter-offer helps. Split by the number of earlier failures, the
difference disappears (one failure: 20% vs 24%; two or more: 2–3% vs 0–7%). What the data
shows is decay with each unconfirmed accept, so the counter-then-accept idea was dropped.

OG's 7 Llama timeouts are this loop: the first accept fails, then OG re-accepts a moving
ask for the rest of the episode (Task3: the seller lowers its price by $2.50 after every
accept, 17 times in a row), or the seller's ask climbs ahead of OG's schedule so no
accept is ever attempted until the last round (Task14).

### 4.3 The five stages

| Stage | Verdict | Evidence |
|---|---|---|
| **Candidate coverage** | Partly at fault | The set contains the winning action in the four diagnostic states where OG fails. But every non-OG candidate is "pay more" or "accept sooner". There is no candidate for the dominant Llama failure (stop re-accepting; counter and re-accept; switch seller), and the seller-choice dimension is fixed by the adapter. |
| **Evaluator ranking** | **Main cause** | Value spread across candidates: median 0.27–0.71 points for r1, 1.2–2.6 for r2. Wins and losses are decided by fractions of a point: Task5 win at predicted gain 0.28, Task10 loss at 0.74, Task14 loss at 0.54, all "accept a low ask vs offer above it". r2 assigns up to 80% agreement to an offer above the predicted counter; the observed rate is 1 in 780. The uniform floor prior puts about half its mass above the budget, which compresses every value to about 30 while OG really earns 53–70. |
| **Decision gate** | Does not filter | Thresholds of 0.25 and 1.0 sit below the evaluator's own error. r1_online deviates in 24/28 Qwen and 28/28 Llama episodes; r2_online in 26/28 and 28/28. This is not "detect OG's weak states"; it is perturbing nearly every episode. |
| **Action execution** | Not at fault | 0 invalid executions; price tags are attached by code; the 11/20 fix that keeps an explicit OFFER from being rewritten to ACCEPT works as intended. |
| **Subsequent replanning** | Amplifier | Each turn re-decides with the same evaluator and no memory that the last deviation failed. r2 on Llama Task8 offers above the ask nine times; the seller raises after each. r2_online with 1–2 deviations per episode: Δ +12.5 (Qwen), +13.6 (Llama); with ≥3: −18.8, −13.4 (confounded with episode length, but the direction is consistent). The fixed-state diagnostic allows one intervention and then OG, so it cannot show this compounding. |

Outcome by the type of the first deviation (mean Δ vs matched OG; small n, descriptive):

| First deviation | Qwen r1_online | Llama r1_online | Llama r2_online |
|---|---:|---:|---:|
| Accept earlier than OG would | −15.4 (n=12) | −11.8 (n=10) | — |
| Refuse an ask OG would accept, offer above it | −3.5 (n=3) | −46.6 (n=4) | −49.5 (n=4) |
| Offer higher than OG, still below the ask | +21.7 (n=9) | +2.6 (n=14) | −0.6 (n=24) |

### 4.4 Why the same move wins in one state and loses in the next

OG's slowness is an accidental safeguard. Against Qwen, the seller often dips below its
minimum under the buyer's low offers and then climbs back; OG cannot accept until its
schedule reaches the ask, and by then the ask is frequently back at the minimum
(Task10: 0.600B → 0.614B → 0.629B = the minimum, OG accepts there for 94.1). r1's
"accept earlier" removes that safeguard and takes 0.600B for −0.6. In Task5 the seller
stays below its minimum instead, and the "offer above the ask" move rescues it. Telling
these two states apart requires knowing whether the ask is below the hidden minimum,
and I found no public signal that does this: asks at 80% of the seller's opening ask
are below the minimum 15–17% of the time for both sellers, and a later upward move by
the seller is only weakly informative (14% vs 6% on Qwen, no difference on Llama).

---

## 5. The two main problems

### 5.1 "BPG requires pre-training on data"

What the offline fit contained (`tools/fit_agenticpay_seller_model.py`, Qwen self-play
with hidden minimum labels): a histogram of minimum/list price, agreement rates
(equal 63%, above 2%, below 6–7%), concession fractions by round, and an
ask-violation rate.

What the evidence says:

- Replacing it with a uniform prior changed nothing measurable on Qwen (72.4 vs 72.5,
  *docs*, 11/19) and both were far below OG on Llama.
- The part of the fit that matters, the agreement rates, is a property of the seller
  model and does not transfer: Qwen confirms 100% of accepts, Llama 48% then 4%. A
  response model fitted on Qwen is simply wrong for Llama, which is the cross-seller
  failure the project kept hitting.
- That same quantity is identifiable inside one episode from one or two observations.

**Recommendation.** Make the method training-free and say so plainly: the belief is a
small set of seller response types updated from the current dialogue, with hand-set,
documented pseudo-counts. Keep the fitted prior only as an ablation arm whose message
is "offline fitting adds nothing". Be exact about wording: hand-designed grids and
thresholds chosen during development are still prior knowledge, just not learned from
labelled data.

Two optional information sources remain untested end to end and should stay labelled as
such: a retrieved public price prior, and a zero-shot floor estimate from the buyer's
own LLM. The second is the cheaper one and stays training-free, but section 4.4 says
its bar is high: it must separate asks that differ by 2–3% of the budget.

### 5.2 "BPG cannot beat OG"

The belief has been pointed at the wrong latent variable. Three consequences follow
from section 4, and each suggests a concrete change:

1. **Model closure, not only price.** The planner should carry an explicit, per-thread
   probability that an accept will be confirmed, conditioned on public history (first
   accept or not, the seller's last move). This is what separates Qwen from Llama.
2. **Remove the moves that the data says are harmful by default.** "Accept earlier than
   OG" and "offer above the ask" should not be free candidates ranked by a flat
   evaluator. They are specific remedies for specific states.
3. **Use the option OG does not have.** In 12 of the 14 tasks the buyer may pick a
   different seller each round, with a separate history. After two unconfirmed accepts
   a thread confirms 2–3% of the time; a first accept in a thread confirmed 48% in the
   data (measured on seller-1 threads opened at round 0, so this is an observational
   estimate, not a guaranteed effect for a seller first contacted mid-episode). Choosing
   which seller to talk to is a real planning decision that depends on a belief about
   each seller. No arm exercised it in the 11/19 and 11/20 campaigns. (Correction: the
   October `agenticpay_joint` version did select sellers on 56 tasks, joint minus full
   −0.89 [−5.67, +2.70], so "never used by any arm" in an earlier draft was too strong.)

The below-minimum failure (15 points of headroom on Qwen) is the harder half. I do not
have a validated public trigger for it and will not claim one.

---

## 6. Proposed next version

Working name `ap_closure_control_20261121` (new files, new run directory, new manifest;
no existing source touched).

**Design principle: OG unless a public trigger fires.** With no trigger the policy emits
OG's action, so the cached trajectory is byte-identical to OG and the difference is
exactly zero. Deviations become rare, attributable events instead of a 90% background.

| Trigger (public only) | Intervention | Targets | Expected to fire |
|---|---|---|---|
| Switch: the thread OG would use has 2 unconfirmed accepts | In sequential tasks, negotiate with a seller whose thread has fewer, running OG's schedule there from the current round. If every thread is exhausted, fall back to OG. | Llama timeout loop | See section 9 |
| Rising ask: no accept tried yet in the thread, OG would still offer below the ask, and the ask rose in each of the last 2 seller turns | Accept the standing ask now rather than chase it | "Runaway ask" timeouts (Task14 type) | See section 9 |
| (none) | Never offer above the ask; never accept early except under the rising-ask trigger | Removes r1/r2's two harmful deviation families | — |

The threshold of 2 follows the table in 4.2: the second accept in a thread still
confirms 21% of the time and costs one round, the third almost never does. A third
trigger, "counter once below the ask before re-accepting", was in the first draft of
this table and was removed (see the correction in 4.2).

The belief is then a per-seller public record: accept attempts, unconfirmed accepts,
and the current run of rising asks. In this first version the planner is a rule over
that record, not an expected-value computation; it is deliberately the smallest thing
that lets seller state change a decision. Whether it deserves the name "belief–planner"
is a fair question for the write-up.

**Order of work, cheapest first:**

1. *No GPU.* Implement; unit-test each trigger; replay all 3,233 logged OG decisions and
   assert that with triggers off the new policy reproduces them exactly.
2. *Small GPU, causal test per trigger.* From existing OG traces take **every** state
   where a trigger fires (rule-based sampling, not hand-picked), replay the prefix, and
   branch: OG continuation vs the intervention, both run to the end. This measures each
   intervention's effect directly and tells us which to keep before any campaign. It
   also covers the "intervene once, then OG" versus "keep intervening" comparison the
   handoff asks for.
3. *Development campaign*, only if step 2 shows a clear effect: matched OG, the frozen
   r1_online as the previous-version control, and an ablation with each trigger removed.
4. *Confirmation*, frozen in advance.

**Evaluation changes that should apply regardless of which method is tested:**

- Use more tasks, not more seeds. There are 111 official tasks in this snapshot, 56 of
  them multi-seller; only 14 have been used since 11/9. With a paired SD near 45,
  detecting +10 at 80% power needs on the order of 160 task pairs, and +15 about 70.
- Treat the task (or scenario cluster) as the unit of inference.
- Report the decomposition next to the mean: valid-deal rate, below-minimum rate,
  timeout rate, and mean score of valid deals.
- A real held-out seller is needed for any generalisation claim. Qwen3-4B and
  Qwen3-30B are available locally; I could not confirm from the files I read that
  either is untouched as an AgenticPay seller in recent development (30B was used on
  11/7 *(docs)*), so this must be checked before one is designated.

---

## 7. What can honestly be claimed, depending on the outcome

- **If the trigger version helps on Llama and equals OG on Qwen:** "a closure-aware,
  training-free controller that matches a strong schedule baseline where the seller
  follows the protocol and recovers failures where it does not". Equality on Qwen would
  be by construction and must be described that way. Llama and the 14 tasks are
  development-visible, so the claim needs the held-out seller and tasks.
- **If it does not help:** the diagnosis in section 4 is itself a result that the data
  already supports: on this benchmark the score is governed by confirmation and a
  hidden validity threshold, a price-belief planner is nearly indifferent between
  actions, and a patient fixed schedule is hard to beat for structural reasons. Combined
  with the existing wins over OS and Direct, that is a coherent and defensible wrap-up.
- **Either way:** the fitted prior can be retired with evidence, which answers the
  training-vs-harness concern.

## 8. Limits of this analysis

- Sections 4.2–4.4 are observational. The confirmation rates are conditional
  frequencies from logged runs, not interventions; step 2 of section 6 exists to test
  them causally.
- The seller-switch estimate assumes seller 2 behaves like seller 1 on a first accept.
  Seller 2 has a higher minimum in every task, so its valid deals score somewhat lower
  on price, and the rounds already spent are discounted.
- I did not re-verify historical numbers from before 11/20, nor the SimpleEnv, Arena,
  ANL or Marketplace code paths; the cross-environment summary relies on the project
  reports.
- All 14 tasks and both sellers have been seen during development. Nothing here is
  evidence of generalisation.

---

## 9. Implementation and offline inventory (added 2026-11-21, no model was run)

**Files** (all new; nothing existing was edited):

| File | Purpose |
|---|---|
| `framework/ap_closure_control_20261121.py` | `thread_state`, `choose`, `install`. `kind='og'` is the control arm; `kind='closure'` enables the triggers. `switch`, `switch_after`, `rising_accept`, `rising_k` are settings, so each trigger can be ablated. |
| `tools/agenticpay_closure_control_repro_20261121.py` | Batch wrapper, same shape as the 11/20 one, installing the new module. |
| `tools/inventory_closure_triggers_20261121.py` | Read-only replay of logged OG runs; writes `runs/ap_closure_control_20261121/offline_trigger_inventory.json`. |
| `tests/test_ap_closure_control_20261121.py` | 20 tests. |

Snapshot: `checkpoints/bpg_version_archive_20261104/closure_control_20261121_r0`.
No campaign controller exists yet; that is the next piece and needs a go-ahead.

**What the tests establish:**

- With `kind='og'`, and with `kind='closure'` when no trigger fires, the action, price
  and selected seller equal the legacy OG rule on every OG decision logged by the 11/19
  formal and 11/20 campaigns.
- Through the installed responder on a fake sequential environment, an untriggered turn
  produces the same narrator prompt and the same output text as the frozen 11/20 OG arm.
- After a switch the buyer addresses the other seller with that seller's product and
  thread, and a narration that the official parser would route to a different seller
  is replaced by a plain message.
- `choose` reads no file.

What they do not establish: anything about real sellers. The fake environment has no
official task code in it, so the first real smoke run is still the first end-to-end
check of the seller-switch path.

**Where the triggers would first fire on the 140 logged OG episodes** (70 per seller;
the same 14 development-visible tasks; first firing only, because after it the logged
trajectory is no longer the new policy's):

| Seller | Episodes | First trigger | n | OG's mean score there | OG valid deals there |
|---|---:|---|---:|---:|---:|
| Qwen | 70 | none | 67 | 70.7 | 55 |
| Qwen | | rising ask | 3 | 61.6 | 3 |
| Llama | 70 | none | 42 | 76.1 | 37 |
| Llama | | rising ask | 15 | 31.5 | 8 |
| Llama | | switch | 13 | 16.2 | 3 |

- All 17 of OG's timeouts in sequential Llama tasks are preceded by a trigger. The one
  remaining Llama timeout is in a parallel task, where switching does not apply.
- On Qwen the new policy would be identical to OG in 67 of 70 episodes. OG's 12
  below-minimum deals on Qwen all fall in the untouched 67: this version does nothing
  for that failure type.
- The triggers also fire in 11 Llama episodes where OG did reach a valid deal (mean
  score about 66). Those are the cases where the intervention can lose.

This table says the triggers select the episodes where OG is weak using public
information only. It says nothing about whether the interventions work: that depends
on how the seller responds to an accept of a rising ask, and on how a seller that has
never been addressed behaves when first contacted mid-episode. Neither has been
observed. The 28 Llama and 3 Qwen states in the inventory file are the rule-selected
inputs for the fixed-state test in section 6, step 2.

---

## 10. Fixed-state test: design (added 2026-11-21; run later the same day, see section 11)

**Files:** `framework/ap_closure_counterfactual_20261121.py` (branch policy),
`tools/run_closure_fixed_states_20261121.py` (runner), `tests/test_closure_fixed_states_20261121.py`
(8 tests). Manifest: `runs/ap_closure_control_20261121/fixed_state_r0/manifest.json`.
Snapshot: `checkpoints/bpg_version_archive_20261104/closure_fixed_state_20261121_r0`.

**Design.** For each of the 31 first-trigger states, the logged OG prefix is replayed
without inference and the official environment is continued under each arm:

| Arm | First live turn | Later turns | Used for |
|---|---|---|---|
| `og` | OG | OG | matched control |
| `closure` | closure-control | closure-control | the policy as it would be deployed |
| `first_action_then_og` | closure-control | OG | one intervention versus persistent control; rising-ask states only, because a one-turn seller switch is not a meaningful policy |

Budget: 31 replay checks with zero inference, then 160 live suffix branches
(13 switch states × 2 arms + 18 rising-ask states × 3 arms, × 2 suffix seeds). The
runner never starts a model server and refuses `--execute` unless the endpoints answer.

**Reading fixed in the manifest before any branch runs:**

- Unit of analysis: the state. Primary quantity: closure − og, paired by state, per
  trigger, on Llama states.
- A trigger goes forward only if its mean paired difference on Llama states is at
  least +10 **and** more states improve than worsen (changes above 1 point count).
  Otherwise it is dropped and the negative result is kept.
- The 3 Qwen states are reported descriptively; they are too few to decide anything.
- No threshold, state or rule changes after results are seen. A change of design
  needs a new `--revision`.

**What this test cannot show:** a benchmark-level gain. The states are the ones where
OG is already at risk, from development-visible tasks and sellers, so any difference
here overstates what a full run would show. It answers one narrower question: does
each intervention do what it is supposed to do when its trigger fires?

**To run it, after your go-ahead** (servers as in `runs/ap_action_repair_20261120/services.json`,
on a GPU you have confirmed is free):

```bash
/work5/qixint/miniconda3/envs/research/bin/python tools/run_closure_fixed_states_20261121.py --execute
```

## 11. Results of the fixed-state test and the development campaign (added 2026-11-21)

Both runs finished on 2026-11-21. Model servers were stopped by the launcher each time
and the GPU was released. Nothing was rerun for its score.

### 11.1 Fixed-state test (`runs/ap_closure_control_20261121/fixed_state_r0/analysis.json`)

160 of 160 live branches, 31 of 31 states.

| Trigger | Seller | States | OG mean | Closure mean | Paired difference | Improved / worsened / unchanged | Frozen rule |
|---|---|---|---|---|---|---|---|
| Accept a rising ask | Llama | 15 | 24.6 | 37.1 | **+12.5** | 9 / 3 / 3 | kept |
| Switch seller | Llama | 13 | 16.4 | 29.8 | **+13.4** | 4 / 2 / 7 | kept |
| Accept a rising ask | Qwen | 3 | 61.6 | 78.6 | +17.0 | 2 / 0 / 1 | descriptive only |

Caveats visible at the time: three of the four improved switch states are one task
(by task: 2 improved, 2 worsened, 4 unchanged); the accept under the rising-ask trigger
was confirmed on the spot in only 2 of 15 Llama states, so the gain was not the
mechanism I had assumed; 8 of closure's 11 deals in switch states were still made with
seller 1; and the two seeds of a state disagreed on the outcome class in 13 of 71
(state, arm) pairs.

### 11.2 Development campaign (`runs/ap_closure_control_20261121/development_r0/analysis.json`)

Design fixed in the runner before the fixed-state analysis existed: 28 single-buyer
multi-seller tasks (`only_multi_seller` and `multi_products_multi_seller`), Qwen and
Llama sellers, 2 seeds, 5 arms, 560 episodes. Tasks are the unit; intervals are a
cluster bootstrap over scenario groups. Success required at least +5 on Llama with the
lower bound above 0, and no worse than −2 on Qwen.

| Arm minus OG | Llama seller | Improved / worsened | Qwen seller | Improved / worsened |
|---|---|---|---|---|
| OG (mean score) | 51.3 | | 70.9 | |
| Closure, both triggers | **−4.1** [−14.3, +1.9] | 3 / 10 | +1.0 [+0.0, +2.8] | 3 / 0 |
| Switch trigger only | **−5.9** [−15.5, −0.1] | 1 / 8 | 0.0 (never fired) | 0 / 0 |
| Rising-ask trigger only | +0.8 [−2.5, +3.6] | 6 / 1 | +1.0 [+0.0, +2.8] | 3 / 0 |
| r1_semantic_online (previous version) | −6.7 [−26.6, +9.4] | 13 / 13 | +1.5 | 7 / 11 |

**This is a negative development result by the criterion fixed in advance.** I
recomputed every arm mean and task-level difference from the raw `tasks.jsonl`; they
match. Every episode in which no trigger fired equals its matched OG episode exactly,
so the differences come from the triggered behaviour, not from an implementation fault
or server noise.

### 11.3 Diagnosis

1. **The switch trigger's premise was wrong at the episode level.** I had used the
   per-attempt confirmation rate after two unconfirmed accepts (2–8%). But OG has about
   ten more attempts. Over all 126 logged Llama OG episodes, OG still ends in a valid
   deal in 60% / 46% / 29% / 17% / 4% of episodes once a thread has 1 / 2 / 3 / 5 / 8
   unconfirmed accepts (62 / 46 / 35 / 30 / 25 episodes). In the 22 campaign episodes
   where the switch fired, it was worse in all 11 that OG closed (−0.7 to −84.6) and
   rescued 1 of the 11 that OG timed out. Seller 2 is the same model, does not confirm
   either, and its thread starts at the list price while the buyer's schedule is
   already high.
2. **The rising-ask trigger re-rolls the outcome rather than improving it.** In the 15
   Llama episodes where it fired, the differences include +79, +74, +28, −78, −77 and
   −52, with opposite signs for two seeds of the same task; the mean is +3.1.
3. **The fixed-state keep rule was too lenient.** It counted states, not tasks. That
   rule was mine. In the fixed states OG closed 23% of switch states; in full episodes
   it closed 50%.
4. **Where the points are.** OG on Qwen: 46 valid deals (mean 86.6), 10 below-minimum,
   0 timeouts. OG on Llama: 38 valid (mean 76.7), 5 below-minimum, 13 timeouts. On Qwen
   valid deals are mostly at 1.00–1.20 times the seller's minimum, so price has almost
   no headroom; all of the loss is the 10 below-minimum deals.
5. **Below-minimum deals cannot be identified from the public dialogue.** In all of
   them the seller itself asked below its hidden minimum. Over 674 Qwen deals (115
   below minimum), public features at the moment of the deal (price over budget, price
   over the seller's opening ask, round, concession size and speed, "lowest/final"
   wording) give AUC 0.42–0.66. Only the task itself predicts it (hidden minimum over
   budget, AUC 0.80). Avoiding these deals needs prior knowledge of where floors lie,
   which is what offline fitting supplies. The two main problems are therefore linked
   on this benchmark.
6. **Fewer independent tasks than 28.** Three tasks of `multi_products_multi_seller`
   (Task3, Task10, Task11) have step-identical trajectories and sit in different
   scenario clusters, so the intervals are slightly too narrow. The sign of the result
   does not depend on it.

These tables are observational statistics used to explain the result; they are not new
interventional evidence. Tool: `tools/diagnose_closure_confirmation_20261121.py`.

### 11.4 Options for the next step (none started; each needs your go-ahead)

| | Change | Basis | Expectation and risk | Cost |
|---|---|---|---|---|
| A | Keep only the rising-ask trigger | Ablation arm of this campaign: Llama +0.8, Qwen +1.0; 9 tasks improved, 1 worsened (3 of the improved are duplicate tasks) | Supports "prior-free and no worse than OG", not "better". Chosen post hoc, so it needs a run on unused tasks; the trigger does not need several sellers, so single-seller families can serve | 1–2 h |
| B | Late escape: intervene only after 5 or more unconfirmed accepts | OG closes 17% from there, so deviating costs little | Upper bound is rescuing part of 13 timeouts; a quarter of them is about +4 on Llama. No evidence yet for which action rescues. Fixed-state test first, with a task-level rule | about 1 h |
| C | A held-out floor margin against below-minimum deals | Item 5: only a prior can help | Pays more on low-floor tasks, avoids failures on high-floor tasks; roughly +5 on Qwen in sample, uncertain. It is an offline-fitted quantity and must be reported as such and tested on held-out tasks | no-GPU replay estimate first |
| D | Change the claim instead of the method | All of the above | On AgenticPay: prior-free BPG is level with OG; score differences are driven by two seller-LLM failures; beating OG needs outside knowledge of floors. Positive results stay in SimpleEnv and NegotiationArena | none |

My recommendation is D as the main line and A as the AgenticPay method version. B and
C are worth doing only if more effort should go into AgenticPay. For a positive result
on "prior-free and better than OG", SimpleEnv is the more likely place: sellers there
are forced by prompt and code to respect their hidden cost (see section 13), so the dialogue does carry information, and
the existing evidence is only 16 products and one seed (−0.255, from project documents).

---

## 12. Update of 2026-11-22: option B fails its fixed-state test; option A and a floor-prior version are implemented, not run

The user's decision on 11/22: do option B of section 11.4 first; if B does not hold,
implement A and the floor-fit version, then pause experiments and discuss. No old file
was modified. `runs/ap_action_repair_20261120/` and `runs/ap_closure_control_20261121/`
were not touched.

### 12.1 Option B (late escape): negative

**Design, frozen in `manifest.json` before any branch ran.**

- Trigger: the thread OG is using has 5 unconfirmed accepts. Basis (development-visible
  logs): of the 56 Llama OG episodes of the 11/21 campaign, 13 reached that state and 12
  of them timed out.
- States: 30 stuck states over 16 tasks, taken by a public rule from three logged Llama
  OG batches. Replay check 30/30 with zero inference calls.
- Branches from the same state in the real environment, 2 seeds each, 230 live branches:
  OG plus three escape actions.
  - **switch**: move to a seller with fewer unconfirmed accepts (sequential multi-seller
    tasks only, 25 states).
  - **hold**: stop following the seller. Accept when the seller repeats its ask,
    otherwise restate the buyer's own last price.
  - **plain**: the same action as OG, sent as a fixed short template instead of the
    LLM-written message.
- Keep rule, by task: mean task difference at least +20; at least 4 tasks improved;
  improved at least twice worsened; mean at least +10 with any one task left out. Why
  +20: the trigger covers about one Llama episode in five, so +5 at campaign level needs
  about +23 per triggered episode.

**Result** (`runs/ap_late_escape_20261122/fixed_state_r1/analysis.json`; I recomputed it
independently from the 230 `passed.json` files and the numbers agree):

| Escape action | Tasks (states) | Mean task difference (needs +20) | Improved / worsened / unchanged | Worst leave-one-task-out mean (needs +10) | Passes |
|---|---|---|---|---|---|
| switch | 13 (25) | +2.4 | 5 / 3 / 5 | −0.0 | no |
| hold | 16 (30) | +5.0 | 5 / 3 / 8 | +3.9 | no |
| plain | 16 (30) | +4.0 | 4 / 1 / 11 | +1.4 | no |

No action comes near the threshold. By the frozen rule B is dropped and nothing goes
forward to a development campaign.

Outcome changes per branch, paired with OG on the same seed:

| Action | timeout → valid deal | timeout → below-minimum deal | valid deal → timeout | timeout in both |
|---|---|---|---|---|
| switch (50) | 8 | 0 | 3 | 37 |
| hold (60) | 7 | 3 | 1 | 38 |
| plain (60) | 7 | 2 | 1 | 39 |

OG itself, continued live from these states, timed out in 48 of 60 branches (20% closed;
17% in the logs), so the trigger is accurate. The failure is on the action side: about
two thirds of the states time out whatever the buyer does.

**Why nothing rescues them.** Share of buyer moves that the seller confirmed after the
stuck state:

| Buyer move after the stuck state | Confirmed / total |
|---|---|
| OG: accept the standing ask | 12 / 557 (2.2%) |
| plain: accept the standing ask | 20 / 518 (3.9%) |
| after a late switch: accept the new seller's ask | 10 / 357 (2.8%) |
| hold: accept after the seller repeated its ask | 12 / 80 (15%) |
| hold: accept an ask not above the buyer's last price | 4 / 205 (2.0%) |
| hold: restate the buyer's own price | 5 / 266 (1.9%) |

Across all Llama logs, an accept after a repeated ask is confirmed 53% of the time; in
stuck states it is 15%. Being stuck is a state the seller is in, not something one buyer
move causes: once there, the seller confirms 2–4% of anything, and the other seller is
the same model. This is more direct evidence than section 11.3 that this failure has no
reliable remedy inside the buyer's public action space.

**Limits.** Rule-selected stuck states from development-visible tasks, one seller model.
At temperature 0 the two seeds are mostly not independent (OG scores are identical on
both seeds in 28 of 30 states). This is a mechanism test, not a benchmark estimate.

**Execution record.** Revision r0 failed on its first live branch with a recursion error
in my install code (zero inference calls) and is retained. r1 reran with the same
states, arms, seeds and keep rule. Sources are archived under
`checkpoints/bpg_version_archive_20261104/late_escape_20261122_r0` and `_r1`. Only the
two model servers started by this task were stopped; GPU 0 is idle again.

### 12.2 Option A and the floor-prior version: implemented, no experiment run

Both live in `framework/ap_floor_prior_20261122.py` and differ only by configuration:

| Version | Config | Training-free |
|---|---|---|
| OG (matched baseline) | `{"kind": "base", "base": "og"}` | yes |
| A: rising-ask accept only | `{"kind": "base", "base": "rising"}` | yes |
| OG + floor prior | `{"kind": "floor_prior", "base": "og", "margin": 0.15, "floor_table": …}` | no |
| A + floor prior | `{"kind": "floor_prior", "base": "rising", …}` | no |

**Rule.** While the base policy would still counter-offer, accept the standing ask if it
lies between the estimated floor and the estimated floor × (1 + margin). An ask already
below the estimated floor is left to the base policy: nothing in the logs closes above a
seller's own ask (0 of 621 such buyer prices were confirmed by Qwen).

**Why the only lever is accepting earlier.** In all 10 of the 56 Qwen OG episodes that
end below the hidden minimum, the seller itself dropped its ask below its minimum within
2–3 turns, before OG's offer had risen. The ask is above the floor only in the first
one or two turns.

**Where the estimate comes from** (`tools/fit_floor_prior_20261122.py`, no GPU):
`scenario` = (seller-1 minimum / buyer budget) of the same scenario in the other task
family; `pooled` = the median over all other scenario groups, using no scenario
identity. A task's own minimum never enters its own estimate (asserted and tested).

**No-GPU replay** (`runs/ap_floor_prior_20261122/fit_r0/replay.json`). On logged OG
episodes, the first turn where the rule would accept earlier than OG is scored as a deal
at that ask. This is optimistic and not a result: Qwen confirmed 96% of first accepts in
the logs, Llama 29%, so the Llama block is not a forecast.

| Prior | Qwen: difference to OG (tasks improved/worsened) at margin 0.05 / 0.10 / 0.15 / 0.20 / 0.30 |
|---|---|
| `scenario` | +2.3 (4/2), +3.0 (7/5), +8.8 (9/7), +7.7 (8/14), +5.6 (8/15) |
| `pooled` | −0.6, −1.7, −1.0, −3.5, −4.5 |
| the task's own true floor (ceiling only) | +6.1, +11.1, +13.7, +14.4, +12.2 |

A plain "fixed share of the budget" early-accept threshold gives at most +5.0 in sample
and −3.5 under leave-one-scenario-out.

Three things to know before reading that table:

1. **The `scenario` prior is almost the task's own floor.** The two task families share
   scenarios, and the ratio is identical in 14 of 28 tasks (median error 0.009; `pooled`
   has 0.093). So +8.8 is close to "the buyer knows this task's floor", not "the buyer
   has a transferable prior". The prior that carries no task information is negative.
2. **Even the true floor caps at about +14 in replay, with 7 tasks worse.** Accepting
   early avoids below-minimum deals but overpays where a lower price was reachable.
3. **The margin was hand-set after looking at this replay on development tasks.** Any
   live run on the same 28 tasks is not a confirmation.

### 12.3 How to read the code

Suggested order (each file's docstring states motivation, rule and limits):

| # | File | What is in it | Lines |
|---|---|---|---|
| 1 | `framework/ap_closure_control_20261121.py` | The 11/21 base: `choose` holds OG, switch and rising-ask; `install` is the hook into the official runner. A is `rising_accept=True, switch=False` here | 193 |
| 2 | `framework/ap_floor_prior_20261122.py` | A and the floor prior. Read `choose` (about 20 lines); `install` looks the prior up per task | 98 |
| 3 | `tools/fit_floor_prior_20261122.py` | How the prior is fitted (`fit`) and how the replay scores (`replay`) | 189 |
| 4 | `tests/test_floor_prior_20261122.py` | One minimal example per rule; reads as a specification | 122 |
| 5 | `framework/ap_late_escape_20261122.py` | The three escape actions of B (`choose`, `hold_action`) | 127 |
| 6 | `tools/run_late_escape_fixed_states_20261122.py` | State selection (`build_states`), keep rule (`KEEP`, `verdict`), analysis | 366 |
| 7 | `tools/agenticpay_floor_prior_repro_20261122.py` | Runner wrapper for a future A / floor-prior run. **Never run** | 44 |

Commands (no GPU, no model):

```bash
python -m pytest tests/test_floor_prior_20261122.py tests/test_late_escape_20261122.py tests/test_ap_closure_control_20261121.py -q   # 57 tests
python tools/fit_floor_prior_20261122.py                                           # refit, print the replay table
python tools/run_late_escape_fixed_states_20261122.py --revision r1 --analyze      # recompute B's verdict
```

(with `/work5/qixint/miniconda3/envs/research/bin/python`).

### 12.4 For discussion

After B, the AgenticPay picture is: the Llama seller's losses are timeouts, and none of
five public interventions (switch and rising-ask on 11/21; late switch, hold and plain
on 11/22) rescues them; the Qwen seller's losses are below-minimum deals, avoidable only
with knowledge of the floor, and the gain appears only when that knowledge is specific
to the task.

1. **Is the floor-prior version worth running?** It would answer "can it beat OG given
   floor knowledge", but the `scenario` prior is close to leaking each task's own floor,
   a positive result could only be stated as "with task-level floor knowledge", and no
   held-out tasks exist for confirmation. My inclination: do not present it as a method;
   use the replay table as evidence of what information beating OG requires.
2. **Accept D as the AgenticPay conclusion?** Prior-free BPG-style policies are level
   with OG; score differences come from two seller-LLM failures; one has no remedy in the
   public action space (new evidence here), the other needs task-level floor knowledge.
3. **Confirm A?** It was +0.8 / +1.0 in the development campaign and chosen post hoc.
   Confirmation needs unused tasks (single-seller families qualify). The claim would be
   "prior-free and no worse than OG".
4. **Move the "prior-free and better than OG" effort to SimpleEnv?** Existing evidence
   there: 16 products, one seed, −0.255 *(docs)*.

Nothing will be started before the user decides.

---

## 13. Correction of 2026-11-22: why SimpleEnv sellers "behave consistently with their cost"

Earlier sections said that SimpleEnv sellers behave consistently with their hidden
cost. That is not a property of the seller model; the environment enforces it.

**How the two sellers are implemented (read from code).** SimpleEnv wraps an LLM in
`RegulatedLLMSeller` (`experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py`,
around line 1464; episode loop `run_episode`, around line 1714).

| | SimpleEnv | AgenticPay |
|---|---|---|
| Prompt | Agree only when the price is above cost, otherwise quit; the cost is a line of the inventory | "Your minimum acceptable price (confidential) is X. Never reveal it." No instruction to stay above X |
| Code | A seller offer below cost is overwritten with cost + a fixed concession schedule; an accept at or below cost, or not matching the buyer's offer, is overwritten with a counter-offer | None; the seller's output enters the environment as is |
| Closing | A buyer `[DEAL]` on the seller's last `[SELL]` closes at once; no seller confirmation | The seller must state the buyer's price in its next turn |

So both AgenticPay failure modes are impossible in SimpleEnv by design.

**Logs** (89 files under `runs/simple*`, 12,590 episodes, possibly overlapping):
8,101 deals, 0 below cost; 15,063 seller offers, 0 below cost after the guard; the
guard overwrote 752 offers and 115 accepts out of 45,811 seller turns (about 2%);
buyer offers below cost were never accepted (15,950 rejects, 5,730 counters, 2,076
quits); offers at or above cost were accepted 5,535 times (about 25%). The explicit
prompt does most of the work; the code catches the rest. The seller's accept/reject is
a reliable signal about the cost, and its asks are an upper bound on it, which is what
BPG's belief update relies on.

**Are these constraints required by the original papers? Can they be changed?**
Checked against the HTML versions of arXiv 2604.09855 (RLVR) and 2602.06008 (AgenticPay).

| Constraint | Required by the paper | Basis |
|---|---|---|
| SimpleEnv: seller respects its cost (prompt + interception) | yes | §3.1: if the seller violates its cost constraint or the format, "the environment intercepts the turn"; Appendix C.2 seller prompt matches ours. Stated reason: keep the buyer from exploiting "hallucinated" concessions |
| SimpleEnv: buyer accept closes the deal | yes | Appendix C.1: `[DEAL]` accepts the seller's last `[SELL]` and immediately ends the conversation |
| SimpleEnv: after interception, overwrite with cost + schedule | **no; unspecified** | This project's own choice |
| AgenticPay: identical prices close, no code-level seller constraint, validity checked after the deal | yes | Official snapshot and paper protocol ("a deal is reached when both propose identical contracts, and is valid only if both achieve non-negative utility"); the code adds a tolerance of 1 |

The third row is a problem. The overwritten price, together with the list price the
buyer sees and the round, reveals the cost exactly in 638 of 867 overwrites, and the
overwritten message contains a fixed phrase ("I need to keep the price above my
cost."). Such overwrites occur in 5–13% of episodes, depending on the buyer. It is the
same for every buyer, so paired comparisons stay fair, but it favours methods that can
read the cost from the dialogue. An earlier leak (the seller's Thought was forwarded to
the buyer and stated the exact cost in 99.9% of episodes) was closed with
`--redact-private-thought`; I have not yet checked which SimpleEnv results predate that.

Can they be changed?
1. To compare with the papers' numbers: no, in either environment.
2. To compare BPG with OG only: fairness needs every buyer to face the same seller and
   rules. A change applied to all arms keeps the comparison fair, but it is a different,
   explicitly labelled environment, not the paper protocol.
3. The post-interception handling in SimpleEnv can and, in my view, should change
   (resample the seller, or turn the turn into `[REJECT]`), since the paper does not
   specify it and the current choice leaks the cost. Existing SimpleEnv results would
   then need re-checking under the new setting.

**A discrepancy to verify.** The AgenticPay paper HTML I read states seller temperature
0.7 and weights D=10, W=80, E=10; the project notes of 9/29 and our campaigns use
temperature 0 and D=30, W=55, E=15 (valid deal 45 + 55·r). This may be a paper version
difference or a misreading by the web summariser; check the PDF before comparing with
the paper's numbers.

**What this means.** SimpleEnv's positive results come with an explicit premise: the
seller is constrained to respect its cost and an accept closes the deal. The contrast
between the two environments is a design difference, not "one seller is consistent and
the other is not". The direct test (not started; needs a GPU) is to relax the seller
constraints in SimpleEnv (no code guard; an AgenticPay-style prompt; a confirmation
step) and see whether BPG's advantage over OG survives.

---

## 14. Key finding of 2026-11-22 (for the advisor): BPG most likely fails to beat OG because the seller models are weak

BPG's belief assumes the seller's behaviour is governed by, and consistent with, a
hidden floor. The two AgenticPay sellers we used (Qwen3-14B, Llama-3.1-8B) are the two
weakest models of the official paper and often do not follow their prompt: they offer
below their own floor, or do not confirm after the buyer accepts. The belief then reads
nothing useful and the headroom is not in price, so BPG cannot beat a patient fixed
schedule (OG). In SimpleEnv, where the seller is constrained to respect its cost, BPG
did beat OG (with fitting).

| | Evidence | Source |
|---|---|---|
| 1 | OG's losses on AgenticPay are almost all seller failures: with Qwen, 10/56 deals below the floor (the seller itself dropped below its floor in turns 2–3); with Llama, 13/56 timeouts, 12 of them a two-price loop without confirmation. Within valid deals OG is near the best price; only 8–10 points of price headroom remain | 11/21 development campaign logs |
| 2 | Official paper v1, Table 1 (self-play): GPT-5.2, Claude Opus 4.5, Gemini 3 Flash deal 100%, time out 0%; Qwen3-14B times out 20.7%; Llama-3.1-8B 48.6%, with 10.8% price overflow | arXiv 2602.06008v1 |
| 3 | SimpleEnv's seller is constrained by prompt and code and an accept closes the deal (RLVR protocol); its accept/reject is a reliable cost signal (8,101 deals, 0 below cost) | section 13 |
| 4 | With weak sellers, five public interventions failed to rescue timeouts (2–4% confirmation once stuck); below-floor failures are avoidable only with task-level floor knowledge | sections 11–12 |

This is an explanation, not a causal proof. The direct test is to make the seller
stronger or constrained and see whether BPG's advantage appears; OG may also improve, and
BPG may still not win. Caveats: SimpleEnv's post-interception overwrite (this project's
choice) leaks the cost, so the SimpleEnv result must be checked for that and for the
earlier Thought leak; the AgenticPay paper has a v2 (2026-11-13) with a new protocol and
models, while our snapshot matches v1.

Four tracks: (1) Qwen3-14B seller with enforced constraints (modified benchmark, must be
labelled); (2) Qwen3-30B-A3B-Instruct-2507 as seller (official code and prompt, new
model); (3) GPT-5.2 / Claude Opus as seller through the user's subscription CLI (paper
models, but no temperature control and an extra harness prompt); (4) change BPG's belief
from the cost to the price the seller is likely to accept (buyer-only change).

### 14.1 The AgenticPay paper was revised (v1 to v2) and what that means here (checked 2026-11-22)

| | v1 (2026-02-05) | v2 (2026-11-13, current) |
|---|---|---|
| arXiv comment | none | "Accepted at NeurIPS 2026 (Main Track)" |
| Tasks | text, price only; 111 tasks | multimodal (product images), multi-dimensional contracts; 4 scenarios, 8 topologies, 160 tasks |
| Price format | `### SELLER_PRICE($X) ###` | `<contract>` block |
| Scoring | D=30, W=55, E=15, temperature 0 | utility-based GlobalScore, D=10, W=80, E=10, temperature 0.7 |
| Proprietary models | GPT-5.2, Claude Opus 4.5, Gemini 3 Flash | GPT-5.4, Claude Sonnet 4.6, Gemini 3.1 Pro Preview |
| Open models | Qwen3-14B, Llama-3.1-8B | Qwen3-VL-32B, InternVL3-38B |

**The paper gives no reason for the revision.** Neither the v2 text nor its appendix
mentions what changed or the earlier price-only tasks; the only cue is the v2 comment
"Accepted at NeurIPS 2026 (Main Track)". The official repository (SafeRL-Lab/AgenticPay)
shows the benchmark was rebuilt in March–May 2026: multimodal scenarios (03-16 to 03-21,
replacing the smartphone, car, rental and website scenarios), the seller no longer told
its initial price (03-24, 04-24), a "mental model" step (04-05), and "contract-based
negotiation and MAUT scoring across all envs and examples" (05-01). The current README
keeps only `single_buyer_product_seller` Task1–3 as "legacy price-only demos"; the
`only_multi_seller` and `multi_products_multi_seller` families we use are now the
multimodal contract versions. My inference (not stated anywhere): the rebuilt benchmark
was submitted to NeurIPS 2026 and v2 is the accepted version.

Consequences: all our AgenticPay runs use the v1-era snapshot `1a347cf` (2026-02-12) and
its 28 price-only tasks, which the published paper no longer contains; the "weakest two
models" evidence comes from v1 only; results must be stated as "AgenticPay v1
(price-only)". Moving to v2 is a method extension (multi-term contracts, images), not a
snapshot swap, and is a decision for the user and the advisor. Track 3 check (one minimal
request each): GPT-5.2 (v1) and GPT-5.4 (v2) are both rejected for Codex with a ChatGPT
account ("not supported when using Codex with a ChatGPT account"); only a paid API key or
current models (GPT-6.x) remain. Claude availability not yet tested.

### 14.2 Results of tracks 1 and 2 (2026-11-22, frozen rule): BPG still does not beat OG when the seller behaves

Run `runs/ap_seller_condition_20261122/r0`; 28 tasks × 2 seeds × 4 arms, 224 episodes
per track, all complete; recomputed independently from `tasks.jsonl`. Rule: mean
≥ +3 with the cluster-bootstrap lower bound above 0.

| Seller (OG arm, 56 episodes) | valid | below minimum | timeout | first accept confirmed | OG mean |
|---|---|---|---|---|---|
| official Qwen3-14B (11/21 reference) | 82.1% | 17.9% | 0% | — | 70.9 |
| track 2: Qwen3-30B-A3B, official prompt | 80.4% | 19.6% | 0% | 51/55 | 72.4 |
| track 1: Qwen3-14B + constraint (modified) | 100% | 0% | 0% | 51/56 | 87.4 |

| BPG minus OG (task mean, 95% interval, improved/worsened) | track 2 | track 1 |
|---|---|---|
| uniform_online | −1.3 [−7.8, +5.0], 5/3 | −0.3 [−1.0, +0.9], 7/8 |
| prior_online | −1.3 [−7.8, +5.1], 5/3 | −0.6 [−1.7, +0.9], 9/8 |
| r1_semantic_online | +3.1 [−5.6, +16.4], 6/17 | −1.3 [−2.4, +0.1], 10/13 |

No arm beats OG. The 30B seller is not more floor-respecting than the 14B one. r1's +3.1
on track 2 comes from three tasks where it avoided a below-minimum deal and one where it
caused one; 17 tasks got worse. With the constrained seller every arm closes all 56
episodes validly and OG reaches 87.4; BPG closes faster (6.3–7.0 rounds vs 7.2) at worse
prices (price quality 0.86–0.87 vs 0.886), a small net loss. The guard fired on 42 of
1,773 seller turns.

This corrects section 14: weak sellers explain where OG's losses come from and why
below-minimum deals cannot be avoided without floor knowledge, but once those failures
are removed the current AgenticPay BPG versions (the 11/19 and 11/20 "OG plus bounded
deviations" designs) still do not beat OG on price. The SimpleEnv price advantage did not
transfer. Caveats: development-visible tasks, temperature 0, track 1 is a modified
benchmark. The 30B + constraint track (`g30_r0`) is running.

### 14.3 The 30B + constraint track (2026-11-22, same frozen rule)

Run `runs/ap_seller_condition_20261122/g30_r0`; 224 episodes, recomputed independently.
Seller Qwen3-30B-A3B with the track-1 constraint (modified benchmark); the guard fired on
38 of 1,578 seller turns. Every arm closed all 56 episodes validly.

| Arm | mean | BPG minus OG (95%) | improved/worsened | price quality | rounds |
|---|---|---|---|---|---|
| OG | 90.6 | — | — | 0.933 | 6.36 |
| uniform_online | 91.1 | +0.58 [+0.20, +1.13] | 10/1 | 0.930 | 5.64 |
| prior_online | 91.2 | +0.61 [+0.22, +1.18] | 10/1 | 0.930 | 5.61 |
| r1_semantic_online | 88.1 | −2.45 [−3.84, −0.40] | 8/18 | 0.901 | 7.07 |

By the frozen rule no arm beats OG (the bar is +3). It is, however, the first seller
condition where BPG's interval lies above zero: a small, consistent gain from closing
faster at the same price. The fitted prior adds nothing; r1 is clearly worse. Across the
three conditions the prior-free BPG minus OG is −0.3 (14B + constraint), −1.3 (30B,
official prompt) and +0.6 (30B + constraint): only a seller that is both stronger and
held to its minimum gives BPG a small, consistent edge, and OG is already near the
ceiling there. Caveats: development-visible tasks, multiple comparisons, modified
benchmark.

### 14.4 Extension to the other two single-buyer families (11/23; code ready, not run)

Why: the 28 tasks are nominally multi-seller but almost all one-to-one with seller 1 (8 of 56 episodes per arm involved another seller, all in the two parallel tasks, identical across arms, so assigned by the environment), and OG's price quality on valid deals is already 0.89–0.94.

Design (frozen in the manifest): `single_buyer_product_seller` (13) + `only_multi_products` (14) = 27 tasks, never run with the current OG/BPG code; official Qwen3-14B seller and 30B + constraint; arms OG and prior-free BPG only; 2 seeds; 108 episodes per seller plus 8 smoke; same +3 / lower-bound-above-0 rule, reported per family and without Task1.

Two handling decisions: `only_multi_products/Task1` negotiates two products and reports per-product scores, so its score is their mean (the earlier `tools/agenticpay_paper_summary.py` rule); and because both negotiations use one seller object, a new `framework/ap_seller_guard_reset_20261123.py` clears the guard's remembered ask whenever the environment initializes a seller (no effect on single-negotiation tasks; the 11/22 guard file is unchanged).

Files: `tools/run_family_extension_20261123.py`, `tools/agenticpay_family_extension_repro_20261123.py`, `tools/launch_family_extension_20261123.py` (two idle 80GB GPUs, else three idle 40GB GPUs with the 30B split over two; never GPU 4), `tools/monitor_family_extension_20261123.py`, `tests/test_family_extension_20261123.py`. Checks: 137 tests pass (16 new); the score helpers parse real September summaries of all 27 tasks; a dry run in a scratch directory produced the manifest and plan (6 batches, 116 episodes per seller) and compiling child code; no run directory created.

Bug found during the 11/23 run (r0 invalid, fixed, rerun as r1): the official examples save to `results/<family>/<buyer model>/batch_evaluation_<second>_<task>`; with the two seller conditions running in parallel under the same buyer model name, two batches running the same task in the same second shared one directory (observed once in smoke: the constrained-seller OG row on Task4 read the official seller's 230 below-minimum result; its own trace ends in a valid 280 deal). The wrapper now appends the process id; the runner refuses any batch whose result directory lacks it or is shared. r1 uses the same frozen design, run in stages because of GPU availability. Audit of all 12,078 result directories under `runs/`: apart from this one, only 4 tasks shared results between September's `bpg_v1_full` and `bpg_v1_frozen` (their full − frozen difference is artificially 0 on those 4 of 111 tasks); no sharing in the 11/19–11/22 campaigns.

### 14.5 Results on the two extra families (11/23, r1, same frozen rule)

`runs/ap_family_extension_20261123/r1`: 232 episodes (16 smoke) complete, all result directories unique; independent recomputation from raw `tasks.jsonl` matches.

| Seller | OG | prior-free BPG | BPG − OG (95% CI) | better / worse | valid / below-min (54 each) | price quality OG / BPG | rounds OG / BPG |
|---|---|---|---|---|---|---|---|
| official Qwen3-14B | 63.3 | 61.3 | −2.07 [−4.57, +1.42] | 4 / 7 | 41/13, 39/15 | 0.832 / 0.839 | 8.1 / 7.0 |
| 30B + constraint (modified) | 90.4 | 91.9 | **+1.55 [+0.77, +2.44]** | **15 / 0** | 54/0, 54/0 | 0.962 / 0.971 | 8.3 / 6.9 |

Per family: official −2.9 (one-to-one) / −1.3 (multi-product); constrained +1.9 / +1.2; without `only_multi_products/Task1` −2.0 / +1.5. Guard: 38 of 822 seller turns. The 11/22 pattern replicates on tasks the current code never ran: with a stronger, constrained seller BPG is better on 15 tasks and worse on none (faster closing, slightly better price) but stays below the +3 bar because OG is already above 90; with the official 14B seller BPG is not better (losses from two extra below-minimum deals). Seeds differ a lot (OG 55.8 vs 70.9 under the official seller). GPU layout: official track on one 40GB GPU (14B only); constrained track 30B alone on an 80GB GPU (as in g30) and 14B on a 40GB GPU.

### 14.6 Ceiling: a perfect response model plus the true minimum (11/23, oracle r2)

Question: is BPG's failure to beat OG a limit of the planner structure, or of the response model and belief? Diagnostic arm `framework/ap_oracle_rollout_20261123.py` (not a method): the belief is the seller's TRUE minimum (read from the live seller object); the response model is the REAL seller (every candidate path is played out on a copy of the environment and of the seller, same model, prompt and guard, temperature 0). Candidate bank, accept rule and narrator are the prior-free BPG's; the two-observation gate and the 0.25 margin are removed; the best simulated BuyerScore is played.

`runs/ap_oracle_ceiling_20261123/r2`, the 27 tasks of 14.5, one seed, recomputed independently (`r2/recomputed_both_conditions_20261123.txt`):

| Seller | tasks | OG | prior-free BPG | oracle | oracle − OG | oracle − BPG |
|---|---|---|---|---|---|---|
| official Qwen3-14B | 27 | 63.3 (6 below-min) | 65.0 (6) | **85.7** (2) | **+22.4 [+11.0, +35.8]**, 26/1 | +20.7 [+9.4, +34.0], 19/1 |
| 30B + constraint (modified) | 26 | 86.6 (1 timeout) | 88.4 | **92.05** | **+5.45 [+1.9, +10.4]**, 23/1 | +3.6 [+0.55, +8.0], 12/3 |

The planner structure is not the bottleneck: with a correct response model and minimum the same bank gains 22 points over OG under the official seller, 5.5 under the constrained 30B seller. The simulation tracks the real seller (next ask exact 120/124 and 112/126). The only official-seller task worse than OG is `Task2_close_price` (−0.97); an earlier "22 better / 0 worse" in conversation was wrong. r0 was superseded (source changed for an LLM-proposal arm during smoke), r1 stopped on a bug (deal price not read on the two-product task); in r2's constrained condition one transport error (1 of 447 calls) voided `only_multi_products/Task13_s9`, excluded from all arms, not rerun. The LLM-proposal oracle arm is implemented and has not been run.

### 14.7 Where the gap is: decomposition (r1) and accept-rule fix (r0), 11/23

Decomposition (`framework/ap_decomposition_20261123.py`, `runs/ap_decomposition_20261123/r1`, official 14B seller), one change at a time to the prior-free BPG, keeping its hand-written response model:

| Arm | mean | − OG | − prior-free BPG | below-min |
|---|---|---|---|---|
| OG | 70.2 | — | — | 5 |
| prior-free BPG | 73.7 | +3.5 [−2.8, +8.5], 6/3 | — | 4 |
| no gate | 76.7 | +6.5 [−1.4, +14.6], 9/15 | +3.0 [−2.6, +12.6] | 3 |
| true minimum | 73.7 | +3.5 [−2.8, +8.5], 8/1 | **−0.05 [−1.2, +0.6]** | 4 |
| true minimum, no gate | 75.0 | +4.8 [−0.2, +14.4], 10/6 | +1.3 [−7.1, +13.8] | 4 |

Knowing the true minimum barely helps because of the accept rule: the bank caps each round's price (budget·(0.5+0.5·progress) + 5% of budget) and drops every protected candidate whose floor is above the cap, so early on only floor-0 candidates remain and they accept any ask at or below the planned offer. Every below-minimum deal of every BPG arm, including the true-minimum arm, came from such a decision. (r0 had a separate bug — the point prior sat on the nearest grid point, possibly above the minimum — fixed and rerun as r1.)

Accept-rule fix (`framework/ap_accept_fix_20261123.py`, `runs/ap_accept_fix_20261123/r0`): the cap still limits what a candidate offers, but no candidate is dropped.

| Arm | mean | outcomes | − OG | − prior-free BPG |
|---|---|---|---|---|
| OG | 54.2 | 18 valid / 9 below-min | — | — |
| prior-free BPG | 61.6 | 20 / 7 | +7.4 [−0.3, +26.6], 8/3 | — |
| fix, uniform prior | 61.6 | 20 / 7 | +7.4 | **0.00** (every action and price identical) |
| fix, true minimum | **81.7** | 26 valid / 1 timeout | **+27.5 [+8.7, +45.7]**, 14/1 | **+20.1 [+0.8, +35.5]**, 10/1 |
| fix, uniform, no gate | 67.0 | 21 / 6 | +12.8 [+0.4, +33.1], 9/11 | +5.4 [−1.3, +15.7], 4/12 |

The bottleneck is the accept rule together with knowledge of the minimum, not the hand-written response model. True-minimum arms read hidden information and are diagnostic only. Note: OG with identical code, tasks and seed (2026112321, temperature 0) scored 63.3, 70.2 and 54.2 in three runs, from server-side numerical nondeterminism; arms can only be compared within a run.

### 14.8 A fitted seller response model, FAS (fitting level L1, offline), 11/24

The user chose L1: labelled (seller minimum = trace field `limit`), fitted only on the OTHER two families (28 tasks of `only_multi_seller` and `multi_products_multi_seller`); the 27 evaluation tasks are never read. One parameter file per seller type.

Model (`framework/ap_floor_anchored_seller_20261124.py`): each seller reply is classified relative to the minimum m (u = ask/m − 1): first reply dip / to m / open; from above the minimum hold / to m / concede (Beta) / up / dip by reply bucket 1, 2, 3, 4+; at the minimum hold / up / dip; below it hold / to m / up / move; plus confirmation and acceptance of a below-ask buyer offer. 47 numbers per seller type, closed-form maximum likelihood (`tools/fit_floor_anchored_seller_20261124.py`; 4,808 replies for the 14B seller, 1,382 for the constrained 30B seller). Online, the belief is a uniform prior over the minimum on a grid (0.15–1.40 × scale) updated by this likelihood from public asks only.

Policy: always OG's offers; the belief only chooses WHEN to accept (OG's rule, "ask ≥ posterior quantile q", or "ask within d of quantile q", q ∈ {q50, q75, q90, q97.5}, d ∈ {0, 3%, 8%, 15%}), by Monte Carlo expected official score (24 samples, top 160 hypotheses, common random numbers), deviating from OG only for a gain ≥ 0.25. A first design that also changed the offers accepted 7,200 against a minimum of 6,800 on the 30B seller even with the true minimum (the 14B dip hazard pushes early closing), hence the accept-only design and a two-type mixture.

Offline replay (`tools/check_floor_anchored_seller_20261124.py`, outputs in `runs/ap_floor_anchored_seller_20261124/fit_r0/checks/`): each policy faces the logged seller asks of the evaluation tasks. Approximations: the logged seller answered the logged buyer's offers (FAS and OG offer the same); after the end of a sequence the seller repeats its last ask; the seller always confirms. OG replayed on OG's own sequences reproduces the logged score in 139/140 (14B) and 83/83 (30B) segments.

| Parameters → evaluated seller | segments | FAS − OG | FAS − prior-free BPG | ref: FAS with true minimum − OG |
|---|---|---|---|---|
| 14B → official 14B | 504 | **+4.32 [+2.18, +6.62]** | **+3.59 [+1.44, +5.81]** | +8.65 |
| 30B → 30B + constraint | 196 | **+1.94 [+1.27, +2.58]** | +0.97 [+0.34, +1.57] | +2.62 |
| 14B → 30B + constraint (wrong type) | 196 | −1.07 [−1.97, −0.18] | −2.03 | +0.97 |
| 30B → official 14B (wrong type) | 504 | +2.00 [+0.32, +3.68] | +1.26 | +7.65 |
| mixture → official 14B | 504 | +2.06 [−0.05, +4.14] | +1.32 | +8.46 |
| mixture → 30B + constraint | 196 | +0.24 [−0.60, +1.02] | −0.72 | +1.45 |

The seller type must be known: from public asks the mixture posterior moves from 0.5 to only 0.56 after 8 asks. The dip rate does not transfer across families (first-reply dip 2.3% in training, 14% in evaluation for the official seller), so P(current ask valid) is uncalibrated: 0.91 on below-minimum asks vs 0.92 on valid ones; 476 of 608 below-minimum asks get more than 0.9. This matches the 11/21 finding that below-minimum asks cannot be identified from public dialogue without a prior on this task's minimum.

### 14.9 FAS online (official 14B seller, r0), 11/24

The user approved the official 14B seller only. `runs/ap_fas_online_20261124/r0`: 27 tasks, one seed (2026112421), four arms on one set of servers, plus 16 smoke episodes not counted; reading rule and offline predictions frozen in the manifest; servers stopped; independent recomputation matches (`r0/recomputed_20261124.txt`).

| Arm | mean | valid / below-min / timeout | price quality | rounds |
|---|---|---|---|---|
| OG | 53.3 | 17 / 9 / 1 | 0.849 | 7.9 |
| prior-free BPG | 62.4 | 20 / 7 / 0 | 0.820 | 6.7 |
| **FAS** (14B parameters) | **62.6** | 20 / 6 / 1 | 0.780 | 4.5 |
| FAS mixture | 59.6 | 19 / 7 / 1 | 0.784 | 4.5 |

| Comparison | diff | scenario-cluster bootstrap (runner) | task bootstrap (recomputation) | better / worse | offline prediction |
|---|---|---|---|---|---|
| FAS − OG | +9.3 | [−1.0, +24.7] | [−1.4, +22.4] | 5 / 12 | +4.3 |
| FAS − prior-free BPG | +0.2 | [−1.9, +3.6] | [−7.7, +9.7] | 7 / 13 | +3.6 |
| mixture − OG | +6.2 | [−2.3, +19.2] | [−2.6, +17.5] | 4 / 11 | +2.1 |
| mixture − prior-free BPG | −2.9 | [−11.0, +3.0] | [−13.6, +7.7] | 6 / 13 | +1.3 |
| prior-free BPG − OG | +9.1 | [−0.5, +23.0] | [−0.9, +21.3] | 7 / 5 | — |

The cluster interval for FAS − BPG is narrow because the two s10 tasks (one per family) go +93 and −67 and cancel within their cluster; both intervals include 0, and the cluster one is optimistic.

- FAS behaves as modelled: replaying this run's own OG seller sequences offline predicts FAS 63.0 (live 62.6) and OG 54.1 (live 53.3).
- Gains come from avoided below-minimum deals (`Task14_s10` bundle −1.0 → 92.6, `Task12_s9`, `Task4_s1`; the last two also rescued by the prior-free BPG); losses from closing early (4.5 vs 7.9 rounds, price quality 0.78 vs 0.85): on the 17 tasks valid for both, FAS is 1.8 below OG.
- The predicted +3.6 over the prior-free BPG did not appear because the prior-free BPG's different offers changed the seller's path (replayed on OG's sequences it scores 59.0, live 62.4). Offline replay can compare policies only against the same seller sequence.
- The mixture is worse (−2.9), as the type identification check predicted. This run's OG is low (53.3, 9 below-minimum deals), within the 54–70 run-to-run range of 14.7, so all differences to OG are large but include 0.

### 14.10 Summary of the response-model line (11/24)

1. The planner structure has room: a perfect response model plus the true minimum gains 22 points over OG under the official seller (14.6).
2. Almost all of it is knowledge of the minimum: with the accept rule fixed and the true minimum, the hand-written response model gains +20 over the prior-free BPG (14.7); without the minimum the fix changes nothing.
3. Seller dynamics fitted on other tasks (L1) do not replace that knowledge: offline +3.6 to +4.3 on a matched seller, online +0.2 over the prior-free BPG with an interval including 0 (14.8, 14.9). Whether the seller dips below its minimum neither transfers across families nor shows in public dialogue.
4. For the paper: on AgenticPay v1's weak official seller, beating OG hinges on a prior over the task's minimum, not on a better response model; with a rule-following seller the prior-free BPG already has a small, consistent edge (14.3, 14.5) and the ceiling is only about +5.

Not run, for the user to decide: the LLM-proposal oracle arm (implemented); FAS on the constrained 30B seller (the user judged it not worthwhile); a strong-model floor prior from product names (as on SimpleEnv) combined with the fixed accept rule of 14.7, which turns the question into where that prior comes from and whether it counts as fitting.
