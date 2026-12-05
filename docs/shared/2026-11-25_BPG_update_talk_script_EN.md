# BPG progress update — talk script (English)
Slides: docs/presentations_final/cross_environment/2026-11-25_BPG_Update_FitFree_HarderSellers_EN.pptx (the same text is in each slide’s speaker notes). Slide 9 is a backup slide.

## Slide 1

Hello Professor, sorry to take your time at this point. I know your schedule is very tight right now, so let me quickly go through the experiments I added after our last meeting.

## Slide 2

In the wrap-up we found two problems.

First, our framework was fitted on seller data in advance, which weakens the story. I need to correct something here. Last time I said that we only let the LLM learn each item’s cost in advance by talking to the seller. That is true only for AgenticPay. On SimpleEnv, which has carried most of our story, we also fitted a seller response model on the collected seller dialogues and used it to predict the seller’s reply to every offer. To address this I designed a new version of the framework that does not depend on any pre-fitted response model. It only asks a strong model for a plausible cost of each item; a hand-designed concession strategy and a belief about the seller that starts from zero prior are then enough to beat the baseline.

Second, on AgenticPay our framework did not beat OG. Last time I thought this was because OG had been fitted to the seller, but it turns out OG does not depend on any seller fitting. Once both are fit-free, our framework has no clear advantage over OG. Looking further, the root cause is that the AgenticPay seller is too easy: it readily accepts offers close to its cost and sometimes even sells below its cost. A fixed concession schedule like OG’s beats it easily, and even if we give BPG a perfect belief and a perfect response model, an oracle, the gain over OG is only about five points once the seller’s own mistakes are excluded. So we brought the SimpleEnv seller characters into AgenticPay and enforced that the seller never accepts a price below its cost. With this updated seller, BPG is clearly ahead of OG with the 14B model, but not yet with the 30B model; we are still investigating that.

On the right: SimpleEnv and AgenticPay are both buyer-versus-LLM-seller bargaining environments with a hidden seller cost. OG is the rule-based offer generator from Xia et al. 2024, and it is the strongest training-free baseline we have: on SimpleEnv it scores 0.485, against 0.273 for Boulware and 0.196 for a Bayesian bargainer; on AgenticPay 76.7, against 50.1 for opponent simulation.

## Slide 3

One concern is that modifying the AgenticPay seller hurts comparability with the original benchmark. But the original benchmark was not very convincing to begin with. Less than two weeks ago, the authors updated the paper on arXiv to a new version that turns AgenticPay into a multimodal benchmark: it now mainly tests multimodal contract negotiation, and our price-only tasks are no longer part of it. So I think our results on a lightly modified AgenticPay v1 can support the story, but only as auxiliary evidence.

I also found another benchmark that fits our setting better, AgoraBench. It evaluates only the buyer, against LLM sellers in nine market settings who can walk away, and it ships an OG baseline that closes only half of its deals, so there is real room above OG. I have already connected it to our code, but have not run it yet.

## Slide 4

On SimpleEnv we now have several versions of BPG, and each one supports a different story. Let me introduce them first and then show you the results; I would like your view on which story we should tell.

Seller-fit, which I called L3 before, fits the cost prior and the seller response model directly on seller dialogues plus the items’ cost labels. It can only support the claim that our framework needs no RL, just an offline fit, and that it transfers to different environments and sellers.

Public-fit only fits on the public dialogues of a fixed set of items.

No-fit does no fitting in advance. It relies only on a hand-designed concession strategy, the cost estimate we ask a strong model for, and a belief about the seller that is updated during the conversation. It supports a story that needs no seller data. The caveat is that its strategy was designed after I had read the dialogues, for example how to concede and when the seller is likely to walk away, so we probably need to show that it carries over to different benchmarks and seller characters.

On AgenticPay we have only tested the No-fit version.

## Slide 5

Here are the SimpleEnv results under four seller characters: neutral, begging, insulting and unyielding. The three numbers in each cell are the reward, the deal rate, and the seller violation rate, that is, how often the seller tried to offer below its cost. The fully fitted Seller-fit is the best overall, but No-fit also does well: compared with OG it raises the reward under every character, and the deal rate under three of the four.

## Slide 6

This slide gives the statistics. No-fit minus OG is positive, with the interval above zero, for all four characters. Public-fit minus No-fit is essentially zero everywhere, so fitting on public dialogue does not add anything yet: its parameters were tuned on a simulator that prefers slow concession, and online it gets walked out on more in the last round. And No-fit is never significantly below Seller-fit.

## Slide 7

These are the results with the original AgenticPay seller, showing OG, BPG and the oracle side by side. The oracle is BPG given a perfect belief, the true floor price, and the real seller’s responses: it tries every candidate offer on a copy of the real seller. Even the oracle gains little. With the official seller its large gain mostly comes from avoiding the seller’s own below-cost deals; with a seller that respects its floor, it is only about five points above OG. The reason is that the seller is too easy to talk down.

## Slide 8

And these are the results with the updated seller. After the update, BPG improves clearly with the 14B model, about nine points above OG. With 30B there is no improvement yet, probably because the strategy we used does not suit the 30B seller; we are still looking into it. These runs use one seed, so the 14B gain still needs more seeds to confirm.
