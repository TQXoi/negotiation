#!/usr/bin/env python3
"""Weighted LoRA trainer: SFT (all weights 1) and group-relative policy gradient (weights = advantages).

Each row: {"messages": [..., {"role": "assistant", "content": y}], "weight": A}.
Loss per row = -A * mean_t log pi(y_t | prompt, y_<t); batch loss = mean over rows.
With A = 1 this is ordinary SFT; with A = group-normalised episode reward it is the
REINFORCE/GRPO objective with KL = 0.  One epoch over the data is many minibatch steps
(e.g. ~90 at effective batch 16), and no importance ratio or clipping is applied, so after the
first step the samples are slightly off-policy.  (The RLVR paper takes one optimisation step
per iteration.)  --init-adapter continues training an
existing LoRA adapter (iteration k+1 starts from iteration k).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def encode(tokenizer, messages, max_len):
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    ids = tokenizer(full, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    n_prompt = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    labels = [-100] * min(n_prompt, len(ids)) + ids[n_prompt:]
    return ids, labels[: len(ids)]


def collate(batch, pad_id):
    L = max(len(b[0]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    w = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    for i, (x, y, _) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        att[i, : len(x)] = 1
    return ids, att, lab, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--max-memory", default=None,
                    help="per visible GPU, e.g. '22GiB,70GiB': fill GPUs in order (for mixed 40/80 GB cards)")
    args = ap.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    placement = {"device_map": "auto"}
    if args.max_memory:
        placement = {"device_map": "sequential",
                     "max_memory": {i: m for i, m in enumerate(args.max_memory.split(","))}}
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                                 **placement)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        model.enable_input_require_grads()
    if args.init_adapter:
        # PeftModel.from_pretrained trips a transformers-5.x weight-conversion bug on
        # Qwen3-MoE; build the same LoRA and load the adapter tensors directly instead.
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        acfg = json.loads((Path(args.init_adapter) / "adapter_config.json").read_text())
        model = get_peft_model(model, LoraConfig(r=acfg["r"], lora_alpha=acfg["lora_alpha"], lora_dropout=0.0,
                                                 bias="none", task_type="CAUSAL_LM",
                                                 target_modules=sorted(acfg["target_modules"])))
        sd = load_file(str(Path(args.init_adapter) / "adapter_model.safetensors"))
        # set_peft_model_state_dict runs the same broken conversion, so copy by name.
        params = dict(model.named_parameters())
        loaded = 0
        with torch.no_grad():
            for k, v in sd.items():
                name = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
                assert name in params, f"adapter tensor {k} has no matching parameter {name}"
                params[name].copy_(v.to(dtype=params[name].dtype, device=params[name].device))
                loaded += 1
        n_lora = sum(1 for n in params if "lora_" in n)
        assert loaded == n_lora, f"loaded {loaded} tensors but the model has {n_lora} LoRA parameters"
        print(f"loaded {loaded} adapter tensors from {args.init_adapter}")
    else:
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                                 bias="none", task_type="CAUSAL_LM",
                                                 target_modules=[m for m in args.target_modules.split(",") if m]))
    model.print_trainable_parameters()

    rows = [json.loads(l) for l in open(args.train_file) if l.strip()]
    data = []
    for r in rows:
        ids, lab = encode(tok, r["messages"], args.max_seq_len)
        if any(x != -100 for x in lab):
            data.append((ids, lab, float(r.get("weight", 1.0))))
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id))
    total = max(1, math.ceil(len(loader) * args.epochs / args.grad_accum))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(total * args.warmup_ratio), total)
    device = next(model.parameters()).device
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "train_config.json").write_text(json.dumps(vars(args), indent=1))
    log = (out / "train_log.jsonl").open("a")

    model.train(); step = micro = 0
    bar = tqdm(total=total, desc="pg")
    while step < total:
        for ids, att, lab, w in loader:
            ids, att, lab, w = ids.to(device), att.to(device), lab.to(device), w.to(device)
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            tgt = lab[:, 1:]
            mask = (tgt != -100).float()
            logp = -torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt.clamp(min=0), reduction="none")
            seq_logp = (logp * mask).sum(1) / mask.sum(1).clamp(min=1)       # mean token log-prob per row
            loss = -(w * seq_logp).mean() / args.grad_accum
            loss.backward(); micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                rec = {"step": step, "total": total, "loss": float(loss) * args.grad_accum,
                       "mean_logp": float(seq_logp.mean()), "mean_weight": float(w.mean())}
                log.write(json.dumps(rec) + "\n"); log.flush(); bar.update(1); bar.set_postfix(loss=rec["loss"])
                if step >= total:
                    break
    model.save_pretrained(out); tok.save_pretrained(out)
    (out / "final_metrics.json").write_text(json.dumps({"steps": step, "rows": len(data)}))
    print(json.dumps({"output_dir": str(out), "steps": step, "rows": len(data)}))


if __name__ == "__main__":
    main()
