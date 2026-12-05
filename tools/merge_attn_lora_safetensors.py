#!/usr/bin/env python
"""Merge a LoRA adapter on linear layers into base safetensors shards, without transformers.

W' = W + (alpha / r) * B @ A for every adapted weight; all other tensors are copied
byte-for-byte.  Used when the transformers merge path fails for a model family
(Qwen3-MoE under transformers 5.x).  Only plain LoRA is supported (no rsLoRA,
no DoRA, no fan_in_fan_out), and the script refuses anything else.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    base, adapter, out = Path(args.base_model), Path(args.adapter), Path(args.output_dir)
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("fan_in_fan_out"), cfg
    scale = cfg["lora_alpha"] / cfg["r"]

    lora = {}
    with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            name = k.replace("base_model.model.", "", 1)
            mod, part = name.rsplit(".lora_", 1)
            lora.setdefault(mod + ".weight", {})[part.split(".")[0]] = f.get_tensor(k)
    print(f"{len(lora)} adapted weights, scale {scale}")

    out.mkdir(parents=True, exist_ok=True)
    for p in base.iterdir():
        if p.suffix != ".safetensors" and p.is_file():
            shutil.copy2(p, out / p.name)
    merged = 0
    for shard in sorted(base.glob("*.safetensors")):
        tensors, meta = {}, None
        with safe_open(str(shard), "pt") as f:
            meta = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                if k in lora:
                    A, B = lora[k]["A"].to(torch.float32), lora[k]["B"].to(torch.float32)
                    t = (t.to(torch.float32) + scale * (B @ A)).to(t.dtype)
                    merged += 1
                tensors[k] = t.contiguous()
        save_file(tensors, str(out / shard.name), metadata=meta)
    assert merged == len(lora), f"merged {merged} of {len(lora)} adapted weights"
    (out / "merge_info.json").write_text(json.dumps({"base_model": str(base), "adapter": str(adapter),
                                                    "method": "safetensors W + (alpha/r) B@A", "merged": merged}, indent=1))
    print(f"merged {merged} weights into {out}")


if __name__ == "__main__":
    main()
