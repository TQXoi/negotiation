#!/usr/bin/env python
"""Analysis of the classical-baseline run (tools/classical_baselines_run.py).

Per arm: mean reward, deal rate, walk-away rates (buyer / seller), mean deal price as a share of budget, rounds,
narrator fallback rate.  Paired by item (mean over the 4 games), bootstrap 95% CI, against the BPG arms.
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER = ["og_narrator", "boulware_llm", "zs_bayes", "astra_price", "bpgF_dt", "bpgF_dt_reader",
         "og_narrator_v2", "boulware_llm_v2", "zs_bayes_v2", "astra_price_bpgbelief", "run1:astra_price"]
PRIMARY = [("bpgF_dt_reader", "og_narrator"), ("bpgF_dt_reader", "zs_bayes"), ("bpgF_dt_reader", "astra_price")]
SECONDARY = [("bpgF_dt_reader", "boulware_llm"), ("bpgF_dt", "og_narrator"), ("bpgF_dt", "zs_bayes"),
             ("bpgF_dt", "boulware_llm"), ("bpgF_dt", "astra_price"), ("astra_price", "og_narrator"), ("bpgF_dt_reader", "bpgF_dt"), ("zs_bayes", "og_narrator"),
             ("boulware_llm", "og_narrator")]


#: rerun (design doc section 6): the v2 classical arms are the official ones; ASTRA with BPG's belief is exploratory and
#: is also compared with the first run's astra_price (prefix "run1:"), paired by item across runs.
RERUN_PRIMARY = [("bpgF_dt_reader", "og_narrator_v2"), ("bpgF_dt_reader", "zs_bayes_v2")]
RERUN_SECONDARY = [("bpgF_dt_reader", "boulware_llm_v2"), ("bpgF_dt_reader", "astra_price_bpgbelief"),
                   ("astra_price_bpgbelief", "run1:astra_price"), ("astra_price_bpgbelief", "og_narrator_v2"),
                   ("zs_bayes_v2", "og_narrator_v2"), ("boulware_llm_v2", "og_narrator_v2")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/bpg/classical_baselines/online")
    ap.add_argument("--extra", nargs="*", default=[], help="prefix=dir: also load a run's arms as 'prefix:arm'")
    ap.add_argument("--rerun", action="store_true", help="use the rerun contrasts")
    ap.add_argument("--out", default="runs/bpg/classical_baselines/online_report.json")
    a = ap.parse_args()
    rew = defaultdict(lambda: defaultdict(list))
    stats = defaultdict(lambda: defaultdict(list))
    sources = [("", a.dir)] + [tuple(x.split("=", 1)) for x in a.extra]
    for prefix, path in ((p, f) for p, d in sources for f in glob.glob(f"{d}/*_episodes.jsonl")):
        arm = Path(path).name.replace("_episodes.jsonl", "")
        if arm == "failed":
            continue
        arm = f"{prefix}:{arm}" if prefix else arm
        for line in open(path):
            e = json.loads(line)
            sc = e["scenario"]
            rew[arm][sc["item_id"]].append(e["reward"])
            st = stats[arm]
            st["deal"].append(e["status"] == "deal")
            st["walk"].append(e["status"] == "walk_away")
            st["buyer_quit"].append(e.get("terminal_reason") == "buyer_quit")
            st["seller_quit"].append(e.get("terminal_reason") == "seller_quit")
            st["rounds"].append(e.get("rounds") or 0)
            if e["status"] == "deal" and e.get("final_price") is not None:
                st["price_share"].append(e["final_price"] / sc["buyer_budget"])
            for tr in e.get("framework_trace") or []:
                c = (tr or {}).get("classical")
                if c is not None:
                    st["fallback"].append(bool(c.get("narrator_fallback")))
                    st["bare_quote"].append(bool(c.get("narrator_bare_quote")))
                s = (tr or {}).get("astra")
                if s is not None and "strategy" in s:
                    st["astra_strategy_" + str(s["strategy"])].append(1)
    arms = [x for x in ORDER if x in rew]
    items = sorted(set.intersection(*[set(rew[x]) for x in arms]))
    rng = np.random.default_rng(0)
    rep = {"items": len(items), "arms": {}, "contrasts": {}}

    def boot(d):
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        return [round(float(d.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]

    for x in arms:
        st = stats[x]
        row = {"reward": round(float(np.mean([np.mean(rew[x][i]) for i in items])), 4),
               "games": int(sum(len(rew[x][i]) for i in items))}
        for k in ["deal", "walk", "buyer_quit", "seller_quit", "price_share", "rounds", "fallback", "bare_quote"]:
            if st[k]:
                row[k] = round(float(np.mean(st[k])), 3)
        row.update({k: len(v) for k, v in sorted(st.items()) if k.startswith("astra_strategy_")})
        rep["arms"][x] = row
        print(f"   {x:16s} " + "  ".join(f"{k} {v}" for k, v in row.items()))
    for tag, pairs in ((("primary", RERUN_PRIMARY), ("secondary", RERUN_SECONDARY)) if a.rerun
                       else (("primary", PRIMARY), ("secondary", SECONDARY))):
        for p, q in pairs:
            if p in rew and q in rew:
                d = np.array([np.mean(rew[p][i]) - np.mean(rew[q][i]) for i in items])
                rep["contrasts"][f"{p}-{q}"] = {"kind": tag, "reward": boot(d)}
                print(f"   [{tag}] {p} - {q}: {rep['contrasts'][f'{p}-{q}']['reward']}")
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
