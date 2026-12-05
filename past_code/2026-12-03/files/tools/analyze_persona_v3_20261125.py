#!/usr/bin/env python
"""Tables for the v3 persona run (2026-11-25) and its comparison with persona_r0 (2026-11-24).

Run after tools/analyze_persona_20261124.py <v3 run> (which writes the per-persona analysis.json files).
Per persona and arm: reward, deal / walk / timeout rates, reward on deal, first offer, early-accept firing.
Within the v3 run: differences between arms (item-clustered bootstrap, all episodes).
Across runs (same 128 items, different runs): Z3 - Z, F3 - F, and the same arms OG / L3 as a drift check, plus
difference-in-differences (X3 - OG)_v3 - (X - OG)_r0.  Per-round walk rates.

Note: in v3 neutral has 4 rollouts per item, the other personas 2 (user, 2026-11-25 "Cut to 2 rollouts").
Item means are used everywhere, so this changes precision, not the estimand.

Usage: python tools/analyze_persona_v3_20261125.py runs/simple/concession_20261125/persona_v3_r0 \
           runs/simple/concession_20261124/persona_r0
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze_threshold_online_20261123 import boot  # noqa: E402

PERSONAS = ("neutral", "begging", "insulting", "unyielding")
V3 = {"OG": "og_narrator_v2", "Z3": "bpgCZ3", "F3": "bpgCF3", "L3": "bpgF_dt_reader"}
R0 = {"OG": "og_narrator_v2", "Z": "bpgCZ", "F": "bpgCF", "L3": "bpgF_dt_reader"}


def episodes(d: Path, arm: str):
    out = []
    f = d / f"{arm}_episodes.jsonl"
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        B = e["scenario"]["buyer_budget"]
        buyer = [t for t in e["transcript"] if t["role"] == "buyer"]
        prices = []
        for t in buyer:
            a = t.get("action")
            if isinstance(a, str):
                try:
                    import ast
                    a = ast.literal_eval(a)
                except Exception:
                    a = None
            if isinstance(a, dict) and a.get("price"):
                prices.append(a["price"] / B)
        early = any(((fr.get("bpg") or {}).get("plan") or {}).get("rationale", "").startswith("walk risk: accepting now")
                    for fr in (e.get("framework_trace") or []) if isinstance(fr, dict))   # the early-accept rule fired
        last_round = max(int(t["round"]) for t in e["transcript"]) if e["transcript"] else 0
        out.append(dict(item=e["scenario"]["item_id"], r=e["reward"], status=e["status"], first=prices[0] if prices else None,
                        early=bool(early), last_round=last_round))
    return out


def summary(eps):
    n = len(eps)
    deal = [e for e in eps if e["status"] == "deal"]
    firsts = [e["first"] for e in eps if e["first"] is not None]
    return {"n": n, "reward": round(float(np.mean([e["r"] for e in eps])), 3),
            "deal": round(len(deal) / n, 3), "walk": round(sum(e["status"] == "walk_away" for e in eps) / n, 3),
            "timeout": round(sum(e["status"] not in ("deal", "walk_away") for e in eps) / n, 3),
            "reward_on_deal": round(float(np.mean([e["r"] for e in deal])), 3) if deal else None,
            "first_offer_median": round(float(np.median(firsts)), 3) if firsts else None,
            "early_accept_rate": round(sum(e["early"] for e in eps) / n, 3)}


def per_round_walk(eps):
    reached, walked = defaultdict(int), defaultdict(int)
    for e in eps:
        for t in range(1, e["last_round"] + 1):
            reached[t] += 1
        if e["status"] == "walk_away":
            walked[e["last_round"]] += 1
    return {t: round(walked[t] / reached[t], 3) if reached[t] else None for t in range(1, 7)}


def item_means(eps):
    by = defaultdict(list)
    for e in eps:
        by[e["item"]].append(e["r"])
    return {k: float(np.mean(v)) for k, v in by.items()}


def diff(a, b):
    return boot({i: [a[i] - b[i]] for i in a if i in b})


def main():
    v3, r0 = Path(sys.argv[1]), Path(sys.argv[2])
    res = {"v3_run": str(v3), "r0_run": str(r0), "summary": {}, "per_round_walk": {}, "within_v3": {}, "across": {}}
    for p in PERSONAS:
        E3 = {k: episodes(v3 / p / "online", a) for k, a in V3.items()}
        E0 = {k: episodes(r0 / p / "online", a) for k, a in R0.items()}
        res["summary"][p] = {**{k: summary(v) for k, v in E3.items()}, **{f"{k} (r0)": summary(v) for k, v in E0.items()}}
        res["per_round_walk"][p] = {**{k: per_round_walk(v) for k, v in E3.items()},
                                    **{f"{k} (r0)": per_round_walk(v) for k, v in E0.items()}}
        M3 = {k: item_means(v) for k, v in E3.items()}
        M0 = {k: item_means(v) for k, v in E0.items()}
        res["within_v3"][p] = {"Z3 - OG": diff(M3["Z3"], M3["OG"]), "F3 - OG": diff(M3["F3"], M3["OG"]),
                               "F3 - Z3": diff(M3["F3"], M3["Z3"]), "Z3 - L3": diff(M3["Z3"], M3["L3"]),
                               "F3 - L3": diff(M3["F3"], M3["L3"]), "L3 - OG": diff(M3["L3"], M3["OG"])}
        did = lambda x3, x0: {i: M3[x3][i] - M3["OG"][i] - (M0[x0][i] - M0["OG"][i])  # noqa: E731
                              for i in M3[x3] if i in M3["OG"] and i in M0[x0] and i in M0["OG"]}
        res["across"][p] = {"Z3 - Z": diff(M3["Z3"], M0["Z"]), "F3 - F": diff(M3["F3"], M0["F"]),
                            "OG - OG(r0)": diff(M3["OG"], M0["OG"]), "L3 - L3(r0)": diff(M3["L3"], M0["L3"]),
                            "(Z3-OG) - (Z-OG)r0": boot({i: [v] for i, v in did("Z3", "Z").items()}),
                            "(F3-OG) - (F-OG)r0": boot({i: [v] for i, v in did("F3", "F").items()})}
    (v3 / "persona_v3_tables.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
