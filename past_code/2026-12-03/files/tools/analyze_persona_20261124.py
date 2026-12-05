#!/usr/bin/env python
"""Analyse the seller-persona test (2026-11-24): <run>/<persona>/online for each persona.

Per persona: the usual per-arm table and differences against OG and L3 (tools/analyze_threshold_online_20261123.py,
primary = all episodes, secondary = paired exclusion of rewritten episodes).  Across personas: each arm's drop from
the neutral seller (item mean under the persona minus item mean under neutral), and differences in drop between
arms, item-clustered bootstrap.  Also per-arm walk rate and first-offer level.

Usage: python tools/analyze_persona_20261124.py runs/simple/concession_20261124/persona_r0
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze_threshold_online_20261123 import NAMES, boot, load  # noqa: E402

PERSONAS = ("neutral", "begging", "insulting", "unyielding")


def item_means(eps):
    by = defaultdict(list)
    for (item, _), e in eps.items():
        by[item].append(e["r"])
    return {k: float(np.mean(v)) for k, v in by.items()}


def extra_stats(d: Path, arm: str):
    f = d / f"{arm}_episodes.jsonl"
    walk = first = n = 0
    firsts = []
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line); n += 1
        walk += e["status"] == "walk_away"
        B = e["scenario"]["buyer_budget"]
        bo = [t["action"]["price"] for t in e["transcript"]
              if t["role"] == "buyer" and isinstance(t.get("action"), dict) and t["action"].get("price")]
        if bo:
            firsts.append(bo[0] / B)
    return {"seller_walk_rate": round(walk / max(1, n), 3), "first_offer_over_B_median": round(float(np.median(firsts)), 3) if firsts else None}


def main():
    run = Path(sys.argv[1])
    res = {"run": str(run), "personas": {}}
    means = {}
    for p in PERSONAS:
        d = run / p / "online"
        if not d.exists():
            continue
        subprocess.run([sys.executable, str(ROOT / "tools/analyze_threshold_online_20261123.py"), str(d)],
                       check=True, stdout=subprocess.DEVNULL)
        a = json.loads((run / p / "analysis.json").read_text())
        for arm in NAMES:
            if (d / f"{arm}_episodes.jsonl").exists():
                a["arms"][NAMES[arm]].update(extra_stats(d, arm))
                means.setdefault(NAMES[arm], {})[p] = item_means(load(d, arm))
        res["personas"][p] = a
    drops = {}
    for arm, by_p in means.items():
        if "neutral" not in by_p:
            continue
        per_item = defaultdict(list)
        for p in PERSONAS[1:]:
            if p not in by_p:
                continue
            rows = {i: [by_p[p][i] - by_p["neutral"][i]] for i in by_p[p] if i in by_p["neutral"]}
            drops.setdefault(arm, {})[p] = boot(rows)
            for i, v in rows.items():
                per_item[i].append(v[0])
        drops.setdefault(arm, {})["combined"] = boot({i: [float(np.mean(v))] for i, v in per_item.items()})
    res["drop_from_neutral"] = drops

    def item_drop(arm, p):
        return {i: means[arm][p][i] - means[arm]["neutral"][i] for i in means[arm][p] if i in means[arm]["neutral"]}

    diffs = {}
    for x in means:
        for base in ("L3", "OG"):
            if x == base or base not in means or "neutral" not in means[x]:
                continue
            comb = defaultdict(list)
            for p in PERSONAS[1:]:
                if p in means[x] and p in means[base]:
                    dx, db = item_drop(x, p), item_drop(base, p)
                    rows = {i: [dx[i] - db[i]] for i in dx if i in db}
                    diffs.setdefault(f"drop {x} - drop {base}", {})[p] = boot(rows)
                    for i, v in rows.items():
                        comb[i].append(v[0])
            if comb:
                diffs[f"drop {x} - drop {base}"]["combined"] = boot({i: [float(np.mean(v))] for i, v in comb.items()})
    res["drop_differences"] = diffs
    (run / "persona_analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({"arms": {p: {k: (v["reward"], v.get("seller_walk_rate")) for k, v in a["arms"].items()}
                               for p, a in res["personas"].items()},
                      "drop_from_neutral": drops, "drop_differences": diffs}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
