#!/usr/bin/env python
"""English progress deck for the BPG buyer (2026-09-30), plain style of the 2026-08-17 deck.

White slides, a light title bar with a thin divider, bullet text, editable tables and a few
native (editable) charts.  All numbers come from docs/shared/2026-09-30_BPG阶段总报告_CN.md
and the run directories it cites.  The script estimates text heights and warns when a block
would run past the bottom of the slide (there is no renderer on the server).
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = Path("docs/presentations_final/cross_environment/2026-10-10_20_bpg_progress_report_editable_en.pptx")

INK = RGBColor(0x11, 0x18, 0x27)
MUTED = RGBColor(0x4B, 0x55, 0x63)
BAR = RGBColor(0xF7, 0xF9, 0xFC)
RULE = RGBColor(0xCE, 0xD8, 0xE4)
HEAD = RGBColor(0xF2, 0xF4, 0xF7)
BLUE = RGBColor(0x1F, 0x5A, 0x85)
RED = RGBColor(0xA8, 0x41, 0x3A)
AMBER = RGBColor(0xB7, 0x79, 0x1F)
GREY = RGBColor(0x9A, 0xA3, 0xAE)
GREEN = RGBColor(0x2D, 0x75, 0x49)

W, H = 13.333, 7.5
LEFT, WIDTH, BOTTOM = 0.55, 12.2, 7.2
WARNINGS = []

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


# ------------------------------------------------------------------ text helpers
def text_height(paragraphs, width_in, size):
    """Rough height (in) of wrapped text: Calibri averages ~0.5 em per character."""
    char_w = size / 72 * 0.5
    per_line = max(1, int(width_in / char_w))
    lines = sum(max(1, math.ceil(len(re.sub(r"\*\*", "", p)) / per_line)) for p in paragraphs)
    return lines * size * 1.2 / 72 + len(paragraphs) * size * 0.35 / 72 + 0.1


def check(slide_no, what, bottom):
    if bottom > BOTTOM + 0.01:
        WARNINGS.append(f"slide {len(prs.slides)}: {what} ends at {bottom:.2f} in (> {BOTTOM})")


def add_runs(p, text, size, color=INK, bold=False):
    """'**bold**' segments become bold runs."""
    for i, part in enumerate(re.split(r"\*\*", text)):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        r.font.size = Pt(size)
        r.font.bold = bold or (i % 2 == 1)
        r.font.color.rgb = color


def set_bullet(p, level, char=None):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(0.3 + 0.3 * level))))
    pPr.set("indent", str(int(-Inches(0.25))))
    bf = etree.SubElement(pPr, qn("a:buFont"))
    bf.set("typeface", "Arial")
    bc = etree.SubElement(pPr, qn("a:buChar"))
    bc.set("char", char or ("•" if level == 0 else "–"))


def textbox(slide, x, y, w, h, items, size=20, color=INK, bullets=True, space=6, anchor=MSO_ANCHOR.TOP):
    """items: str or (level, str).  Returns the estimated bottom (in)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    plain = []
    for i, it in enumerate(items):
        level, text = it if isinstance(it, tuple) else (0, it)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        if bullets and text:
            set_bullet(p, level)
        add_runs(p, text, size - 2 * level, color)
        plain.append(("    " * level) + text)
    return y + text_height(plain, w - 0.35, size)


def numbered(slide, x, y, w, h, items, size=20, space=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.4))))
        pPr.set("indent", str(int(-Inches(0.4))))
        an = etree.SubElement(pPr, qn("a:buAutoNum"))
        an.set("type", "arabicPeriod")
        add_runs(p, text, size)
    return y + text_height(items, w - 0.45, size)


def new_slide(title):
    if len(title) * 28 / 72 * 0.5 > WIDTH - 0.3:
        WARNINGS.append(f"title too long for one line: {title!r}")
    s = prs.slides.add_slide(BLANK)
    band = s.shapes.add_textbox(Inches(LEFT), Inches(0.28), Inches(WIDTH), Inches(0.62))
    band.fill.solid()
    band.fill.fore_color.rgb = BAR
    tf = band.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.12)
    add_runs(tf.paragraphs[0], title, 28, INK)
    rule = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(LEFT), Inches(0.96), Inches(WIDTH), Inches(0.02))
    rule.fill.solid()
    rule.fill.fore_color.rgb = RULE
    rule.line.fill.background()
    return s


def table(slide, x, y, col_w, rows, size=14, header=True, row_h=None):
    """rows[0] is the header.  Column widths in inches.  Returns the estimated bottom (in)."""
    n_r, n_c = len(rows), len(rows[0])
    heights = []
    for r in rows:
        lines = max(max(1, math.ceil(len(re.sub(r"\*\*", "", str(c))) / max(1, int((cw - 0.2) / (size / 72 * 0.5)))))
                    for c, cw in zip(r, col_w))
        heights.append(row_h or (lines * size * 1.2 / 72 + 0.14))
    gf = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(sum(col_w)), Inches(sum(heights)))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for child in list(tblPr):
        if child.tag == qn("a:tableStyleId"):
            tblPr.remove(child)
    sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"      # "No Style, Table Grid": thin grid, no banding
    tblPr.set("firstRow", "1" if header else "0")
    tblPr.set("bandRow", "0")
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, r in enumerate(rows):
        tbl.rows[i].height = Inches(heights[i])
        for j, val in enumerate(r):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            cell.fill.fore_color.rgb = HEAD if (header and i == 0) else RGBColor(0xFF, 0xFF, 0xFF)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            add_runs(p, str(val), size, INK, bold=(header and i == 0))
    return y + sum(heights)


def note(slide, x, y, w, text, size=14, color=MUTED):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.5))
    tb.text_frame.word_wrap = True
    add_runs(tb.text_frame.paragraphs[0], text, size, color)
    return y + text_height([text], w, size)


def style_series(s, color, width=2.25, dash=None, marker=True):
    s.format.line.color.rgb = color
    s.format.line.width = Pt(width)
    if dash:
        s.format.line.dash_style = dash
    s.smooth = False
    if marker:
        s.marker.style = XL_MARKER_STYLE.CIRCLE
        s.marker.size = 6
        s.marker.format.fill.solid()
        s.marker.format.fill.fore_color.rgb = color
        s.marker.format.line.color.rgb = color


def line_chart(slide, x, y, w, h, cats, series, ymin, ymax, major, fmt, xtitle, ytitle):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals, *_ in series:
        cd.add_series(name, vals, number_format=fmt)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.size = Pt(12)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = ymin, ymax, major
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
    va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    va.has_title = True
    va.axis_title.text_frame.text = ytitle
    va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    ca = ch.category_axis
    ca.has_title = True
    ca.axis_title.text_frame.text = xtitle
    ca.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    for s, (_, _, color, *rest) in zip(ch.plots[0].series, series):
        style_series(s, color, *(rest or []))
    return ch


def bar_chart(slide, x, y, w, h, cats, vals, colors, fmt, vmin, vmax, major):
    """Horizontal bars, first category at the top."""
    cd = CategoryChartData()
    cd.categories = list(reversed(cats))
    cd.add_series("value", list(reversed(vals)), number_format=fmt)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.size = Pt(12)
    ch.has_legend = False
    plot = ch.plots[0]
    plot.gap_width = 55
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(12)
    for pt, c in zip(plot.series[0].points, reversed(colors)):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = vmin, vmax, major
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
    va.tick_labels.number_format = fmt.replace("000", "0") if fmt.startswith("0.") else fmt
    va.tick_labels.number_format_is_linked = False
    return ch


# ------------------------------------------------------------------ slides
def s01_title():
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Inches(0.67), Inches(0.9), Inches(12.0), Inches(1.0))
    add_runs(tb.text_frame.paragraphs[0], "BPG Negotiation Buyer: Progress Report", 40, INK, bold=True)
    textbox(s, 0.67, 2.3, 12.0, 3.5, [
        "Belief → Planner → Generator: a buyer that separates guessing the opponent, deciding, and talking",
        "Evaluated on Simple_Env (AmazonHistoryPrice), AgenticPay and NegotiationArena",
        "Covers all work since the switch to the principled BPG framework (Sep 29 – Oct 9, 2026)",
        "Terms are explained where they first appear; a glossary is at the end",
    ], size=22, space=10)
    note(s, 0.67, 6.4, 12.0, "October 10, 2026  ·  times are UTC", 16)


def s02_summary():
    s = new_slide("One-minute summary")
    b = numbered(s, LEFT, 1.25, WIDTH, 5.8, [
        "We built an LLM buyer that separates **guessing the seller's limit (belief)**, **deciding the offer (planner)** "
        "and **talking (generator)**: BPG. We tested it on Simple_Env and AgenticPay, and reproduced Opponent Simulation (OS).",
        "The most reliable gain comes from **planning offers with a seller-response model learned from data**: +0.395 over a "
        "single LLM and +0.401 over end-to-end RL at the same budget (Simple_Env), +27.2 BuyerScore (AgenticPay), and more "
        "than +0.4 over our OS reproduction.",
        "The belief **gets more accurate as the dialogue goes on** and the planner uses it well: with the same planner, "
        "**a more accurate belief gives a higher score** (E1; each 0.01 less error ≈ +0.02). Accuracy is the bottleneck: "
        "a **reader of the seller's words** cut belief error by 15% and raised the score by **+0.042** (significant).",
        "**Wording** raises acceptance by ~5 points per turn at the same price, but not the final score; RL on the wording did not help.",
        "**AgenticPay, multi-seller**: one planner per buyer did not help overall; pricing the risk of below-minimum quotes "
        "(E4) cut such deals from 12 to 4 but softened bargaining (+3.2, n.s.).",
        "**OS vs us**: BPG beats our OS reproduction on Simple_Env (+0.36 to +0.46) and on NegotiationArena with a private "
        "seller cost (+2.3 / +1.3 points). Our model predicts outcomes more accurately than OS's LLM simulator, but putting it "
        "inside OS's search adds little: the gain comes from planning.",
        "**Across games**: a second hidden variable (seller toughness) improved the belief offline but not the score online "
        "(−0.039, n.s.). Memory helps every buyer on NegotiationArena, not BPG on Simple_Env.",
    ], size=15, space=6)
    check(2, "summary", b)


def s03_task():
    s = new_slide("The task and how it is scored")
    b = textbox(s, LEFT, 1.2, WIDTH, 2.4, [
        "Two LLMs haggle over one item. The buyer knows its **budget** (the most it will pay); the seller knows its "
        "**cost** (the least it will accept). Neither sees the other's limit; each infers it from offers and words.",
        "Example (beauty_29, from the RLVR paper): list price $70, buyer budget **B = $56**, seller cost **C = $23.24**.",
        "**Reward = (B − deal price) / (B − C)**: the share of the negotiable range ($32.76 here) the buyer keeps. "
        "Deal at $40 → 0.49; at $30 → 0.79; at cost → 1. No deal → 0. Offer above budget or broken format → −1.",
    ], size=17, space=6)
    b = table(s, LEFT, b + 0.1, [2.1, 5.0, 2.8, 2.3], [
        ["Environment", "What it is", "Paper we align with", "Model"],
        ["Simple_Env", "AmazonHistoryPrice, 930 items; one buyer, one seller; at most 6 rounds; score = reward above",
         "RLVR (arXiv 2604.09855)", "Qwen3-30B-A3B, both sides"],
        ["AgenticPay", "111 tasks, incl. multi-buyer, multi-seller, multi-product; at most 20 rounds; score = BuyerScore (0–100)",
         "AgenticPay (arXiv 2602.06008)", "Qwen3-14B, thinking off"],
        ["NegotiationArena", "OS paper's buy/sell game, seller cost made private; same seller for 20 games (R) or a "
         "fresh one every game (S)", "Opponent Simulation, OS (arXiv 2602.19309)", "Qwen3-30B-A3B, both sides"],
    ], size=13)
    b = note(s, LEFT, b + 0.1, WIDTH, "Simple_Env test set (\"first-128 × 4\"): the first 128 items of the data file, 4 games "
             "each = 512 games; training uses the other 802 items.", 13)
    check(3, "task", b)


def s04_framework():
    s = new_slide("The BPG framework: one buyer, three modules")
    b = table(s, LEFT, 1.2, [4.05, 4.05, 4.1], [
        ["Belief: where is the seller's limit?", "Planner: what to offer, or accept?", "Generator: how to say it?"],
        ["A probability distribution over the seller's floor price, updated with Bayes' rule after every seller message. "
         "The LLM reads what the seller says; a calibrated statistical model combines the evidence.",
         "A seller-response model predicts P(accept / counter / walk away) for any offer. The planner picks the offer "
         "plan with the highest expected score.",
         "The LLM writes the words only. Code writes the price and the action into the message, so the LLM cannot "
         "change them (\"action lock\")."],
    ], size=15)
    b = textbox(s, LEFT, b + 0.25, WIDTH, 3.0, [
        "**Seller-response model**: a statistical model fitted on past games. Looking back, it tells the belief what a "
        "seller reaction means; looking ahead, it predicts reactions for the planner.",
        "**Decision-theoretic (DT) planner**: math only, no LLM. It enumerates offer plans and scores each with the "
        "response model.",
        "**LLM planner**: an LLM reads the belief and a table of predicted reactions, then picks the offer. "
        "This is the part we train with RL.",
        "**Baseline, \"monolithic\" LLM**: one LLM thinks, talks and sets the price in a single pass.",
    ], size=18, space=8)
    check(4, "framework", b)


def s05_claims():
    s = new_slide("Three claims and where they stand")
    b = table(s, LEFT, 1.2, [0.7, 4.0, 2.6, 4.9], [
        ["", "In plain words", "Status", "Key evidence"],
        ["C1", "The guess of the seller's limit becomes more accurate as the dialogue goes on, and its stated confidence "
               "can be trusted", "Holds offline; biased low in long games",
         "Error (CRPS) falls 0.114 → 0.057; offline, \"80% sure\" intervals hold the truth 71–77%. Online, misses are "
         "one-sided: from the 5th decision on, the true limit is above the 90% quantile 42% of the time"],
        ["C2", "The planner makes good use of the belief", "Holds (E1 dose-response); bottleneck is accuracy",
         "Each doubling of belief noise −0.018 (significant); full vs frozen +0.046; reader: error −15%, score +0.042"],
        ["C3", "Separating deciding from talking gives better prices and better language",
         "Price half holds; wording only per turn",
         "Split vs single LLM +0.087; same RL budget +0.401; wording +5 pts per turn, no gain in final score or from RL"],
    ], size=15)
    b = textbox(s, LEFT, b + 0.3, WIDTH, 2.0, [
        "**How to read the numbers.** \"+0.198 [+0.121, +0.273]\" is a difference and its 95% confidence interval, "
        "obtained by resampling the test items thousands of times (bootstrap).",
        "If the whole interval is on one side of 0 we call the difference **significant**; if it crosses 0, there is no "
        "detectable difference. Comparisons are **paired**: both methods on the same items, subtracted item by item.",
    ], size=17, space=8)
    check(5, "claims", b)


def s06_belief():
    s = new_slide("Result 1: the belief improves and helps, but modestly")
    b = textbox(s, LEFT, 1.25, 5.7, 5.8, [
        "**Offline** (Simple_Env, 1,751 held-out games): the belief's error (CRPS) falls from 0.114 to 0.057; \"80% sure\" "
        "intervals hold the truth 71–77% of the time. Asking the LLM directly fails (19–43%).",
        "**Online, other sellers** (begging / insulting / unyielding personas, model fitted on the neutral seller only): "
        "updating beats a frozen opening guess under every seller, **+0.034 [+0.016, +0.053]** pooled, and cuts walk-aways "
        "by 4 (neutral) to 12 points (unyielding).",
        "**AgenticPay**: updating leaves the buyer's score unchanged (−0.5) but raises GlobalScore by +6.3.",
        "**Headroom**: given the true limit, the planner gains +0.198 (Simple_Env) and +7.3 (AgenticPay); our belief captures "
        "only part of it.",
    ], size=15, space=8)
    check(6, "belief", b)
    line_chart(s, 6.45, 1.25, 6.3, 4.9, [str(k) for k in range(7)], [
        ("Opening guess only", [0.114, 0.114, 0.114, 0.116, 0.118, 0.133, 0.158], GREY),
        ("Our belief (actions + words)", [0.114, 0.105, 0.095, 0.088, 0.079, 0.064, 0.057], BLUE, 3.0),
        ("LLM states it directly", [0.235, 0.218, 0.194, 0.172, 0.123, 0.123, 0.138], RED),
    ], 0.04, 0.24, 0.05, "0.00", "Seller messages seen so far", "CRPS (lower is better)")


def s06b_e1():
    s = new_slide("E1: a more accurate belief gives a higher score")
    bar_chart(s, LEFT, 1.2, 6.6, 5.0, [
        "Frozen at the opening guess (error 0.056)", "Actions only (0.052)", "Full belief (0.050)",
        "Noisy oracle, σ = 0.20 (0.041)", "Noisy oracle, σ = 0.10 (0.024)", "Noisy oracle, σ = 0.05 (0.012)",
        "True limit (0.002)",
    ], [0.543, 0.567, 0.589, 0.586, 0.619, 0.656, 0.666], [BLUE, BLUE, BLUE, GREY, GREY, GREY, AMBER],
        "0.000", 0.4, 0.7, 0.1)
    note(s, LEFT, 6.3, 6.6, "Simple_Env, first-128 × 4 = 512 games per arm; same planner, generator and seller model; only "
         "the belief differs. Error = pinball loss of the 10/50/90% quantiles vs the true limit.", 12)
    b = textbox(s, 7.35, 1.3, 5.4, 5.8, [
        "**Noisy oracle**: the true limit plus noise of a known size, fixed per item, so belief accuracy is controlled.",
        "**Pre-registered test**: each doubling of σ costs **−0.018 [−0.028, −0.008]**, significant: a causal dose-response.",
        "Full belief − frozen: **+0.046 [+0.011, +0.082]**; true limit − full: **+0.077 [+0.032, +0.123]**.",
        "Fit on the noisy arms: score = 0.675 − 2.16 × error. The real beliefs sit on or above this line, so the planner "
        "uses them as well as a calibrated belief of equal accuracy.",
        "**Bottleneck**: the full belief's error is only 11% below the prior's; each 0.01 less error ≈ +0.02 score.",
    ], size=14, space=6)
    check(7, "e1", b)


def s06c_reader():
    s = new_slide("Raising belief accuracy: reading the seller's words (Oct 9)")
    b = table(s, LEFT, 1.2, [4.4, 1.4, 1.8, 2.3, 2.3], [
        ["Belief (Simple_Env, 512 games each)", "Score", "Belief error", "Error vs baseline", "Score vs baseline"],
        ["Full belief (baseline)", "0.568", "0.0499", "—", "—"],
        ["+ reader", "0.597", "0.0432", "−0.0068 [−0.0088, −0.0049]", "+0.029 [+0.000, +0.059]"],
        ["+ per-turn calibration", "0.566", "0.0504", "+0.0005 [−0.0008, +0.0018]", "−0.002 [−0.033, +0.028]"],
        ["**+ both (pre-registered)**", "**0.610**", "**0.0425**", "**−0.0074 [−0.0097, −0.0053]**", "**+0.042 [+0.006, +0.077]**"],
    ], size=13)
    b = textbox(s, LEFT, b + 0.2, WIDTH, 3.6, [
        "**Reader**: a TF-IDF classifier of the seller's reply (\"is our offer already above your cost?\"), added to the "
        "belief as one more likelihood factor. All settings chosen on validation items only.",
        "**Pre-registered test holds**: belief error −15%, all of it from the reader. The score also rises (+0.042, "
        "significant; not the primary test). This run's baseline is 0.021 below E1's; against E1 the gain matches the E1 line.",
        "**Calibration does not help**: validation picked sharper beliefs (×1.3–1.5), not wider. The misses are one-sided: "
        "the true limit is above the 90% quantile 18% of the time at the first decision and 42% from the fifth on (median "
        "−0.14). The belief is biased low when sellers hold firm, which widening cannot fix; the reader halves the late bias.",
        "The fine-tuned 30B reader is not better on validation (0.0961 vs 0.0947), so it is not tested online.",
    ], size=14, space=6)
    check(8, "reader", b)


def s07_planner():
    s = new_slide("Result 2: the planner brings large gains")
    b = table(s, LEFT, 1.25, [8.7, 3.5], [
        ["Comparison", "Gain [95% CI]"],
        ["Planner with a seller-response model vs a single LLM that decides and talks (Simple_Env, reward 0–1)",
         "+0.395 [+0.306, +0.484]"],
        ["Same RL budget: BPG (train the planner) vs end-to-end RL of a single LLM (Simple_Env)", "+0.401 [+0.353, +0.447]"],
        ["Planning with the seller model vs accepting the seller's ask (AgenticPay, BuyerScore 0–100)", "+27.2 [+22.4, +32.0]"],
        ["Our full method vs OS, reproduced on Simple_Env (repeated games / from scratch)", "+0.401 / +0.446"],
    ], size=16)
    b = textbox(s, LEFT, b + 0.35, WIDTH, 2.4, [
        "Lesson learned: the planner exploits errors in its seller model. Refitting the model on the planner's own games "
        "fixed this (AgenticPay: +10.4).",
        "RL on the LLM planner adds little: +0.046 over the math-only planner in one run, +0.017 (not significant) in a rerun.",
    ], size=17, space=10)
    check(7, "planner", b)


def s08_simple():
    s = new_slide("Result 3: Simple_Env, RLVR protocol")
    bar_chart(s, LEFT, 1.25, 7.2, 5.0, [
        "Paper prompt, untrained (our run)", "Single LLM, end-to-end RL, same budget", "Paper: gpt-5.4-high, zero-shot",
        "BPG, no training", "BPG, trained planner", "Paper: RLVR-trained 30B",
    ], [-0.001, 0.210, 0.402, 0.565, 0.611, 0.766], [GREY, RED, AMBER, BLUE, BLUE, AMBER], "0.000", -0.1, 0.9, 0.2)
    note(s, LEFT, 6.35, 7.2, "Blue: ours. Amber: reported in the paper. first-128 × 4 = 512 games, Qwen3-30B-A3B on both sides.", 12)
    b = textbox(s, 8.0, 1.45, 4.75, 5.5, [
        "Without any training, BPG (0.565) beats every zero-shot model in the paper.",
        "With the planner trained: 0.611 (its edge over 0.565 did not hold up in a rerun). RLVR's trained model: 0.766.",
        "With the same number of RL games, a single LLM trained end to end reaches only 0.210 (still improving).",
        "RL on the wording (price locked) did not help: −0.014 end to end.",
    ], size=16, space=10)
    check(8, "simple", b)


def s09_agenticpay():
    s = new_slide("Result 4: AgenticPay, paper version, Qwen3-14B")
    b = table(s, LEFT, 1.25, [5.0, 1.8, 1.9, 1.6, 1.9], [
        ["Buyer (111 tasks)", "BuyerScore", "GlobalScore", "Deal rate", "Negative score"],
        ["Native Qwen3-14B buyer (thinking off)", "38.7", "53.3", "70.3%", "36 tasks"],
        ["Paper-reported Qwen3-14B", "47.6", "63.9", "79.3%", "—"],
        ["BPG, belief frozen at the opening guess", "75.1", "68.9", "100%", "4 tasks"],
        ["**BPG, belief updated every round**", "**74.7**", "**75.3**", "**99.1%**", "**3 tasks**"],
    ], size=16)
    b = textbox(s, LEFT, b + 0.35, WIDTH, 3.0, [
        "**BPG − native = +36.0 [+29.7, +42.0]** BuyerScore over the 111 tasks; mostly from planning (+27.2).",
        "**Seller swapped to Qwen3-30B-A3B, no refitting**: BPG − native = **+38.5 [+32.2, +45.0]**, so the advantage carries over.",
        "Multi-seller tasks: one belief and one planner per buyer across all its sellers did not help overall (next slide).",
        "Given the true seller limit, the buyer scores +7.3 [+1.1, +13.7] more than with our belief (55 single-seller tasks).",
        "BuyerScore = 0.99^(round − 1) × (30 + 55 × buyer's share of the negotiable range + 15); about −2.6 for no deal. "
        "The paper's Qwen3-14B number cannot be reproduced exactly here.",
    ], size=15, space=6)
    check(9, "agenticpay", b)


def s09b_ap_joint():
    s = new_slide("AgenticPay: one planner per buyer across all its sellers")
    b = table(s, LEFT, 1.2, [4.6, 1.8, 1.8, 2.2, 2.2], [
        ["Buyer (56 multi-seller tasks × 2 runs)", "BuyerScore", "SellerScore", "Deal below seller min",
         "BuyerScore, valid games"],
        ["Per-thread BPG (baseline)", "75.4", "63.5", "0 / 112", "75.4"],
        ["One belief + planner per buyer", "73.5", "61.5", "3 / 112", "75.6"],
        ["  + safety floor (30% quantile)", "71.0", "58.7", "5 / 112", "—"],
        ["  + seller model refitted on own games", "**77.2**", "45.3", "**11 / 112**", "**86.6**"],
        ["  + both (pre-registered main arm)", "73.5", "46.7", "13 / 112", "84.2"],
    ], size=14)
    b = textbox(s, LEFT, b + 0.3, WIDTH, 3.2, [
        "**Pre-registered result**: both changes vs per-thread BPG = −1.88 [−9.55, +5.42], not significant.",
        "Every deal below a seller's minimum came from the **seller quoting** below its minimum and us accepting. Our "
        "belief assumes asks never fall below the minimum, so a floor built on it never triggered (0 of 224 games).",
        "The refit makes the planner bargain much harder: +25.6 [+21.0, +29.7] on parallel tasks and 86.6 vs 75.6 on valid "
        "games, but pressed sellers quote below their minimum more often (3 → 11), which the benchmark scores as a buyer failure.",
    ], size=15, space=8)
    check(10, "ap joint", b)


def s09c_e4():
    s = new_slide("E4: pricing the risk of below-minimum quotes (AgenticPay)")
    b = table(s, LEFT, 1.2, [4.6, 1.6, 1.6, 1.6, 1.6, 1.2], [
        ["Buyer (56 multi-seller tasks × 2 runs)", "BuyerScore", "SellerScore", "GlobalScore", "Below-min deals",
         "Valid games"],
        ["Per-thread BPG (baseline)", "72.9", "64.6", "79.5", "1 / 112", "73.6"],
        ["One planner per buyer + refit", "77.5", "45.2", "57.8", "12 / 112", "86.9"],
        ["  + risk that pressure causes a below-min quote", "76.1", "58.3", "79.3", "**4 / 112**", "79.0"],
    ], size=14)
    b = textbox(s, LEFT, b + 0.3, WIDTH, 3.6, [
        "**Risk model**: P(the seller's current ask is already below its minimum), logistic, held-out AUC 0.84; the "
        "planner prices it in before accepting.",
        "**Pre-registered test** (risk arm − baseline): **+3.21 [−1.26, +7.52]**, not significant; parallel tasks "
        "+15.30 [+9.11, +21.30]; sequential tasks +1.20.",
        "Below-minimum deals fall by two-thirds (12 → 4) and GlobalScore returns to baseline, but the planner also bargains "
        "less hard (valid-game score 86.9 → 79.0), so most of the refit's gain is given back.",
        "Keeping both needs a sharper detector of bad quotes, for example from the seller's words. The mechanism was found on "
        "these 56 test tasks, so E4 is optimistic.",
    ], size=15, space=8)
    check(12, "e4", b)


def s10_os():
    s = new_slide("Problem 1: clear overlap with Opponent Simulation")
    b = textbox(s, LEFT, 1.25, WIDTH, 5.8, [
        "**OS** (arXiv 2602.19309): an LLM simulates the opponent; the agent drafts N candidate strategies, simulates each "
        "one to the end of the game, and plays the best. The opponent model keeps adapting across games.",
        "**Our strongest component is the same idea**: a learned opponent (seller-response) model plus planning over "
        "candidate offers.",
        "**What still differs**:",
        (1, "OS adapts across 20 repeated games against the same opponent; we update within a single game, which is the "
            "setting of Simple_Env and AgenticPay, where every game has a new opponent."),
        (1, "Our belief is a calibrated Bayesian posterior built from LLM-extracted evidence, not an LLM simulator."),
        (1, "Actions are locked by code; the opponent model is refitted on the planner's own games, which shrinks the blind "
            "spots the planner would otherwise exploit."),
        "**But** the headline \"model the opponent and plan with it\" is already published.",
    ], size=17, space=8)
    check(11, "os", b)


def grouped_bar_chart(slide, x, y, w, h, cats, series, fmt, vmin, vmax, major):
    cd = CategoryChartData()
    cd.categories = list(reversed(cats))
    for name, vals, _ in series:
        cd.add_series(name, list(reversed(vals)), number_format=fmt)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.size = Pt(12)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(11)
    for ser, (_, _, color) in zip(plot.series, series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = color
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = vmin, vmax, major
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0.0", False
    return ch


def s10b_os_results():
    s = new_slide("OS reproduced on Simple_Env: repeated vs from scratch")
    grouped_bar_chart(s, LEFT, 1.2, 6.4, 5.0, ["LLM baseline", "OS (LLM simulates the seller)", "OS framework + our belief",
                                               "BPG (our full method)"],
                      [("Same seller, 20 games in a row (R)", [0.015, 0.153, 0.142, 0.554], BLUE),
                       ("Every game from scratch (S)", [0.042, 0.144, 0.114, 0.590], GREY)], "0.00", 0.0, 0.7, 0.2)
    note(s, LEFT, 6.3, 6.4, "32 items × 20 games × 4 buyers × 2 settings; Qwen3-30B-A3B on both sides; mean reward.", 12)
    b = textbox(s, 7.15, 1.3, 5.6, 5.8, [
        "**Our belief vs OS's LLM simulator, inside the same OS framework**: no difference (R −0.011, S −0.031). "
        "The bottleneck there is the LLM-written candidates, which are mostly too high.",
        "**BPG vs OS**: +0.401 (R), +0.446 (S), almost all from our planner.",
        "**OS learns across games** (last 5 − first 5 = +0.061, significant), reproducing its main claim.",
        "**BPG with memory**: last 5 − first 5 = −0.120 on these 32 items, but −0.056 / −0.004 over all 128 items in two "
        "runs; see Problem 4.",
    ], size=15, space=8)
    check(12, "os results", b)


def s10c_arena():
    s = new_slide("OS on NegotiationArena, seller cost private: R vs S")
    grouped_bar_chart(s, LEFT, 1.2, 6.4, 5.0, ["LLM buyer (OS base policy)", "OS (LLM simulates the seller)",
                                               "OS candidates + our model", "BPG, model refitted on Arena",
                                               "BPG, Simple_Env model as is"],
                      [("Same seller, 20 games in a row (R)", [17.38, 19.21, 20.54, 21.53, 20.34], BLUE),
                       ("Every game from scratch (S)", [16.11, 17.27, 17.95, 18.62, 15.89], GREY)], "0.0", 0.0, 26.0, 5.0)
    note(s, LEFT, 6.3, 6.4, "32 sellers (cost 21–57) × 20 games × 5 buyers × 2 settings; buyer reward = 63 − price (ZUP).", 12)
    b = textbox(s, 7.15, 1.3, 5.6, 5.8, [
        "**BPG − OS**: +2.32 [+1.13, +3.58] (R), +1.35 [+0.26, +2.45] (S), with ~3 vs ~13 model calls per game.",
        "**Our model vs OS's LLM simulator, same OS search**: +1.33 [−0.00, +2.69] (R), +0.68 (S), not significant. Its "
        "predicted rewards are far more accurate (mean abs. error 0.85 vs 2.06 in R; OS overestimates by 1.6–2.5).",
        "**Memory helps every buyer here** (BPG R − S = +2.9); OS improves across games (+2.05).",
        "**Caveat**: sellers state their own cost in 98.7% of fresh games, so this mostly tests bidding, not guessing.",
    ], size=14, space=8)
    check(13, "arena", b)


def s11_ap_problem():
    s = new_slide("Problem 2: latest AgenticPay rewards contract handling")
    b = textbox(s, LEFT, 1.25, WIDTH, 5.8, [
        "**Latest AgenticPay (multi-attribute contracts)**: the gain over direct prompting came mainly from contract "
        "extraction, the adapter and the validator, that is, from handling the protocol correctly, not from our hypothesis.",
        "**Paper version (price only, no contracts)**: the belief does help:",
        (1, "Planning with the belief and the seller model vs simply accepting the seller's ask: +27.2 [+22.4, +32.0] BuyerScore"),
        (1, "Updating the belief every round: +6.3 [+2.9, +9.9] GlobalScore, with the buyer's score unchanged (−0.5)"),
        (1, "Protocol handling (exact acceptance written by code): +8.8 [+2.5, +15.5]"),
        "**Remaining gap**: our belief still falls short of the real one.",
        (1, "Simple_Env: the true seller limit beats our belief by +0.152 [+0.073, +0.228]."),
        (1, "AgenticPay: the true seller limit beats our belief by +7.3 [+1.1, +13.7]."),
    ], size=17, space=6)
    check(14, "ap problem", b)


def s11b_seller_shift():
    s = new_slide("Problem 3: is the opponent model tied to one seller?")
    b = textbox(s, LEFT, 1.25, WIDTH, 5.8, [
        "Our model is fitted to one specific seller, so it may carry many priors about that seller. We tested other sellers:",
        (1, "**AgenticPay**, seller swapped from Qwen3-14B to Qwen3-30B-A3B, no refitting: BPG keeps its full advantage "
            "(+38.5 vs +36.0)."),
        (1, "**Simple_Env**, tougher seller personas: every buyer scores lower (BPG 0.594 → 0.509 / 0.326 / 0.072; RLVR "
            "reports 0.766 → 0.695 / 0.499 / 0.117)."),
        (1, "Refitting on 128 games with the new seller does not help (+0.005); updating the belief in-game does (+0.034)."),
        (1, "**NegotiationArena** (sellers open just above their cost): without refitting, BPG reads an ask of 60–65 as a "
            "cost near 36 and closes no deal with sellers whose cost is above 50 (fresh games). Refitting on 512 games "
            "with other sellers fixes it: +2.7 (S), +1.2 (R)."),
        "So the model transfers when the new seller prices like the old one; when the pricing style differs, a small "
        "refit on games with that kind of seller is needed.",
    ], size=16, space=8)
    check(15, "seller shift", b)


def s11c_repeated():
    s = new_slide("Problem 4: repeated play against the same seller")
    b = textbox(s, LEFT, 1.25, WIDTH, 5.8, [
        "With memory of earlier games, BPG did slightly worse on items 0–31 (−0.120; rerun −0.103), not on items 32–127 "
        "(−0.035; rerun +0.028). Where it happens:",
        (1, "Mainly our own doing: once the belief is sharp, the planner opens close to the seller's limit (0.32 → 0.46–0.55 "
            "of budget) and walk-aways rise (0.19 → 0.28–0.36). With buyer-only memory, −0.067 [−0.134, −0.005] vs no memory."),
        (1, "A seller that remembers us also raises its opening ask (0.76 → 1.01 of budget), a smaller effect."),
        "Three fixes did not reach significance:",
        (1, "Discounting earlier games' evidence: +0.047 [−0.014, +0.108] on 96 fresh items."),
        (1, "Refitting the seller model on 1,280 repeated games: +0.012 [−0.030, +0.057]."),
        (1, "Seller toughness as a second hidden variable: −0.039 [−0.089, +0.012] (128 items), although offline it cut "
            "late-game belief error by 24%."),
        "On NegotiationArena memory helps BPG (+2.9), so whether memory helps depends on the seller.",
    ], size=15, space=6)
    check(16, "repeated", b)


def s12_next():
    s = new_slide("Next steps")
    b = textbox(s, LEFT, 1.25, WIDTH, 5.8, [
        "**P0-1 Raise belief accuracy further** (C2 bottleneck): the reader joins the default belief; next, fix the low "
        "bias when sellers hold firm, letting \"no concession / same ask repeated\" push the estimate up in the likelihood.",
        "**P0-2 Final confirmation**: 5-fold cross-fitting over all 930 items, evaluate only the main claims, once "
        "(addresses test-set reuse).",
        "**P0-3 Another seller family** (non-Qwen): direct transfer and a 128-game refit; main claims should keep their sign.",
        "**P1** OS decomposition at equal compute (planner's best offer among OS's candidates); how many games a new "
        "seller needs (NegotiationArena, 0 / 32 / 128 / 512); detect below-minimum quotes from the seller's words (AgenticPay).",
        "**Dropped**: per-turn calibration, the cross-game toughness variable, the quantile safety floor, RL on wording, "
        "and the online 30B reader.",
    ], size=17, space=10)
    check(17, "next", b)


for build in (s01_title, s02_summary, s03_task, s04_framework, s05_claims, s06_belief, s06b_e1, s06c_reader,
              s07_planner, s08_simple, s09_agenticpay, s09b_ap_joint, s09c_e4, s10_os, s10b_os_results, s10c_arena, s11_ap_problem, s11b_seller_shift, s11c_repeated,
              s12_next):
    build()

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"saved {OUT} ({len(prs.slides)} slides)")
for w in WARNINGS:
    print("WARNING", w)
sys.exit(0)
