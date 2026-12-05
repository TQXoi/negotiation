#!/usr/bin/env python
"""Editable English update deck of 2026-11-25, in the style of the 11-07 / 11-10 decks
(tools/build_wrapup_package_20261107.py): white slides, teal kicker, 27pt title over a thin blue rule, light boxes
with a coloured edge, blue takeaway bar, dark-header tables, Arial; Chinese speaker notes.

Numbers: SimpleEnv runs/simple/concession_20261125/persona_v3_r0 (design doc
docs/shared/2026-11-24_BPG让步骨架新结构与两基线_设计_CN.md §13; seller violation = share of episodes with an
intercepted below-cost seller turn) and the AgenticPay runs on the appendix slide.

Every text box and table cell is checked for fit with Liberation Sans metrics (metric-compatible with Arial) and
exact line spacing; a PNG preview of each slide is drawn with the same geometry (no LibreOffice on this server).
Run: /work5/qixint/miniconda3/envs/research/bin/python tools/build_bpg_update_deck_20261125.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT.parent/'2026-09-30_16_bpg_progress_report_editable_en_new.pptx'   # same base as the 11-07 deck
PPT = ROOT/'docs/presentations_final/cross_environment/2026-11-25_BPG_Update_FitFree_HarderSellers_EN.pptx'
PREVIEW = ROOT/'runs/deck_20261125_preview'
SCRIPT_MD = ROOT/'docs/shared/2026-11-25_BPG_update_talk_script_EN.md'
W, H = 13.3333333333, 7.5
INK = '111827'; BLUE = '2563EB'; TEAL = '0F766E'; AMBER = 'B45309'; MUTED = '64748B'; LIGHT = 'F1F5F9'
LINE = 'DCE3EC'; WHITE = 'FFFFFF'; RED = 'B42318'; TINT = 'EAF2FF'; GREEN = '15803D'
FONTDIR = Path('/usr/share/fonts/truetype/liberation')
FONT = {False: str(FONTDIR/'LiberationSans-Regular.ttf'), True: str(FONTDIR/'LiberationSans-Bold.ttf')}
METRIC = {b: ImageFont.truetype(FONT[b], 1000) for b in (False, True)}
DPI = 100
LEAD = 1.2          # exact line spacing = 1.2 x font size, in the file and in the checks


def width(s, size, bold=False):
    return METRIC[bold].getlength(s)*size/1000


def wrap(text, wpt, size, bold=False):
    lines = []
    for para in str(text).split('\n'):
        line = ''
        for word in para.split(' '):
            nxt = (line+' '+word) if line else word
            if line and width(nxt, size, bold) > wpt:
                lines.append(line); line = word
            else:
                line = nxt
        lines.append(line)
    return lines


def rgb(c):
    return RGBColor.from_string(c)


class Deck:
    def __init__(self):
        self.p = Presentation(str(TEMPLATE))
        for sid in list(self.p.slides._sldIdLst):
            self.p.part.drop_rel(sid.rId); self.p.slides._sldIdLst.remove(sid)
        self.p.slide_width = Inches(W); self.p.slide_height = Inches(H)
        self.n = 0; self.images = []

    # ---- primitives (pptx shape + preview drawing) ----
    def rect(self, x, y, w, h, fill=WHITE, line=None, name=None):
        sh = self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill); sh.shadow.inherit = False
        if line:
            sh.line.color.rgb = rgb(line); sh.line.width = Pt(.7)
        else:
            sh.line.fill.background()
        if name:
            sh.name = name
        self.d.rectangle([x*DPI, y*DPI, (x+w)*DPI, (y+h)*DPI], fill='#'+fill, outline=('#'+line) if line else None)
        return sh

    def text(self, text, x, y, w, h, size=18, bold=False, color=INK, align='l'):
        lines = wrap(text, w*72-2, size, bold)
        need = (len(lines)-1)*size*LEAD+size*1.2
        assert need <= h*72+2, f'slide {self.n}: text overflow {need:.0f}>{h*72:.0f}pt: {text[:60]!r}'
        assert x >= 0 and y >= 0 and x+w <= W+.01 and y+h <= H+.01, (self.n, text[:40])
        sh = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = sh.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP
        for i, para in enumerate(str(text).split('\n')):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            r = p.add_run(); r.text = para
            r.font.name = 'Arial'; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = rgb(color)
            p.line_spacing = Pt(size*LEAD); p.space_before = p.space_after = Pt(0)
            p.alignment = {'l': PP_ALIGN.LEFT, 'c': PP_ALIGN.CENTER, 'r': PP_ALIGN.RIGHT}[align]
        f = ImageFont.truetype(FONT[bold], round(size*DPI/72))
        for i, line in enumerate(lines):
            lw = width(line, size, bold)/72
            xx = x if align == 'l' else (x+w-lw if align == 'r' else x+(w-lw)/2)
            self.d.text((xx*DPI, (y+i*size*LEAD/72)*DPI), line, font=f, fill='#'+color)
        return sh

    def page(self, title, kicker, notes):
        self.n += 1; self.s = self.p.slides.add_slide(self.p.slide_layouts[6])
        self.s.background.fill.solid(); self.s.background.fill.fore_color.rgb = rgb(WHITE)
        self.img = Image.new('RGB', (round(W*DPI), round(H*DPI)), '#FFFFFF'); self.d = ImageDraw.Draw(self.img)
        self.images.append(self.img)
        self.text(kicker.upper(), .55, .20, 11.7, .23, 11, True, TEAL)
        self.text(title, .55, .58, 12.15, .65, 27, True)
        self.rect(.55, 1.30, 12.2, .018, BLUE)
        self.text('BPG  /  25 Nov 2026', .55, 7.09, 6.0, .22, 10, color=MUTED)
        self.text(f'{self.n:02d}', 12.29, 7.04, .45, .3, 13, True, MUTED, 'r')
        self.s.notes_slide.notes_text_frame.text = notes

    # ---- components ----
    def box(self, title, body, x, y, w, h, accent=BLUE, tsize=18, bsize=15, fill=LIGHT):
        self.rect(x, y, w, h, fill); self.rect(x, y, .045, h, accent)
        th = (len(wrap(title, (w-.36)*72-2, tsize, True))-1)*tsize*LEAD/72+tsize*1.2/72
        self.text(title, x+.18, y+.15, w-.36, th, tsize, True, accent)
        self.text(body, x+.18, y+.15+th+.12, w-.36, h-th-.39, bsize)

    def side(self, items, x=9.05, y=1.6, w=3.7, h=4.45, size=13):
        """Right-hand panel: [(heading, text), ...] for benchmark setting / baseline / reward."""
        self.rect(x, y, w, h, LIGHT)
        yy = y+.18
        for head, body in items:
            self.text(head.upper(), x+.2, yy, w-.4, .25, 11, True, TEAL); yy += .28
            n = len(wrap(body, (w-.4)*72-2, size))
            bh = ((n-1)*size*LEAD+size*1.2)/72
            self.text(body, x+.2, yy, w-.4, bh, size); yy += bh+.15
        assert yy <= y+h+.05, f'slide {self.n}: side panel overflow {yy:.2f}>{y+h:.2f}'

    def takeaway(self, text, y=6.28):
        self.rect(.55, y, 12.2, .57, TINT)
        self.text(text, .73, y+.12, 11.84, .35, 16, True, BLUE)

    def table(self, rows, x, y, widths, heights, size=14, hsize=None, colors=None):
        """rows[0] is the header; heights is one height per row (inches); colors maps (i, j) -> text colour."""
        hsize = hsize or size
        shape = self.s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(sum(heights)))
        table = shape.table
        tbl_pr = shape._element.graphic.graphicData.tbl.tblPr
        tbl_pr.set('firstRow', '1'); tbl_pr.set('bandRow', '0')
        for j, wj in enumerate(widths):
            table.columns[j].width = Inches(wj)
        yy = y
        for i, row in enumerate(rows):
            table.rows[i].height = Inches(heights[i]); xx = x
            for j, value in enumerate(row):
                head = i == 0; sz = hsize if head else size
                fill = INK if head else (LIGHT if i % 2 else WHITE)
                color = WHITE if head else (colors or {}).get((i, j), INK)
                cell = table.cell(i, j); cell.fill.solid(); cell.fill.fore_color.rgb = rgb(fill)
                cell.margin_left = Inches(.10); cell.margin_right = Inches(.06)
                cell.margin_top = Inches(.07); cell.margin_bottom = Inches(.04); cell.vertical_anchor = MSO_ANCHOR.TOP
                lines = wrap(str(value), (widths[j]-.18)*72, sz, head)
                need = (len(lines)-1)*sz*LEAD+sz*1.2+.11*72
                assert need <= heights[i]*72+1, f'slide {self.n}: table cell ({i},{j}) overflow {need:.0f}>{heights[i]*72:.0f}: {value!r}'
                tf = cell.text_frame; tf.word_wrap = True
                for k, para in enumerate(str(value).split('\n')):
                    p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                    r = p.add_run(); r.text = para
                    r.font.name = 'Arial'; r.font.size = Pt(sz); r.font.bold = head; r.font.color.rgb = rgb(color)
                    p.line_spacing = Pt(sz*LEAD); p.space_before = p.space_after = Pt(0)
                self.d.rectangle([xx*DPI, yy*DPI, (xx+widths[j])*DPI, (yy+heights[i])*DPI], fill='#'+fill, outline='#FFFFFF')
                f = ImageFont.truetype(FONT[head], round(sz*DPI/72))
                for k, line in enumerate(lines):
                    self.d.text(((xx+.10)*DPI, (yy+.07+k*sz*LEAD/72)*DPI), line, font=f, fill='#'+color)
                xx += widths[j]
            yy += heights[i]
        return yy

    def bars(self, groups, series, values, palette, x=.75, y=1.62, w=7.9, plot_h=2.25, maximum=100):
        """Grouped vertical bars drawn as editable shapes; legend at y, plot below it."""
        for j, label in enumerate(series):
            xx = x+j*2.2; self.rect(xx, y+.05, .18, .18, palette[j]); self.text(label, xx+.26, y, 1.9, .3, 14)
        top = y+.62; bottom = top+plot_h
        for tick in range(0, maximum+1, 25):
            yy = bottom-plot_h*tick/maximum; self.rect(x+.4, yy, w-.4, .008, LINE)
            self.text(str(tick), x-.05, yy-.11, .4, .23, 10, color=MUTED, align='r')
        gw = (w-.4)/len(groups); bw = .62
        for i, g in enumerate(groups):
            start = x+.4+i*gw+(gw-bw*len(series)-.12*(len(series)-1))/2
            for j, v in enumerate(values[i]):
                xx = start+j*(bw+.12); hh = plot_h*max(v, 0)/maximum
                self.rect(xx, bottom-hh, bw, hh, palette[j])
                self.text(f'{v:.1f}', xx-.15, bottom-hh-.27, bw+.3, .24, 12, True, palette[j], 'c')
            self.text(g, x+.4+i*gw, bottom+.1, gw, .3, 15, True, INK, 'c')
        return bottom+.45


    def finish(self):
        self.p.core_properties.title = 'BPG Negotiation: Progress Update (25 Nov 2026)'
        self.p.core_properties.subject = 'Fit-free BPG, harder sellers, benchmark choice'
        PPT.parent.mkdir(parents=True, exist_ok=True); self.p.save(PPT)
        PREVIEW.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(self.images, 1):
            im.save(PREVIEW/f'slide-{i:02d}.png')


SCRIPT = {}


def build():
    z = Deck()

    # P1 cover
    SCRIPT[1] = ('Hello Professor, sorry to take your time at this point. I know your schedule is very tight right now, '
                 'so let me quickly go through the experiments I added after our last meeting.')
    z.page('BPG Negotiation: Progress Update', 'Research discussion', SCRIPT[1])
    z.text('Does BPG still beat OG without\nfitted seller priors?', .73, 1.85, 11.7, 1.4, 35, True)
    z.text('Belief → Planner → Generator', .75, 3.55, 11.3, .6, 26, False, BLUE)
    z.box('Fitting', 'A new No-fit BPG on SimpleEnv', .75, 4.55, 3.8, 1.45, TEAL, 17, 14)
    z.box('AgenticPay', 'The seller was too easy; a harder seller', 4.77, 4.55, 3.8, 1.45, BLUE, 17, 14)
    z.box('Benchmarks', 'AgenticPay moved to v2; adding AgoraBench', 8.79, 4.55, 3.8, 1.45, AMBER, 17, 14)

    # P2 the two issues
    SCRIPT[2] = ('In the wrap-up we found two problems.\n\n'
                 'First, our framework was fitted on seller data in advance, which weakens the story. I need to correct something '
                 'here. Last time I said that we only let the LLM learn each item’s cost in advance by talking to the seller. That '
                 'is true only for AgenticPay. On SimpleEnv, which has carried most of our story, we also fitted a seller response '
                 'model on the collected seller dialogues and used it to predict the seller’s reply to every offer. To address '
                 'this I designed a new version of the framework that does not depend on any pre-fitted response model. It only '
                 'asks a strong model for a plausible cost of each item; a hand-designed concession strategy and a belief about '
                 'the seller that starts from zero prior are then enough to beat the baseline.\n\n'
                 'Second, on AgenticPay our framework did not beat OG. Last time I thought this was because OG had been fitted to '
                 'the seller, but it turns out OG does not depend on any seller fitting. Once both are fit-free, our framework has '
                 'no clear advantage over OG. Looking further, the root cause is that the AgenticPay seller is too easy: it '
                 'readily accepts offers close to its cost and sometimes even sells below its cost. A fixed concession schedule '
                 'like OG’s beats it easily, and even if we give BPG a perfect belief and a perfect response model, an oracle, '
                 'the gain over OG is only about five points once the seller’s own mistakes are excluded. So we brought the '
                 'SimpleEnv seller characters into AgenticPay and enforced that the seller never accepts a price below its cost. '
                 'With this updated seller, BPG is clearly ahead of OG with the 14B model, but not yet with the 30B model; we are '
                 'still investigating that.\n\n'
                 'On the right: SimpleEnv and AgenticPay are both buyer-versus-LLM-seller bargaining environments with a hidden '
                 'seller cost. OG is the rule-based offer generator from Xia et al. 2024, and it is the strongest training-free '
                 'baseline we have: on SimpleEnv it scores 0.485, against 0.273 for Boulware and 0.196 for a Bayesian bargainer; '
                 'on AgenticPay 76.7, against 50.1 for opponent simulation.')
    z.page('Two issues from the wrap-up, and what we did', 'Summary', SCRIPT[2])
    z.box('1  BPG was fitted on seller data',
          'On SimpleEnv we fitted not only item costs but also a seller response model on logged seller dialogues.\n'
          'New: a No-fit BPG (strong-model cost estimate + hand-designed concession + zero-prior belief) still beats OG.',
          .55, 1.6, 8.3, 2.12, TEAL, 18, 15)
    z.box('2  On AgenticPay, BPG did not beat OG',
          'OG needs no seller fitting, and fit-free BPG ≈ OG. Root cause: the seller is too easy (accepts near-cost offers, '
          'even sells below cost); even an oracle gains only about +5.\n'
          'New: SimpleEnv seller characters, no below-cost deals → BPG ahead on 14B, not yet on 30B.',
          .55, 3.93, 8.3, 2.17, BLUE, 18, 15)
    z.side([('SimpleEnv', 'Buyer vs a Qwen3-30B seller with a hidden cost; Amazon price-history items, 6 rounds.'),
            ('AgenticPay (v1)', '27 price-negotiation tasks; LLM seller with a hidden floor, 20 rounds, official BuyerScore.'),
            ('Baseline OG (Xia et al. 2024)', 'Rule-based offers rising from 0.5·B to B; an LLM writes the text.'),
            ('Strongest training-free baseline', 'SimpleEnv reward: OG 0.485 · Boulware 0.273 · Bayes 0.196 · LLM buyer −0.001.\n'
                                                 'AgenticPay score: OG 76.7 · opponent simulation 50.1 · LLM buyer 34.8.')])
    z.takeaway('Fit-free BPG beats OG on SimpleEnv; on AgenticPay the seller, not the planner, was the bottleneck.')

    # P3 benchmarks
    SCRIPT[3] = ('One concern is that modifying the AgenticPay seller hurts comparability with the original benchmark. But the '
                 'original benchmark was not very convincing to begin with. Less than two weeks ago, the authors updated the paper '
                 'on arXiv to a new version that turns AgenticPay into a multimodal benchmark: it now mainly tests multimodal '
                 'contract negotiation, and our price-only tasks are no longer part of it. So I think our results on a lightly '
                 'modified AgenticPay v1 can support the story, but only as auxiliary evidence.\n\n'
                 'I also found another benchmark that fits our setting better, AgoraBench. It evaluates only the buyer, against LLM '
                 'sellers in nine market settings who can walk away, and it ships an OG baseline that closes only half of its deals, '
                 'so there is real room above OG. I have already connected it to our code, but have not run it yet.')
    z.page('AgenticPay v1 can only be auxiliary; AgoraBench fits better', 'Benchmarks', SCRIPT[3])
    z.box('AgenticPay has moved to v2',
          '• v2 on arXiv (13 Nov 2026, NeurIPS 2026): multimodal items, multi-term contracts, utility-based score.\n'
          '• Our price-only v1 tasks are no longer part of it.\n'
          '• Its seller never enforces its floor, has no persona and never walks away, so we patch it.\n'
          '→ Use modified v1 as auxiliary evidence, stating version and patches.',
          .55, 1.6, 5.98, 4.45, BLUE, 20, 17)
    z.box('AgoraBench (MERIT, ACL 2026)',
          '• Evaluates the buyer only; LLM sellers in 9 market settings × 10 products; sellers can walk away.\n'
          '• Ships an OG baseline: 1.423 at a 50% deal rate, vs 1.849 for a GPT-5.1 buyer.\n'
          '• Score per deal 1.0139·u + 0.8812·n + 1.1049; below-cost deals count as invalid for us.\n'
          '• Already connected to our code (local 30B seller, OG vs No-fit BPG); not run yet.',
          6.77, 1.6, 5.98, 4.45, TEAL, 20, 17)
    z.takeaway('Modified AgenticPay v1 = auxiliary evidence; AgoraBench = candidate external benchmark.')

    # P4 versions
    SCRIPT[4] = ('On SimpleEnv we now have several versions of BPG, and each one supports a different story. Let me introduce them '
                 'first and then show you the results; I would like your view on which story we should tell.\n\n'
                 'Seller-fit, which I called L3 before, fits the cost prior and the seller response model directly on seller '
                 'dialogues plus the items’ cost labels. It can only support the claim that our framework needs no RL, just an '
                 'offline fit, and that it transfers to different environments and sellers.\n\n'
                 'Public-fit only fits on the public dialogues of a fixed set of items.\n\n'
                 'No-fit does no fitting in advance. It relies only on a hand-designed concession strategy, the cost estimate we '
                 'ask a strong model for, and a belief about the seller that is updated during the conversation. It supports a story '
                 'that needs no seller data. The caveat is that its strategy was designed after I had read the dialogues, for '
                 'example how to concede and when the seller is likely to walk away, so we probably need to show that it carries '
                 'over to different benchmarks and seller characters.\n\n'
                 'On AgenticPay we have only tested the No-fit version.')
    z.page('Three BPG versions, three possible stories', 'SimpleEnv · BPG versions', SCRIPT[4])
    z.table([['Version', 'What is fitted in advance', 'Story it supports'],
             ['Seller-fit (was L3)', 'Cost prior and seller response model, fitted on seller dialogues plus the items’ hidden-cost labels',
              'No RL, only an offline fit; transfers across environments and sellers'],
             ['Public-fit', 'Fitted only on the public dialogues of a fixed set of training items',
              'Fit once on public data, then transfer to new items and sellers'],
             ['No-fit', 'Nothing: hand-designed concession strategy, a strong model’s cost estimate, belief updated online',
              'No seller data needed. Caveat: the strategy was designed after reading dialogues, so it must transfer across benchmarks and characters'],
             ['AgenticPay', 'Only No-fit tested', '—']],
            .55, 1.6, [2.4, 4.9, 4.9], [.45, .98, .72, .98, .45], 15)
    z.takeaway('Which story should we lead with: Seller-fit (strongest numbers) or No-fit (cleanest claim)?')

    # P5 SimpleEnv results
    SCRIPT[5] = ('Here are the SimpleEnv results under four seller characters: neutral, begging, insulting and unyielding. The three '
                 'numbers in each cell are the reward, the deal rate, and the seller violation rate, that is, how often the seller '
                 'tried to offer below its cost. The fully fitted Seller-fit is the best overall, but No-fit also does well: '
                 'compared with OG it raises the reward under every character, and the deal rate under three of the four.')
    z.page('SimpleEnv: Seller-fit is best, No-fit also beats OG', 'SimpleEnv · results', SCRIPT[5])
    rows = [['Character', 'OG', 'No-fit', 'Public-fit', 'Seller-fit'],
            ['neutral', '0.503\n81% · 8.0%', '0.569\n75% · 13.5%', '0.557\n73% · 12.5%', '0.601\n78% · 11.1%'],
            ['begging', '0.376\n82% · 1.2%', '0.540\n88% · 2.0%', '0.522\n80% · 1.2%', '0.502\n73% · 0.8%'],
            ['insulting', '0.156\n58% · 3.5%', '0.281\n70% · 2.0%', '0.308\n63% · 1.2%', '0.319\n56% · 1.6%'],
            ['unyielding', '0.005\n15% · 0.0%', '0.044\n18% · 0.0%', '0.041\n12% · 0.0%', '0.069\n13% · 0.0%']]
    end = z.table(rows, .55, 1.6, [1.7, 1.65, 1.65, 1.65, 1.65], [.45, .72, .72, .72, .72], 15)
    z.text('Cell: reward, then deal rate · seller violation rate. 512 episodes per cell for neutral, 256 otherwise. '
           'Public-fit and Seller-fit were fitted on the neutral seller only; the other characters test transfer.',
           .55, end+.15, 8.3, .6, 12, color=MUTED)
    z.side([('Benchmark setting', '128 test items; seller Qwen3-30B-A3B-Instruct, temperature 0.7, 6 rounds, may walk away.'),
            ('Baseline (OG)', 'Offer B·(0.5 + 0.5·t/5) in round t; accept when the ask ≤ the planned offer. One LLM writes every arm’s text.'),
            ('Reward', '(B − p)/(B − C) for a deal at price p, budget B, hidden cost C; 0 if no deal.'),
            ('Seller violation', 'Share of episodes in which the seller offered below its cost (the turn is blocked).')])
    z.takeaway('No-fit raises the reward under every character and the deal rate under three of four.')

    # P6 SimpleEnv statistics
    SCRIPT[6] = ('This slide gives the statistics. No-fit minus OG is positive, with the interval above zero, for all four characters. '
                 'Public-fit minus No-fit is essentially zero everywhere, so fitting on public dialogue does not add anything yet: '
                 'its parameters were tuned on a simulator that prefers slow concession, and online it gets walked out on more in '
                 'the last round. And No-fit is never significantly below Seller-fit.')
    z.page('SimpleEnv: the No-fit story holds, the Public-fit story not yet', 'SimpleEnv · statistics', SCRIPT[6])
    rows = [['Character', 'No-fit − OG', 'Public-fit − No-fit', 'No-fit − Seller-fit'],
            ['neutral', '+0.067  [+0.008, +0.123]', '−0.012  [−0.048, +0.025]', '−0.032  [−0.074, +0.009]'],
            ['begging', '+0.164  [+0.107, +0.219]', '−0.018  [−0.067, +0.031]', '+0.038  [−0.014, +0.093]'],
            ['insulting', '+0.125  [+0.075, +0.177]', '+0.027  [−0.031, +0.083]', '−0.039  [−0.093, +0.019]'],
            ['unyielding', '+0.039  [+0.023, +0.056]', '−0.003  [−0.022, +0.017]', '−0.026  [−0.053, +0.000]']]
    z.table(rows, .55, 1.6, [2.0, 3.4, 3.4, 3.4], [.45]*5, 15, colors={(i, 1): GREEN for i in range(1, 5)})
    z.box('No-fit: holds', 'Beats OG under every character; statistically tied with Seller-fit.', .55, 4.1, 3.93, 1.95, TEAL, 17, 15)
    z.box('Public-fit: not yet', 'Ties No-fit everywhere; its simulator-tuned concession is too slow and gets walked out on.', 4.685, 4.1, 3.93, 1.95, AMBER, 17, 15)
    z.box('Seller-fit: reference', 'Best on the neutral seller it was fitted on, but uses hidden-cost labels.', 8.82, 4.1, 3.93, 1.95, MUTED, 17, 15)
    z.takeaway('Reward differences with 95% item-clustered bootstrap intervals; decision rules fixed before the run.')

    # P7 AgenticPay original seller
    SCRIPT[7] = ('These are the results with the original AgenticPay seller, showing OG, BPG and the oracle side by side. The oracle '
                 'is BPG given a perfect belief, the true floor price, and the real seller’s responses: it tries every candidate '
                 'offer on a copy of the real seller. Even the oracle gains little. With the official seller its large gain mostly '
                 'comes from avoiding the seller’s own below-cost deals; with a seller that respects its floor, it is only about '
                 'five points above OG. The reason is that the seller is too easy to talk down.')
    z.page('Original AgenticPay seller: even an oracle gains little over OG', 'AgenticPay · original seller', SCRIPT[7])
    end = z.bars(['Official seller (14B)', '30B + floor guard'], ['OG', 'BPG (No-fit)', 'Oracle'],
                 [[63.3, 65.0, 85.7], [86.6, 88.4, 92.1]], [MUTED, BLUE, AMBER], plot_h=1.95)
    z.table([['Seller', 'Deal rate  OG / BPG / oracle', 'Seller violation  OG / BPG / oracle'],
             ['Official (14B)', '78% / 78% / 93%', '22% / 22% / 7% below-floor deals'],
             ['30B + floor guard', '96% / 100% / 100%', '7.0% / 7.5% / n.a. turns blocked']],
            .55, end+.08, [2.0, 2.75, 3.55], [.42, .4, .4], 13)
    z.side([('Oracle (diagnostic only)', 'BPG with a perfect belief (true floor) that plays every candidate offer out on a copy of the real seller.'),
            ('Benchmark setting', 'AgenticPay v1, 27 tasks (26 for the guarded seller), one seed, temperature 0; Qwen3-14B writes the buyer’s text. Floor guard: below-floor asks blocked.'),
            ('Reward', 'BuyerScore = 0.99^(rounds − 1)·(45 + 55·q), q = (B − p)/(B − floor); failure ≈ −1 to −3.')])
    z.takeaway('Of the oracle’s +22.4 with the official seller, 14.0 is avoiding its below-floor deals; guarded, only +5.45.')

    # P8 harder seller (14B unyielding hidden at the user's request; it stays in the appendix)
    SCRIPT[8] = ('And these are the results with the updated seller. After the update, BPG improves clearly with the 14B model, '
                 'about nine points above OG. With 30B there is no improvement yet, probably because the strategy we used does not '
                 'suit the 30B seller; we are still looking into it. These runs use one seed, so the 14B gain still needs more seeds '
                 'to confirm.')
    z.page('Updated seller: BPG gains on 14B, not yet on 30B', 'AgenticPay · updated seller', SCRIPT[8])
    rows = [['Self-play\n· character', 'Reward\nOG / BPG / oracle', 'BPG − OG\n[95% CI]', 'Deal rate\nOG / BPG / oracle', 'Violation\nOG / BPG'],
            ['14B · neutral', '73.3 / 82.0 / 92.9', '+8.74\n[−0.62, +18.53]', '93% / 100% / 100%', '1.4% / 1.2%'],
            ['30B · neutral', '67.7 / 65.6 / 89.0', '−2.14\n[−11.86, +5.50]', '81% / 81% / 96%', '4.7% / 9.7%']]
    end = z.table(rows, .55, 1.6, [1.5, 1.85, 1.6, 1.95, 1.4], [.65, .68, .68], 14, hsize=13, colors={(1, 2): GREEN})
    z.text('• The updated seller is harder: OG’s price quality drops from 0.96 to about 0.8, and sellers walk away.\n'
           '• The oracle has about +20 of room, none of it from seller mistakes.\n'
           '• 14B: BPG avoids two walk-aways and gets better prices. 30B: BPG pays worse prices than OG.',
           .55, end+.25, 8.3, 1.6, 15)
    z.side([('Updated seller', 'SimpleEnv seller characters ported to the same 27 tasks; may walk away; below-floor turns blocked. Buyer and seller use the same model (self-play), temperature 0, one seed.'),
            ('Baseline (OG)', 'Same OG schedule.'),
            ('Reward', 'Official BuyerScore; a walk-away counts as no deal.'),
            ('Seller violation', 'Share of seller turns blocked for going below the floor.')])
    z.takeaway('A harder seller leaves real room; BPG takes part of it on 14B and none yet on 30B.')

    # backup: appendix
    z.page('Backup: all AgenticPay runs, OG vs No-fit BPG', 'Appendix',
           'Backup slide: every completed AgenticPay comparison, with reward, valid-deal rate and seller violation rate. '
           'Compare arms within a run only.')
    rows = [['Models', 'Seller condition', 'Run · size', 'OG', 'BPG', 'Oracle', 'Deal OG / BPG', 'Violation OG / BPG'],
            ['14B vs 14B', 'Official', 'ext · 27 × 2', '63.35', '61.28', '—', '76% / 72%', '24% / 28% deals'],
            ['14B vs 14B', 'Official', 'ceiling · 27 × 1', '63.32', '65.00', '85.73', '78% / 78%', '22% / 22% deals'],
            ['14B vs 30B', 'Official prompt', 'cond · 28 × 2', '72.35', '71.06', '—', '80% / 79%', '20% / 21% deals'],
            ['14B vs 14B', '14B + guard', 'cond · 28 × 2', '87.41', '87.16', '—', '100% / 100%', '2.1% / 2.6% turns'],
            ['14B vs 30B', '30B + guard', 'g30 · 28 × 2', '90.56', '91.13', '—', '100% / 100%', '2.2% / 3.0% turns'],
            ['14B vs 30B', '30B + guard', 'ext · 27 × 2', '90.36', '91.91', '—', '100% / 100%', '4.5% / 4.8% turns'],
            ['14B vs 30B', '30B + guard', 'ceiling · 26 × 1', '86.60', '88.42', '92.05', '96% / 100%', '7.0% / 7.5% turns'],
            ['14B vs 14B', 'Updated · neutral', 'self-play · 27 × 1', '73.25', '81.99', '92.91', '93% / 100%', '1.4% / 1.2% turns'],
            ['30B vs 30B', 'Updated · neutral', 'self-play · 27 × 1', '67.70', '65.57', '89.04', '81% / 81%', '4.7% / 9.7% turns'],
            ['14B vs 14B', 'Updated · unyielding', 'self-play · 27 × 1', '40.16', '36.36', 'stopped', '81% / 78%', '0% / 0% turns']]
    end = z.table(rows, .55, 1.55, [1.3, 1.9, 1.85, .9, .9, .95, 1.7, 2.7], [.42]*11, 13)
    z.text('Compare arms within a run only. Violation: share of deals below the floor (unguarded sellers) or share of seller turns blocked (guarded and updated sellers).',
           .55, end+.12, 12.2, .5, 12, color=MUTED)
    z.finish()
    script = ['# BPG progress update — talk script (English)\n',
              'Slides: docs/presentations_final/cross_environment/2026-11-25_BPG_Update_FitFree_HarderSellers_EN.pptx '
              '(the same text is in each slide’s speaker notes). Slide 9 is a backup slide.\n']
    for k in sorted(SCRIPT):
        script.append(f'\n## Slide {k}\n\n{SCRIPT[k]}\n')
    SCRIPT_MD.write_text(''.join(script))
    return z


if __name__ == '__main__':
    deck = build()
    print(PPT, deck.n, 'slides; preview', PREVIEW, '; script', SCRIPT_MD)
