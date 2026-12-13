"""Build the Capstone 15 deck, "Critical vulnerabilities of AI systems" (16:9, nine slides), with python-pptx.

Usage:  uv run --no-project --quiet --with python-pptx python build_deck.py [path/to/summary.json]
Output: Bandari_Ruthvik_Nath_Capstone15_Slides.pptx

Every lab number on slide 7 (and the lab sentences on slides 2 and 8) is read from summary.json, which the
capstone notebook writes; nothing from the lab is hard-coded. Default path: summary.json next to this script.
Literature figures come from the sources on slide 9. The script prints a word count for slides 2-8 at the end:
all visible text (titles, labels, matrix, footers, chart legend and axis title; tick numbers excluded).
"""
import json
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "Bandari_Ruthvik_Nath_Capstone15_Slides.pptx"
DATE = "December 13, 2026"
SUMMARY = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "summary.json"
R = json.loads(SUMMARY.read_text())


def pct(v):
    """Fraction (0-1) to a percent string with one decimal, e.g. 0.931 -> '93.1%'."""
    return f"{100 * v:.1f}%"


def pts(v):
    """Fraction difference to percentage points, e.g. 0.05 -> '5.0'."""
    return f"{100 * v:.1f}"


# ---- palette (shared with the earlier course decks) ---------------------------------------------
NAVY = RGBColor(0x0F, 0x1B, 0x2D)
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5B, 0x64, 0x72)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)
RULE = RGBColor(0xD5, 0xDA, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT = RGBColor(0x1F, 0x5F, 0xAD)
GREY = RGBColor(0x9A, 0xA3, 0xAF)
RED = RGBColor(0xC0, 0x39, 0x2B)
TEAL = RGBColor(0x1E, 0x84, 0x6F)
SOFT = RGBColor(0xC9, 0xD3, 0xE0)
GOLD = RGBColor(0xB7, 0x79, 0x1F)
# matrix fills: strong, partial, weak, bypassed, not applicable
F_STRONG = RGBColor(0xBF, 0xE3, 0xD3)
F_PART = RGBColor(0xFB, 0xEB, 0xC8)
F_WEAK = RGBColor(0xF6, 0xD0, 0xC0)
F_BYP = RGBColor(0xE0, 0x8E, 0x84)
F_NA = RGBColor(0xE6, 0xE9, 0xEE)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5
MARGIN = 0.6


# ---- helpers (from the Module 13 deck) -----------------------------------------------------------
def rich(paragraph, text, size, color, bold=False, italic=False):
    """Add runs to a paragraph; **bold** and *italic* markers inside `text` are honored."""
    for part in re.split(r"(\*\*.+?\*\*|\*.+?\*)", text):
        if not part:
            continue
        run = paragraph.add_run()
        is_b, is_i = part.startswith("**"), part.startswith("*") and not part.startswith("**")
        run.text = part.strip("*") if (is_b or is_i) else part
        f = run.font
        f.name, f.size, f.color.rgb = FONT, Pt(size), color
        f.bold = bold or is_b
        f.italic = italic or is_i


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.1, after=6, italic=False, kind="prose"):
    """Text box. `paras` is a str or list of str (one paragraph each). `kind` feeds the word count."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = kind
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, p_text in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(after)
        rich(p, p_text, size, color, bold, italic)
    return box


def bullets(slide, x, y, w, h, items, size=16, color=INK, after=10, marker_color=ACCENT):
    """Bulleted list with a colored square marker drawn as a real bullet character."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = "prose"
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.1
        p.space_after = Pt(after)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.28))))
        pPr.set("indent", str(-Emu(Inches(0.28))))
        bu_clr = pPr.makeelement(qn("a:buClr"), {})
        bu_clr.append(bu_clr.makeelement(qn("a:srgbClr"), {"val": str(marker_color)}))
        pPr.append(bu_clr)
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "■"}))
        rich(p, item, size, color)
    return box


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, radius=None, outline=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if outline is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = outline
        s.line.width = Pt(1.25)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def line(slide, x1, y1, x2, y2, color=RULE, width=1.5):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    return c


def header(slide, title, kicker):
    rect(slide, 0, 0, 0.18, SH, ACCENT)
    text(slide, MARGIN, 0.42, SW - 2 * MARGIN, 0.3, kicker.upper(), size=12, color=ACCENT, bold=True, kind="title")
    text(slide, MARGIN, 0.72, SW - 2 * MARGIN, 0.8, title, size=30, color=NAVY, bold=True, spacing=1.0,
         kind="title")


def footer(slide, source, n):
    line(slide, MARGIN, SH - 0.55, SW - MARGIN, SH - 0.55, RULE, 0.75)
    if source:
        text(slide, MARGIN, SH - 0.45, SW - 2 * MARGIN - 0.6, 0.3, source, size=12, color=MUTED, kind="foot")
    text(slide, SW - MARGIN - 0.5, SH - 0.45, 0.5, 0.3, str(n), size=12, color=MUTED, align=PP_ALIGN.RIGHT,
         kind="foot")


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = " ".join(body.split())


def stat(slide, x, y, w, value, label, color=ACCENT, h=1.35):
    rect(slide, x, y, w, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(slide, x, y, 0.08, h, color)
    text(slide, x + 0.3, y + 0.14, w - 0.45, 0.6, value, size=30, color=color, bold=True, after=0)
    text(slide, x + 0.3, y + 0.78, w - 0.45, h - 0.85, label, size=15, color=INK, after=0, spacing=1.0)


def card(slide, x, y, w, h, color, label, ttl, body, tag=None, size=16):
    rect(slide, x, y, w, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(slide, x, y, w, 0.08, color)
    text(slide, x + 0.25, y + 0.2, w - 0.5, 0.3, label.upper(), size=11, color=color, bold=True, after=0)
    text(slide, x + 0.25, y + 0.5, w - 0.5, 0.45, ttl, size=19, color=NAVY, bold=True, after=0)
    text(slide, x + 0.25, y + 1.05, w - 0.5, h - 1.5, body, size=size, color=INK, after=8, spacing=1.08)
    if tag:
        text(slide, x + 0.25, y + h - 0.45, w - 0.5, 0.3, tag, size=13, color=color, bold=True, after=0)


def strip(slide, y, h, body, color=RED, size=16):
    rect(slide, MARGIN, y, SW - 2 * MARGIN, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    rect(slide, MARGIN, y, 0.08, h, color)
    text(slide, MARGIN + 0.3, y, 11.6, h, body, size=size, color=INK, anchor=MSO_ANCHOR.MIDDLE, after=0)


def hbars(slide, x, y, w, title, rows, lab_w=2.85, bar_h=0.42, gap=0.1):
    """Horizontal bar chart on a 0-100 scale; rows are (label, value, value_text, color)."""
    text(slide, x, y, w, 0.3, title.upper().replace("Ε", "ε"), size=12, color=ACCENT, bold=True, after=0, kind="label")
    yy = y + 0.42
    bw = w - lab_w - 1.0
    for lab, val, vtxt, c in rows:
        text(slide, x, yy, lab_w - 0.12, bar_h, lab, size=14, color=INK, align=PP_ALIGN.RIGHT,
             anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="label")
        rect(slide, x + lab_w, yy + 0.05, bw, bar_h - 0.1, LIGHT)
        rect(slide, x + lab_w, yy + 0.05, max(bw * val / 100, 0.02), bar_h - 0.1, c)
        text(slide, x + lab_w + bw * val / 100 + 0.08, yy, 1.0, bar_h, vtxt, size=14, color=c, bold=True,
             anchor=MSO_ANCHOR.MIDDLE, after=0, kind="label")
        yy += bar_h + gap
    return yy


# ---- lab numbers, phrased from the data ------------------------------------------------------------
EPS = R["eps_headline"]
CLEAN_B, CLEAN_A = R["clean"]["baseline"], R["clean"]["adv_trained"]
FG_B, FG_A = R["fgsm_headline"]["baseline"], R["fgsm_headline"]["adv_trained"]
PGD = R["pgd"]
MASK = R["masking"]
TUNE = R["tuning"]
FAST = R.get("fast_fgsm_at")
EPS_T = R.get("eps_train", 0.3)

mask_gap = MASK["fgsm_naive"] - MASK["fgsm_logits"]
same_as_base = abs(MASK["fgsm_logits"] - FG_B) < 0.005
if same_as_base:
    mask_line = (f"**Masking:** FGSM on the logits gives the baseline's {pct(MASK['fgsm_logits'])} by construction "
                 f"(same predictions).")
else:
    mask_line = f"**Masking:** FGSM on the logits drops the masked model to {pct(MASK['fgsm_logits'])}."
fast_bad = bool(FAST) and FAST["fgsm_0.3"] - FAST["pgd_0.3"] > 0.3
fast_line = (f"Cheaper one-step FGSM training was robust to FGSM only: {pct(FAST['fgsm_0.3'])} vs FGSM but "
             f"{pct(FAST['pgd_0.3'])} vs PGD at ε = {EPS_T:g}." if fast_bad else
             (f"Cheaper one-step FGSM training: {pct(FAST['fgsm_0.3'])} vs FGSM, {pct(FAST['pgd_0.3'])} vs PGD at "
              f"ε = {EPS_T:g}." if FAST else ""))
grid = [g["val_acc"] for g in TUNE.get("grid", [])]
spread = (max(grid) - min(grid)) if grid else None
grid_txt = (f"; grid differences were small ({pts(spread)} points)" if spread is not None and spread < 0.01
            else (f"; grid spread {pts(spread)} points" if spread is not None else ""))
mlp = TUNE.get("mlp_val_acc", R["clean"].get("mlp_val"))
tune_line = (f"**Tuning:** MLP baseline {pct(mlp)} → tuned CNN {pct(TUNE['val_acc'])} validation{grid_txt}."
             if mlp is not None else f"**Tuning:** tuned CNN {pct(TUNE['val_acc'])} validation{grid_txt}.")

held = FG_A - FG_B > 0.3 and PGD["adv_trained"] - PGD["baseline"] > 0.3
if held and mask_gap > 0.3:
    lab_title = f"My lab: PGD training held at ε = {EPS:g}; masking did not"
elif held:
    lab_title = f"My lab: PGD training held at ε = {EPS:g}"
else:
    lab_title = f"My lab: attacks and defenses at ε = {EPS:g}"
if fast_bad and mask_gap > 0.3:
    lesson = ("in this capstone both FGSM-only training and gradient masking looked robust against FGSM and were "
              "not.")
elif mask_gap > 0.3:
    lesson = "in this capstone gradient masking looked robust against naive FGSM and was not."
else:
    lesson = "a weak evaluation can make any defense look robust."

# ---- slide 1: title ------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, SH, NAVY)
rect(s, MARGIN, 1.4, 0.9, 0.08, TEAL)
text(s, MARGIN, 1.65, 12.0, 1.7, ["Critical Vulnerabilities of AI Systems:", "Adversarial Attacks and Defenses"],
     size=42, color=WHITE, bold=True, spacing=1.0, after=0, kind="title")
text(s, MARGIN, 3.45, 12.0, 1.0, "What the research says, what industry faces, and what my own FGSM lab "
     "showed", size=21, color=SOFT, spacing=1.1, kind="title")
text(s, MARGIN, 4.85, 12.0, 1.4, ["Ruthvik Nath Bandari",
                                    "AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD",
                                    "Capstone 15 · " + DATE],
     size=16, color=SOFT, after=4, kind="foot")
notes(s, """This capstone asks how fragile deployed AI models are against deliberately crafted inputs, and which
defenses actually hold. I cover the main attack families, compare defenses, look at finance and healthcare, and then show
my own TensorFlow lab on MNIST with FGSM, PGD adversarial training and a gradient-masking demonstration.""")

# ---- slide 2: problem, goals, scope ----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Small, invisible changes can flip a model's decision", "Problem · goals and scope")
text(s, MARGIN, 1.85, 6.2, 0.3, "PROBLEM", size=12, color=ACCENT, bold=True, after=0, kind="label")
text(s, MARGIN, 2.25, 6.2, 2.4, ["Near-linear networks let invisible noise change outputs (Goodfellow et al., 2015).",
                                 "Queries or a stand-in model can be enough (Vassilev et al., 2025)."],
     size=22, color=INK, after=16, spacing=1.08)
rx = 7.2
text(s, rx, 1.85, SW - MARGIN - rx, 0.3, "GOALS", size=12, color=TEAL, bold=True, after=0, kind="label")
bullets(s, rx, 2.25, SW - MARGIN - rx, 2.4, [
    "Compare attacks and their impact.",
    "Rate which defenses hold.",
    "Reproduce FGSM, adversarial training, masking.",
], size=22, after=14, marker_color=TEAL)
strip(s, 5.0, 1.0, "**Scope:** inference-time evasion on classifiers; lab on MNIST with TensorFlow.",
      color=ACCENT, size=20)
footer(s, "", 2)
notes(s, """The problem: models that score well on clean test data can be pushed to wrong answers by tiny, targeted
changes. Goodfellow and colleagues argued the cause is the near-linear behavior of networks in high dimensions. NIST's
2025 taxonomy shows attacks range from full white-box access to black-box query access. My goals are to compare attacks,
rate defenses and reproduce the core results myself. Scope: evasion attacks on classifiers; poisoning appears only in
the comparison chart, and since my lab uses MNIST, sector evidence comes from published case studies.""")

# ---- slide 3: attacks -------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "FGSM takes one gradient step; stronger attacks iterate", "Research on adversarial attacks")
rect(s, MARGIN, 1.75, 5.6, 2.3, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
rect(s, MARGIN, 1.75, 0.08, 2.3, ACCENT)
text(s, MARGIN + 0.3, 1.95, 5.1, 0.3, "FAST GRADIENT SIGN METHOD", size=12, color=ACCENT, bold=True, after=0,
     kind="label")
text(s, MARGIN + 0.3, 2.4, 5.1, 0.5, "x′ = x + ε · sign(∇ₓ J(θ, x, y))", size=24, color=NAVY, bold=True, after=0,
     kind="label")
text(s, MARGIN + 0.3, 3.2, 5.1, 0.7, "One cheap step up the loss gradient (Goodfellow et al., 2015).", size=17,
     color=INK, after=0, spacing=1.05)
text(s, MARGIN, 4.4, 5.6, 0.3, "MEASURED IMPACT", size=12, color=ACCENT, bold=True, after=0, kind="label")
text(s, MARGIN, 4.8, 5.6, 0.6, "89.4%", size=40, color=RED, bold=True, after=0)
text(s, MARGIN, 5.55, 5.6, 0.7, "error of a maxout MNIST net under FGSM (Goodfellow et al., 2015).", size=17,
     color=INK, after=0, spacing=1.05)
rx = 6.6
ATT = [
    (ACCENT, "PGD · iterative", "Repeated FGSM steps (Madry et al., 2018)."),
    (NAVY, "C&W · optimization", "100% success, even distilled (Carlini & Wagner, 2017)."),
    (GOLD, "Black-box · transfer", "Transfers across models (Goodfellow et al., 2015)."),
    (RED, "Physical · patches", "Stickers that survive the camera (Vassilev et al., 2025)."),
]
for i, (c_, lab_, body) in enumerate(ATT):
    y = 1.75 + i * 1.17
    rect(s, rx, y, SW - MARGIN - rx, 1.05, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, rx, y, 0.08, 1.05, c_)
    text(s, rx + 0.28, y + 0.12, SW - MARGIN - rx - 0.45, 0.28, lab_.upper(), size=12, color=c_, bold=True, after=0,
         kind="label")
    text(s, rx + 0.28, y + 0.47, SW - MARGIN - rx - 0.45, 0.45, body, size=17, color=INK, after=0, spacing=1.05)
footer(s, "", 3)
notes(s, """FGSM perturbs each input feature by epsilon in the sign of the loss gradient. Goodfellow and colleagues
reported an 89.4 percent error rate for a maxout network on MNIST under FGSM. PGD repeats the step and projects back into
the allowed region, and Madry and colleagues treat it as the strongest first-order attack. Carlini and Wagner's
optimization attacks found adversarial examples with 100 percent success against both distilled and undistilled networks.
Adversarial examples also transfer across models, which enables black-box attacks, and NIST's taxonomy covers physical
attacks such as patches.""")

# ---- slide 4: defenses compared -----------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Adversarial training holds; gradient masking only hides the gradient", "Defense strategies compared")
DEF = [
    (TEAL, "Madry et al. (2018)", "Adversarial training", [
        "Train on PGD examples.",
        "Costs training time.",
    ], "HOLDS WITHIN TRAINED ε"),
    (RED, "Athalye et al. (2018)", "Gradient masking", [
        "Used by 7 of 9 ICLR 2018 defenses.",
        "6 fully broken, 1 partly.",
    ], "FALSE SENSE OF SECURITY"),
    (ACCENT, "Cohen et al. (2019)", "Certified defenses", [
        "Randomized smoothing.",
        "ImageNet: 49% certified at L2 radius 0.5.",
    ], "PROVEN BUT NARROW"),
]
w4 = (SW - 2 * MARGIN - 2 * 0.25) / 3
for i, (c_, lab_, ttl, items, tag) in enumerate(DEF):
    x = MARGIN + i * (w4 + 0.25)
    rect(s, x, 1.75, w4, 3.2, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, 1.75, w4, 0.08, c_)
    text(s, x + 0.25, 1.95, w4 - 0.5, 0.3, lab_.upper(), size=12, color=c_, bold=True, after=0, kind="label")
    text(s, x + 0.25, 2.3, w4 - 0.5, 0.5, ttl, size=22, color=NAVY, bold=True, after=0)
    bullets(s, x + 0.25, 3.05, w4 - 0.4, 1.6, items, size=16, after=10, marker_color=c_)
    text(s, x + 0.25, 4.45, w4 - 0.45, 0.35, tag, size=13, color=c_, bold=True, after=0, kind="label")
strip(s, 5.3, 0.9, "**Slide 7:** my lab tests PGD training against a masked model.", color=TEAL,
      size=18)
footer(s, "", 4)
notes(s, """Three families of defense. Adversarial training, formalized by Madry and colleagues as robust optimization,
trains on worst-case inputs and remains the most reliable empirical defense, at the cost of training time and some clean
accuracy. Gradient masking makes gradients useless to the attacker without making the model robust. Athalye, Carlini
and Wagner found that 7 of 9 white-box defenses at ICLR 2018 relied on obfuscated gradients, and their attacks fully
circumvented 6 and partially circumvented 1. Defensive distillation, an earlier example, was broken by Carlini and
Wagner. Certified defenses such as randomized smoothing give a provable guarantee: Cohen and colleagues reported 49
percent certified top-1 accuracy on ImageNet at L2 radius 0.5, but the guarantee covers only that norm and radius.""")

# ---- slide 5: industry comparison chart ---------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Attack types vs. defense strategies", "Industry comparison chart")
COLS = ["Adversarial training", "Gradient masking", "Input transform", "Certified smoothing", "Detection"]
S_, P_, W_, B_, N_ = ("Strong", F_STRONG), ("Partial", F_PART), ("Weak", F_WEAK), ("Bypassed", F_BYP), ("N/A", F_NA)
ROWS = [
    ("FGSM", [(S_, "trained threat"), (B_, "logit attack"), (P_, "non-adaptive only"),
              (P_, "tiny L2 radius"), (P_, "non-adaptive only")], "Healthcare imaging"),
    ("PGD", [(S_, "within ε"), (B_, "BPDA"), (B_, "ICLR 2018"),
             (P_, "tiny L2 radius"), (W_, "evaded")], "Security red-teaming"),
    ("C&W", [(P_, "other norms"), (B_, "100% success"), (W_, "adaptive"),
             (P_, "L2 only"), (W_, "evaded")], "Security audits"),
    ("Black-box", [(P_, "transfer drops"), (B_, "transfer"), (P_, "non-adaptive only"),
                   (P_, "radius holds"), (P_, "query logs")], "Finance fraud APIs"),
    ("Physical patch", [(W_, "not norm-bounded"), (W_, "no robustness"), (P_, "may blur"),
                        (W_, "outside norm"), (P_, "anomaly checks")], "Cameras, biometrics"),
    ("Poisoning", [(N_, ""), (N_, ""), (W_, "triggers persist"),
                   (N_, ""), (P_, "data sanitization")], "Finance, healthcare retraining"),
]
lw, iw, cg = 1.9, 2.15, 0.05
cw = (SW - 2 * MARGIN - lw - iw - 6 * cg) / 5
y0, hh, rh = 1.5, 0.55, 0.62
for j, name in enumerate(COLS + ["Industry"]):
    x = MARGIN + lw + cg + j * (cw + cg)
    w_ = iw if j == 5 else cw
    rect(s, x, y0, w_, hh, TEAL if j == 5 else NAVY)
    text(s, x + 0.06, y0, w_ - 0.12, hh, name, size=13, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="label")
text(s, MARGIN, y0, lw, hh, ["Attack ↓", "Defense →"], size=12, color=MUTED, bold=True, after=0,
     anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, kind="label")
for i, (lab_, cells, ind) in enumerate(ROWS):
    y = y0 + hh + cg + i * (rh + cg)
    rect(s, MARGIN, y, lw, rh, ACCENT)
    text(s, MARGIN + 0.12, y, lw - 0.2, rh, f"**{lab_}**", size=14, color=WHITE, anchor=MSO_ANCHOR.MIDDLE,
         after=0, spacing=1.0, kind="label")
    for j, ((rating, fill), ev) in enumerate(cells):
        x = MARGIN + lw + cg + j * (cw + cg)
        rect(s, x, y, cw, rh, fill)
        text(s, x + 0.08, y, cw - 0.14, rh, [f"**{rating}**", ev] if ev else f"**{rating}**", size=13, color=INK,
             anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER, after=0, spacing=1.0, kind="matrix")
    x = MARGIN + lw + cg + 5 * (cw + cg)
    rect(s, x, y, iw, rh, WHITE, outline=TEAL)
    text(s, x + 0.1, y, iw - 0.16, rh, f"**{ind}**", size=13, color=TEAL, anchor=MSO_ANCHOR.MIDDLE,
         align=PP_ALIGN.CENTER, after=0, spacing=1.0, kind="matrix")
yl = y0 + hh + cg + len(ROWS) * (rh + cg) + 0.14
xl = MARGIN
for lab_, fill in [("Strong", F_STRONG), ("Partial", F_PART), ("Weak", F_WEAK), ("Bypassed", F_BYP),
                   ("N/A: evasion-only defense", F_NA)]:
    rect(s, xl, yl + 0.04, 0.32, 0.24, fill)
    text(s, xl + 0.4, yl, 2.8, 0.32, lab_, size=13, color=INK, after=0, anchor=MSO_ANCHOR.MIDDLE, kind="label")
    xl += 0.55 + 0.095 * len(lab_) + 0.15
text(s, xl + 0.1, yl, SW - MARGIN - xl - 0.1, 0.32, "No column is Strong throughout.", size=14,
     color=NAVY, bold=True, after=0, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.RIGHT)
footer(s, "Ratings: author's synthesis of the slide 3–6 sources and own lab.", 5)
notes(s, """Rows are attack types, columns are defenses, and each cell is my rating from the cited literature and my
lab. Adversarial training is strong against the gradient attacks it trains on, partial for other norms, and not designed
for patches or poisoning. Gradient masking is bypassed by every adaptive attack: in my lab, FGSM computed on the logits
drops the masked model to the baseline's accuracy, and Athalye and colleagues broke such defenses with BPDA; Carlini and
Wagner broke distillation. Input transformations were among the ICLR 2018 defenses broken by adaptive attacks, so they
help only against non-adaptive attackers. Randomized smoothing certifies small L2 radii, far smaller than typical
L-infinity budgets, so it is partial at best. Detection and monitoring help with query-based and training-time attacks,
but adaptive attackers evade detectors. The last column names where each attack matters most in industry.""")

# ---- slide 6: case studies ------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Medical imaging and fraud models both fail under small edits", "Case studies · healthcare and finance")
cw6 = (SW - 2 * MARGIN - 0.3) / 2
CASES = [
    (RED, "Healthcare · Finlayson et al. (2019)", "Medical imaging", "Diagnosis flip",
     ["Imperceptible noise can flip a diagnosis.", "Billing incentives create a motive."]),
    (GOLD, "Finance · Cartella et al. (2021)", "Fraud detection", "100%",
     ["Attack success on their fraud data.", "Production test: 80% of attacks lowered risk."]),
]
for k, (c_, lab_, ttl, big, items) in enumerate(CASES):
    x = MARGIN + k * (cw6 + 0.3)
    rect(s, x, 1.75, cw6, 3.9, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, 1.75, cw6, 0.08, c_)
    text(s, x + 0.3, 1.97, cw6 - 0.5, 0.3, lab_.upper(), size=13, color=c_, bold=True, after=0, kind="label")
    text(s, x + 0.3, 2.4, cw6 - 0.5, 0.5, ttl, size=24, color=NAVY, bold=True, after=0)
    text(s, x + 0.3, 3.1, cw6 - 0.5, 0.8, big, size=40, color=c_, bold=True, after=0)
    bullets(s, x + 0.3, 4.15, cw6 - 0.55, 1.9, items, size=20, after=12, marker_color=c_)
strip(s, 5.9, 0.8, "**Shared lesson:** image and tabular models both need adaptive-attack testing.", color=ACCENT,
      size=18)
footer(s, "", 6)
notes(s, """Healthcare: Finlayson and colleagues, writing in Science, warn that medical machine learning is exposed
because adversarial noise can change a diagnosis and because the healthcare payment system creates incentives, for
example to push a claim toward a reimbursable code. A false negative delays care; a false positive drives needless
treatment. Finance: Cartella and colleagues adapted state-of-the-art attacks to imbalanced tabular fraud data (ZOO,
Boundary, HopSkipJump), reached a 100% attack success rate on their own data with changes hard to notice; of 44
adversarial transactions sent to a real production system, 80% got a lower risk score and 13.6% were accepted
automatically. In both sectors the attacker has a financial motive and the errors have real costs.""")

# ---- slide 7: my lab ------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, lab_title, "Own results · MNIST, TensorFlow")
cd = XyChartData()
for name, key in [("Baseline CNN", "baseline"), ("PGD-trained", "adv_trained")]:
    ser = cd.add_series(name)
    for e, a in zip(R["eps_list"], R["fgsm"][key]):
        ser.add_data_point(e, 100 * a)
text(s, MARGIN, 1.6, 6.3, 0.3, "FGSM ACCURACY (%)", size=12, color=ACCENT, bold=True, after=0, kind="label")
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(MARGIN), Inches(1.9), Inches(6.3), Inches(3.75), cd)
gf.name = "chart"
ch = gf.chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(13)
ch.font.name = FONT
ch.font.size = Pt(12)
ch.font.color.rgb = INK
va, ca = ch.value_axis, ch.category_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0, 100, 20
va.major_gridlines.format.line.color.rgb = RULE
va.format.line.fill.background()
ca.minimum_scale, ca.maximum_scale = min(R["eps_list"]), max(R["eps_list"])
ca.major_unit = 0.05
ca.tick_labels.number_format, ca.tick_labels.number_format_is_linked = "0.00", False
ca.format.line.color.rgb = GREY
ca.has_title = True
ca.axis_title.text_frame.text = "attack budget ε"
for r_ in ca.axis_title.text_frame.paragraphs[0].runs:
    r_.font.size, r_.font.bold, r_.font.name, r_.font.color.rgb = Pt(13), False, FONT, MUTED
for ser, c_ in zip(ch.plots[0].series, [MUTED, TEAL]):
    ser.format.line.color.rgb = c_
    ser.format.line.width = Pt(2.75)
    ser.smooth = False
    ser.marker.style = XL_MARKER_STYLE.CIRCLE
    ser.marker.size = 7
    ser.marker.format.fill.solid()
    ser.marker.format.fill.fore_color.rgb = c_
    ser.marker.format.line.color.rgb = c_
text(s, MARGIN, 5.8, 6.3, 0.75, fast_line, size=14, color=INK, after=0, spacing=1.05)
rx = 7.25
end = hbars(s, rx, 1.6, SW - MARGIN - rx, f"Accuracy at ε = {EPS:g}", [
    ("Baseline · FGSM", 100 * FG_B, pct(FG_B), MUTED),
    ("PGD-trained · FGSM", 100 * FG_A, pct(FG_A), TEAL),
    (f"PGD-trained · PGD-{PGD['steps']}", 100 * PGD["adv_trained"], pct(PGD["adv_trained"]), ACCENT),
    ("Masked · naive FGSM", 100 * MASK["fgsm_naive"], pct(MASK["fgsm_naive"]), GOLD),
    ("Masked · logit FGSM", 100 * MASK["fgsm_logits"], pct(MASK["fgsm_logits"]), RED),
], lab_w=2.45, bar_h=0.4, gap=0.06)
bullets(s, rx, end + 0.15, SW - MARGIN - rx, 6.9 - end - 0.2, [
    f"**PGD-{PGD['steps']}:** baseline {pct(PGD['baseline'])}, PGD-trained {pct(PGD['adv_trained'])}.",
    mask_line,
    tune_line,
], size=14, after=6)
footer(s, f"Author's notebook. Masked model: zero input gradient on {pct(MASK['zero_grad_share'])} of test images.", 7)
notes(s, f"""These are my own results. I trained a convolutional network on MNIST in TensorFlow; the tuned CNN reached
{pct(TUNE['val_acc'])} validation accuracy against {pct(mlp) if mlp is not None else 'n/a'} for an MLP baseline. At
epsilon {EPS:g}, FGSM drove the baseline from {pct(CLEAN_B)} to {pct(FG_B)}, while the PGD-trained model kept
{pct(FG_A)} with clean accuracy {pct(CLEAN_A)}. Against {PGD['steps']}-step PGD the PGD-trained model scored
{pct(PGD['adv_trained'])} and the baseline {pct(PGD['baseline'])}. The defense used {R.get('at_method', 'PGD training')}.
{fast_line.replace('ε', 'epsilon')} For the masking demo I used a temperature-scaled softmax, as in defensive
distillation, that saturates: the input gradient was exactly zero on {pct(MASK['zero_grad_share'])} of test images, so
naive FGSM left accuracy at {pct(MASK['fgsm_naive'])}, but the same attack computed on the logits gave
{pct(MASK['fgsm_logits'])}{', identical to the baseline because the predictions are the same' if same_as_base else ''}.
That is Athalye and colleagues' point reproduced at small scale.""")

# ---- slide 8: ethics and reflection --------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Ethical trade-offs and what I take from this course", "Ethics · self-reflection")
lw8 = 4.6
rect(s, MARGIN, 1.75, lw8, 4.85, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
rect(s, MARGIN, 1.75, lw8, 0.08, RED)
text(s, MARGIN + 0.25, 1.97, lw8 - 0.5, 0.3, "ETHICS", size=13, color=RED, bold=True, after=0, kind="label")
bullets(s, MARGIN + 0.25, 2.45, lw8 - 0.45, 4.0, [
    "**False negatives:** missed fraud or diagnoses.",
    "**False positives:** blocked payments, needless tests.",
    "**Privacy:** query logs hold user data; keep them minimal.",
], size=18, after=14, marker_color=RED)
rx = MARGIN + lw8 + 0.3
rw = SW - MARGIN - rx
rect(s, rx, 1.75, rw, 4.85, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
rect(s, rx, 1.75, rw, 0.08, TEAL)
text(s, rx + 0.3, 1.97, rw - 0.5, 0.3, "REFLECTION", size=13, color=TEAL, bold=True, after=0, kind="label")
text(s, rx + 0.3, 2.45, rw - 0.6, 4.0, [
    "I want to work in AI security and AI safety, and possibly healthcare AI.",
    "The lesson I will carry: before I claim a model I ship is robust, I test it with adaptive, iterative attacks, "
    "because " + lesson,
    "The evasion labs (Modules 6, 8, 9), privacy work (10–12) and my Capstone 7 phishing detector built toward this.",
], size=19, color=INK, after=14, spacing=1.1)
footer(s, "", 8)
notes(s, """Ethics first. In fraud detection and medicine, a false negative harms someone outside the system, while a
false positive blocks a payment or orders an unnecessary test. Adversarial training can trade a little clean accuracy
for robustness, and monitoring for query attacks means storing user queries, which raises privacy questions I first
met in the differential privacy module. On reflection: I want to work in AI security and AI safety, and possibly
healthcare AI. In Modules 6, 8 and 9 I broke my own models with evasion attacks, Modules 10 to 12 showed privacy and
fairness trade-offs, and my phishing detector capstone showed how a model can look strong and still fail. This capstone
made the lesson concrete: a defense only counts once it survives an adaptive, iterative attack.""")

# ---- slide 9: references -------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "References", "APA 7th edition")
REFS = [
    "Athalye, A., Carlini, N., & Wagner, D. (2018). Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. In *Proceedings of the 35th International Conference on Machine Learning* (Vol. 80, pp. 274–283). PMLR. https://proceedings.mlr.press/v80/athalye18a.html",
    "Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks. In *2017 IEEE Symposium on Security and Privacy* (pp. 39–57). IEEE. https://doi.org/10.1109/SP.2017.49",
    "Cartella, F., Anunciacao, O., Funabiki, Y., Yamaguchi, D., Akishita, T., & Elshocht, O. (2021). Adversarial attacks for tabular data: Application to fraud detection and imbalanced data. In *Proceedings of the Workshop on Artificial Intelligence Safety 2021 (SafeAI 2021)* (CEUR Workshop Proceedings, Vol. 2808). https://ceur-ws.org/Vol-2808/Paper_4.pdf",
    "Cohen, J. M., Rosenfeld, E., & Kolter, J. Z. (2019). Certified adversarial robustness via randomized smoothing. In *Proceedings of the 36th International Conference on Machine Learning* (Vol. 97, pp. 1310–1320). PMLR. https://proceedings.mlr.press/v97/cohen19c.html",
    "Finlayson, S. G., Bowers, J. D., Ito, J., Zittrain, J. L., Beam, A. L., & Kohane, I. S. (2019). Adversarial attacks on medical machine learning. *Science, 363*(6433), 1287–1289. https://doi.org/10.1126/science.aaw4399",
    "Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing adversarial examples. *3rd International Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1412.6572",
    "Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. *6th International Conference on Learning Representations (ICLR 2018)*. https://arxiv.org/abs/1706.06083",
    "Vassilev, A., Oprea, A., Fordyce, A., Anderson, H., Davies, X., & Hamin, M. (2025). *Adversarial machine learning: A taxonomy and terminology of attacks and mitigations* (NIST AI 100-2e2025). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.AI.100-2e2025",
]
box = text(s, MARGIN, 1.5, SW - 2 * MARGIN, 5.4, REFS, size=14, color=INK, after=6, spacing=1.0, kind="ref")
for p in box.text_frame.paragraphs:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.35))))
    pPr.set("indent", str(-Emu(Inches(0.35))))
footer(s, "Lab results on slide 7 are the author's own capstone notebook, not an external source.", 9)
notes(s, """Eight sources in APA 7th edition: three foundational attack and defense papers, the obfuscated gradients
paper, the randomized smoothing paper, two sector case studies, and NIST's 2025 adversarial machine learning
taxonomy.""")

prs.save(OUT)
print(f"Wrote {OUT} (lab numbers from {SUMMARY})")


# ---- word count for slides 2-8: all visible text ---------------------------------------------------------
def words(txt):
    """Tokens that contain a letter or digit; separators such as "·" and "=" are not words."""
    return sum(1 for t in txt.split() if re.search(r"[A-Za-z0-9]", t))


total = 0
for idx, sl in enumerate(prs.slides, start=1):
    if not 2 <= idx <= 8:
        continue
    n = 0
    for sh in sl.shapes:
        if sh.has_text_frame:
            n += words(sh.text_frame.text)
        elif getattr(sh, "has_chart", False) and sh.has_chart:
            c = sh.chart
            n += sum(words(sr.name) for sr in c.plots[0].series)
            n += words(c.category_axis.axis_title.text_frame.text) if c.category_axis.has_title else 0
    total += n
    print(f"slide {idx}: {n} visible words (chart tick numbers excluded)")
print(f"slides 2-8: {total} visible words")
