"""Build the Capstone 15 deck, "Critical vulnerabilities of AI systems" (16:9, nine slides), with python-pptx.

Usage:  uv run --no-project --quiet --with python-pptx python build_deck.py [path/to/summary.json]
Output: Bandari_Ruthvik_Nath_Capstone15_Slides.pptx

Every lab number on slide 7 (and the lab sentences on slides 2 and 8) is read from summary.json, which the
capstone notebook writes; nothing from the lab is hard-coded. Default path: summary.json next to this script.
Literature figures come from the sources on slide 9. The script prints a word count for slides 2-8 at the end:
"prose" is every text box except footers, chart labels and matrix cells.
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
    text(slide, MARGIN, SH - 0.45, SW - 2 * MARGIN - 0.6, 0.3, source, size=11, color=MUTED, kind="foot")
    text(slide, SW - MARGIN - 0.5, SH - 0.45, 0.5, 0.3, str(n), size=11, color=MUTED, align=PP_ALIGN.RIGHT,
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

clean_cost = CLEAN_B - CLEAN_A
if clean_cost > 0.005:
    clean_line = f"it costs {pts(clean_cost)} points of clean accuracy ({pct(CLEAN_B)} to {pct(CLEAN_A)})."
elif clean_cost < -0.005:
    clean_line = f"clean accuracy even rose ({pct(CLEAN_B)} to {pct(CLEAN_A)})."
else:
    clean_line = f"clean accuracy held ({pct(CLEAN_B)} vs {pct(CLEAN_A)})."

pgd_gap = FG_A - PGD["adv_trained"]
if pgd_gap > 0.03:
    pgd_line = (f"**Stronger attack:** {PGD['steps']}-step PGD cuts the robust model to {pct(PGD['adv_trained'])}, "
                f"{pts(pgd_gap)} points below FGSM; the baseline falls to {pct(PGD['baseline'])}.")
else:
    pgd_line = (f"**Stronger attack:** {PGD['steps']}-step PGD leaves the robust model at {pct(PGD['adv_trained'])}; "
                f"the baseline falls to {pct(PGD['baseline'])}.")

mask_gap = MASK["fgsm_naive"] - MASK["fgsm_logits"]
if mask_gap > 0.3:
    mask_line = (f"**Gradient masking:** naive FGSM leaves the masked model at {pct(MASK['fgsm_naive'])}; "
                 f"FGSM on its logits drops it to {pct(MASK['fgsm_logits'])}. The weakness was hidden, not fixed.")
else:
    mask_line = (f"**Gradient masking:** naive FGSM {pct(MASK['fgsm_naive'])} vs FGSM on logits "
                 f"{pct(MASK['fgsm_logits'])}; here the masking gap was small.")

held = FG_A - FG_B > 0.3
if held and mask_gap > 0.3:
    lab_title = f"My lab: adversarial training held at ε = {EPS:g}; masking did not"
elif held:
    lab_title = f"My lab: adversarial training held at ε = {EPS:g}"
else:
    lab_title = f"My lab: FGSM vs adversarial training at ε = {EPS:g}"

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
my own TensorFlow lab on MNIST with FGSM, adversarial training and a gradient-masking demonstration.""")

# ---- slide 2: problem, goals, scope ----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Small, invisible changes can flip a model's decision", "Problem definition · goals and scope")
text(s, MARGIN, 1.75, 6.2, 0.3, "THE PROBLEM", size=12, color=ACCENT, bold=True, after=0, kind="label")
text(s, MARGIN, 2.1, 6.2, 2.2, ["Networks behave almost linearly, so an invisible perturbation can change their output "
     "(Goodfellow et al., 2015).",
     "Attackers need no training data: queries or a stand-in model can be enough (Vassilev et al., 2025)."],
     size=20, color=INK, after=14, spacing=1.08)
rx = 7.2
text(s, rx, 1.75, SW - MARGIN - rx, 0.3, "GOALS", size=12, color=TEAL, bold=True, after=0, kind="label")
bullets(s, rx, 2.1, SW - MARGIN - rx, 2.4, [
    "Compare attack families and their real-world impact.",
    "Rate defenses: which hold, which only look robust.",
    "Reproduce FGSM, adversarial training and gradient masking.",
], size=20, after=12, marker_color=TEAL)
strip(s, 4.95, 1.2, "**Scope:** inference-time evasion attacks on classifiers; poisoning appears only in the chart. "
      "My lab uses MNIST with TensorFlow, so sector evidence comes from published studies.", color=ACCENT, size=18)
footer(s, "Sources: Goodfellow et al. (2015); Vassilev et al. (2025).", 2)
notes(s, """The problem: models that score well on clean test data can be pushed to wrong answers by tiny, targeted
changes. Goodfellow and colleagues argued the cause is the near-linear behavior of networks in high dimensions. NIST's
2025 taxonomy shows attacks range from full white-box access to black-box query access. My goals are to compare attacks,
rate defenses and reproduce the core results myself. Scope: evasion attacks on classifiers; my lab uses MNIST, so
industry claims come from published case studies.""")

# ---- slide 3: attacks -------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "FGSM takes one gradient step; stronger attacks iterate", "Research on adversarial attacks")
rect(s, MARGIN, 1.75, 5.6, 2.1, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
rect(s, MARGIN, 1.75, 0.08, 2.1, ACCENT)
text(s, MARGIN + 0.3, 1.9, 5.1, 0.3, "FAST GRADIENT SIGN METHOD", size=12, color=ACCENT, bold=True, after=0,
     kind="label")
text(s, MARGIN + 0.3, 2.3, 5.1, 0.5, "x′ = x + ε · sign(∇ₓ J(θ, x, y))", size=22, color=NAVY, bold=True, after=0,
     kind="label")
text(s, MARGIN + 0.3, 2.95, 5.1, 0.85, "Moves each pixel by ε up the loss gradient: one cheap step "
     "(Goodfellow et al., 2015).", size=15, color=INK, after=0, spacing=1.05)
text(s, MARGIN, 4.1, 5.6, 0.3, "MEASURED IMPACT", size=12, color=ACCENT, bold=True, after=0, kind="label")
bullets(s, MARGIN, 4.45, 5.6, 1.9, [
    "Maxout net on MNIST: 89.4% error on FGSM inputs (Goodfellow et al., 2015).",
    "C&W attacks: 100% success, even on distilled networks (Carlini & Wagner, 2017).",
], size=15, after=8)
rx = 6.6
ATT = [
    (ACCENT, "PGD · iterative", "Repeated small FGSM steps, projected into the ε-ball (Madry et al., 2018)."),
    (NAVY, "C&W · optimization", "Finds the smallest change that flips the label (Carlini & Wagner, 2017)."),
    (GOLD, "Black-box · transfer or query", "Examples crafted on one model often fool another (Goodfellow et al., 2015)."),
    (RED, "Physical · patches", "Printed stickers or objects that survive the camera (Vassilev et al., 2025)."),
]
for i, (c_, lab_, body) in enumerate(ATT):
    y = 1.75 + i * 1.17
    rect(s, rx, y, SW - MARGIN - rx, 1.05, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, rx, y, 0.08, 1.05, c_)
    text(s, rx + 0.28, y + 0.1, SW - MARGIN - rx - 0.45, 0.28, lab_.upper(), size=11, color=c_, bold=True, after=0,
         kind="label")
    text(s, rx + 0.28, y + 0.4, SW - MARGIN - rx - 0.45, 0.6, body, size=15, color=INK, after=0, spacing=1.05)
footer(s, "Sources: Goodfellow et al. (2015, ICLR); Madry et al. (2018); Carlini & Wagner (2017); Vassilev et al. "
          "(2025).", 3)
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
    (TEAL, "Robust optimization", "Adversarial training", [
        "Train on attacked inputs, ideally PGD (Madry et al., 2018).",
        "Holds against PGD within the trained ε.",
        "Costs training time and some clean accuracy.",
    ], "VERDICT · BEST PRACTICAL DEFENSE"),
    (RED, "Obfuscation", "Gradient masking", [
        "Distillation, shattered or random gradients.",
        "7 of 9 ICLR 2018 defenses relied on it; 6 fully, 1 partly broken (Athalye et al., 2018).",
        "Distillation fell to C&W (Carlini & Wagner, 2017).",
    ], "VERDICT · FALSE SENSE OF SECURITY"),
    (ACCENT, "Provable", "Certified defenses", [
        "Randomized smoothing proves a safe radius (Cohen et al., 2019).",
        "49% certified top-1 on ImageNet at L2 below 0.5.",
        "Guarantee is narrow: one norm, small radius.",
    ], "VERDICT · GUARANTEED BUT LIMITED"),
]
w4 = (SW - 2 * MARGIN - 2 * 0.25) / 3
for i, (c_, lab_, ttl, items, tag) in enumerate(DEF):
    x = MARGIN + i * (w4 + 0.25)
    rect(s, x, 1.75, w4, 4.6, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, 1.75, w4, 0.08, c_)
    text(s, x + 0.25, 1.95, w4 - 0.5, 0.3, lab_.upper(), size=11, color=c_, bold=True, after=0, kind="label")
    text(s, x + 0.25, 2.25, w4 - 0.5, 0.45, ttl, size=20, color=NAVY, bold=True, after=0)
    bullets(s, x + 0.25, 2.9, w4 - 0.45, 2.9, items, size=16, after=9, marker_color=c_)
    text(s, x + 0.25, 5.85, w4 - 0.45, 0.35, tag, size=12, color=c_, bold=True, after=0, kind="label")
footer(s, "Sources: Madry et al. (2018); Athalye et al. (2018, PMLR 80, pp. 274–283); Carlini & Wagner (2017); "
          "Cohen et al. (2019).", 4)
notes(s, """Three families of defense. Adversarial training, formalized by Madry and colleagues as robust optimization,
trains on worst-case inputs and remains the most reliable empirical defense, at the cost of training time and some clean
accuracy. Gradient masking makes gradients useless to the attacker without making the model robust. Athalye, Carlini
and Wagner found that 7 of 9 white-box defenses at ICLR 2018 relied on obfuscated gradients, and their attacks fully
circumvented 6 and partially circumvented 1. Defensive distillation, an earlier example, was broken by Carlini and
Wagner. Certified defenses such as randomized smoothing give a provable guarantee: Cohen and colleagues reported 49
percent certified top-1 accuracy on ImageNet for L2 perturbations below 0.5, but the guarantee covers only that norm
and radius.""")

# ---- slide 5: industry comparison chart ---------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Attack types vs. defense strategies", "Industry comparison chart")
COLS = ["Adversarial training", "Gradient masking / distillation", "Input transformation",
        "Certified / smoothing", "Detection / monitoring"]
S_, P_, W_, B_, N_ = ("Strong", F_STRONG), ("Partial", F_PART), ("Weak", F_WEAK), ("Bypassed", F_BYP), ("N/A", F_NA)
ROWS = [
    ("FGSM", "one-step gradient", [
        (S_, "trained-for threat"), (P_, "naive FGSM only"), (P_, "noise can undo"),
        (S_, "inside radius"), (P_, "known patterns")],
     "Healthcare imaging"),
    ("PGD", "iterative gradient", [
        (S_, "within trained ε"), (B_, "BPDA attacks"), (B_, "broken at ICLR 2018"),
        (P_, "small radius only"), (W_, "adaptive evasion")],
     "Security tooling: red-team baseline"),
    ("C&W", "optimization", [
        (P_, "outside trained ε"), (B_, "100% success"), (W_, "adaptive attack"),
        (P_, "certified L2 only"), (W_, "adaptive evasion")],
     "Security tooling: robustness audits"),
    ("Black-box", "transfer or query", [
        (P_, "transfer drops"), (B_, "transfer bypasses"), (P_, "some help"),
        (P_, "radius holds"), (P_, "query monitoring")],
     "Finance: fraud scoring APIs"),
    ("Physical patch", "real-world object", [
        (W_, "not norm-bounded"), (W_, "no protection"), (P_, "may blur patch"),
        (W_, "outside the norm"), (P_, "anomaly checks")],
     "Security: cameras, biometrics"),
    ("Poisoning / backdoor", "training-time", [
        (N_, "inference defense"), (N_, "inference defense"), (W_, "triggers persist"),
        (N_, "evasion guarantee"), (P_, "data sanitization")],
     "Finance and healthcare retraining"),
]
lw, iw, cg = 2.0, 2.05, 0.05
cw = (SW - 2 * MARGIN - lw - iw - 6 * cg) / 5
y0, hh, rh = 1.5, 0.6, 0.6
for j, name in enumerate(COLS + ["Industry where it matters"]):
    x = MARGIN + lw + cg + j * (cw + cg)
    w_ = iw if j == 5 else cw
    rect(s, x, y0, w_, hh, TEAL if j == 5 else NAVY)
    text(s, x + 0.06, y0, w_ - 0.12, hh, name, size=12, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="label")
text(s, MARGIN, y0, lw, hh, ["Attack ↓", "Defense →"], size=12, color=MUTED, bold=True, after=0,
     anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, kind="label")
for i, (lab_, sub, cells, ind) in enumerate(ROWS):
    y = y0 + hh + cg + i * (rh + cg)
    rect(s, MARGIN, y, lw, rh, ACCENT)
    text(s, MARGIN + 0.12, y, lw - 0.2, rh, [f"**{lab_}**", sub], size=12, color=WHITE, anchor=MSO_ANCHOR.MIDDLE,
         after=0, spacing=1.0, kind="label")
    for j, ((rating, fill), ev) in enumerate(cells):
        x = MARGIN + lw + cg + j * (cw + cg)
        rect(s, x, y, cw, rh, fill)
        text(s, x + 0.08, y, cw - 0.14, rh, [f"**{rating}**", ev], size=12, color=INK, anchor=MSO_ANCHOR.MIDDLE,
             align=PP_ALIGN.CENTER, after=0, spacing=1.0, kind="matrix")
    x = MARGIN + lw + cg + 5 * (cw + cg)
    rect(s, x, y, iw, rh, WHITE, outline=TEAL)
    text(s, x + 0.1, y, iw - 0.16, rh, f"**{ind}**", size=12, color=TEAL, anchor=MSO_ANCHOR.MIDDLE,
         align=PP_ALIGN.CENTER, after=0, spacing=1.0, kind="matrix")
yl = y0 + hh + cg + len(ROWS) * (rh + cg) + 0.12
xl = MARGIN
for lab_, fill in [("Strong", F_STRONG), ("Partial", F_PART), ("Weak", F_WEAK), ("Bypassed", F_BYP),
                   ("N/A · not designed for it", F_NA)]:
    rect(s, xl, yl + 0.04, 0.32, 0.24, fill)
    text(s, xl + 0.4, yl, 2.6, 0.32, lab_, size=12, color=INK, after=0, anchor=MSO_ANCHOR.MIDDLE, kind="label")
    xl += 0.55 + 0.09 * len(lab_) + 0.15
text(s, xl + 0.1, yl, SW - MARGIN - xl - 0.1, 0.32, "No column is Strong throughout: layer defenses.", size=14,
     color=NAVY, bold=True, after=0, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.RIGHT)
footer(s, "Ratings: author's synthesis of Madry et al. (2018); Athalye et al. (2018); Carlini & Wagner (2017); "
          "Cohen et al. (2019); Cartella et al. (2021); Finlayson et al. (2019); Vassilev et al. (2025).", 5)
notes(s, """Rows are attack types, columns are defenses, and each cell is my rating from the cited literature.
Adversarial training is strong against the gradient attacks it trains on, partial outside its epsilon, and not designed
for patches or poisoning. Gradient masking and distillation are rated bypassed for PGD, C&W and transfer attacks, based
on Athalye and colleagues and Carlini and Wagner. Input transformations were among the ICLR 2018 defenses broken by
adaptive attacks. Randomized smoothing is strong only inside its certified L2 radius. Detection and monitoring help with
query-based and training-time attacks but adaptive attackers can evade detectors. The last column names where each
attack matters most in industry.""")

# ---- slide 6: case studies ------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Money gives attackers a motive in both sectors", "Case studies · healthcare and finance")
cw6 = (SW - 2 * MARGIN - 0.3) / 2
CASES = [
    (RED, "Healthcare · Finlayson et al. (2019), Science", "Medical imaging and billing", [
        "Imperceptible noise can flip a medical image diagnosis.",
        "Billing and insurance payments create a motive to attack.",
        "**Risk:** a false negative delays care; a false positive drives needless treatment.",
    ]),
    (GOLD, "Finance · Cartella et al. (2021), AAAI SafeAI", "Fraud detection on tabular data", [
        "Adapted black-box attacks to imbalanced transaction data.",
        "100% attack success on their own fraud data.",
        "**Risk:** on a real production system, 80% of attacks lowered the risk score.",
    ]),
]
for k, (c_, lab_, ttl, items) in enumerate(CASES):
    x = MARGIN + k * (cw6 + 0.3)
    rect(s, x, 1.75, cw6, 3.85, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, 1.75, cw6, 0.08, c_)
    text(s, x + 0.25, 1.95, cw6 - 0.5, 0.3, lab_.upper(), size=12, color=c_, bold=True, after=0, kind="label")
    text(s, x + 0.25, 2.3, cw6 - 0.5, 0.45, ttl, size=20, color=NAVY, bold=True, after=0)
    bullets(s, x + 0.25, 2.95, cw6 - 0.45, 2.6, items, size=16, after=9, marker_color=c_)
strip(s, 5.85, 0.8, "**Lesson:** image and tabular models both fall to small, plausible edits; test defenses against "
      "adaptive attackers.", color=ACCENT, size=16)
footer(s, "Sources: Finlayson et al. (2019, Science 363(6433), pp. 1287–1289); Cartella et al. (2021).", 6)
notes(s, """Healthcare: Finlayson and colleagues, writing in Science, warn that medical machine learning is exposed
because adversarial noise can change a diagnosis and because the healthcare payment system creates incentives, for
example to push a claim toward a reimbursable code. Finance: Cartella and colleagues adapted state-of-the-art attacks to
imbalanced tabular fraud data (ZOO, Boundary, HopSkipJump), reached a 100% attack success rate on their own data with
changes hard to notice; of 44 adversarial transactions sent to a real production system, 80% got a lower risk score and
13.6% were accepted automatically. In both sectors the attacker has a financial motive and
the errors have real costs.""")

# ---- slide 7: my lab ------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, lab_title,
       "Own results · FGSM on MNIST with TensorFlow")
cd = XyChartData()
for name, key in [("Baseline CNN", "baseline"), ("PGD adversarially trained", "adv_trained")]:
    ser = cd.add_series(name)
    for e, a in zip(R["eps_list"], R["fgsm"][key]):
        ser.add_data_point(e, 100 * a)
text(s, MARGIN, 1.6, 6.3, 0.3, "FGSM ACCURACY (%) VS ε · MNIST TEST SET", size=12, color=ACCENT, bold=True,
     after=0, kind="label")
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(MARGIN), Inches(1.9), Inches(6.3), Inches(3.7), cd)
gf.name = "label"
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
for ser, c_ in zip(ch.plots[0].series, [MUTED, TEAL]):
    ser.format.line.color.rgb = c_
    ser.format.line.width = Pt(2.75)
    ser.smooth = False
    ser.marker.style = XL_MARKER_STYLE.CIRCLE
    ser.marker.size = 7
    ser.marker.format.fill.solid()
    ser.marker.format.fill.fore_color.rgb = c_
    ser.marker.format.line.color.rgb = c_
FAST = R.get("fast_fgsm_at")
fast_line = (f" Cheaper one-step FGSM training collapsed: {pct(FAST['fgsm_0.3'])} vs FGSM but {pct(FAST['pgd_0.3'])} "
             f"vs PGD at ε = 0.3." if FAST and FAST.get("catastrophic_overfitting") else "")
text(s, MARGIN, 5.7, 6.3, 0.75, f"Tuned CNN: {TUNE['chosen']}, validation {pct(TUNE['val_acc'])} "
     f"(default {pct(TUNE['default_val_acc'])}).{fast_line}", size=13, color=MUTED, after=0, kind="label")
rx = 7.25
end = hbars(s, rx, 1.6, SW - MARGIN - rx, f"Accuracy under attack at ε = {EPS:g}", [
    ("Baseline · FGSM", 100 * FG_B, pct(FG_B), MUTED),
    ("Adv. trained · FGSM", 100 * FG_A, pct(FG_A), TEAL),
    (f"Adv. trained · PGD-{PGD['steps']}", 100 * PGD["adv_trained"], pct(PGD["adv_trained"]), ACCENT),
    ("Masked · naive FGSM", 100 * MASK["fgsm_naive"], pct(MASK["fgsm_naive"]), GOLD),
    ("Masked · FGSM on logits", 100 * MASK["fgsm_logits"], pct(MASK["fgsm_logits"]), RED),
], lab_w=2.35, bar_h=0.4, gap=0.06)
bullets(s, rx, end + 0.1, SW - MARGIN - rx, 6.9 - end - 0.15, [
    f"**FGSM:** the baseline dropped from {pct(CLEAN_B)} to {pct(FG_B)}; adversarial training kept "
    f"{pct(FG_A)}, and {clean_line}",
    pgd_line,
    mask_line,
], size=13, after=5)
footer(s, f"Author's capstone notebook (TensorFlow/Keras, MNIST test set). Masked model: zero input gradient on "
          f"{pct(MASK['zero_grad_share'])} of test images.", 7)
notes(s, f"""These are my own results. I trained a convolutional network on MNIST in TensorFlow, tuned it
({TUNE['chosen']}), and attacked it with FGSM across epsilon values. At epsilon {EPS:g}, FGSM drove the baseline from
{pct(CLEAN_B)} to {pct(FG_B)}, while the adversarially trained model kept {pct(FG_A)}. Against {PGD['steps']}-step PGD
the adversarially trained model scored {pct(PGD['adv_trained'])} and the baseline {pct(PGD['baseline'])}. The defense
used three-step PGD during training;{fast_line.replace('ε', 'epsilon')} For the
masking demo I used a temperature-scaled softmax, as in defensive distillation, that saturates: the input gradient was exactly
zero on {pct(MASK['zero_grad_share'])} of test images, so naive FGSM left accuracy at {pct(MASK['fgsm_naive'])}, but
the same attack computed on the logits dropped it to {pct(MASK['fgsm_logits'])}. That is Athalye and colleagues'
point reproduced at small scale.""")

# ---- slide 8: ethics and reflection --------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Ethics and reflection: robustness is a safety property", "Ethics · self-reflection")
cw8 = (SW - 2 * MARGIN - 0.3) / 2
rect(s, MARGIN, 1.75, cw8, 4.85, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
rect(s, MARGIN, 1.75, cw8, 0.08, RED)
text(s, MARGIN + 0.25, 1.95, cw8 - 0.5, 0.3, "ETHICAL TRADE-OFFS", size=12, color=RED, bold=True, after=0,
     kind="label")
bullets(s, MARGIN + 0.25, 2.35, cw8 - 0.45, 4.1, [
    "**False negatives:** missed fraud or diagnoses harm people who never see the model.",
    "**False positives:** blocked payments, extra tests; robustness can cost clean accuracy.",
    "**Privacy:** query monitoring logs user data; keep it minimal.",
    "**Honest claims:** report adaptive-attack results, not naive ones.",
], size=18, after=9, marker_color=RED)
rx = MARGIN + cw8 + 0.3
rect(s, rx, 1.75, cw8, 4.85, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
rect(s, rx, 1.75, cw8, 0.08, TEAL)
text(s, rx + 0.25, 1.95, cw8 - 0.5, 0.3, "WHAT I TAKE FORWARD", size=12, color=TEAL, bold=True, after=0,
     kind="label")
bullets(s, rx + 0.25, 2.35, cw8 - 0.45, 4.1, [
    "**Modules 6, 8, 9:** I now attack my own models before trusting them.",
    "**Modules 10–12:** federated learning, differential privacy and ethics showed security, privacy and "
    "fairness trade off.",
    "**Module 13, Capstone 7:** forensics and my phishing detector: what convinces a skeptic?",
    "**Next:** AI security, AI safety or healthcare AI, where these failures cost most.",
], size=18, after=9, marker_color=TEAL)
footer(s, "Course labs: AAI6680 Modules 6–13 and Capstone 7 (author's own work).", 8)
notes(s, """Ethics first. In fraud detection and medicine, a false negative harms someone outside the system, while a
false positive blocks a payment or orders an unnecessary test. Adversarial training can trade a little clean accuracy
for robustness, and monitoring for query attacks means storing user queries, which raises privacy questions I first
met in the differential privacy module. On reflection, the course changed how I evaluate models: in Modules 6, 8 and 9 I
broke my own models with evasion attacks, Modules 10 to 12 showed privacy and fairness trade-offs, and Module 13 and my
phishing detector capstone made me think about evidence that holds up. I want to work in AI security, AI safety or
healthcare AI, and this capstone showed me that a defense only counts once it survives an adaptive attack.""")

# ---- slide 9: references -------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "References", "APA 7th edition")
REFS = [
    "Athalye, A., Carlini, N., & Wagner, D. (2018). Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. *Proceedings of the 35th International Conference on Machine Learning, PMLR 80*, 274–283. https://proceedings.mlr.press/v80/athalye18a.html",
    "Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks. In *2017 IEEE Symposium on Security and Privacy* (pp. 39–57). IEEE. https://doi.org/10.1109/SP.2017.49",
    "Cartella, F., Anunciacao, O., Funabiki, Y., Yamaguchi, D., Akishita, T., & Elshocht, O. (2021). Adversarial attacks for tabular data: Application to fraud detection and imbalanced data. *Proceedings of the Workshop on Artificial Intelligence Safety 2021 (SafeAI 2021)* (CEUR Workshop Proceedings, Vol. 2808). https://ceur-ws.org/Vol-2808/Paper_4.pdf",
    "Cohen, J. M., Rosenfeld, E., & Kolter, J. Z. (2019). Certified adversarial robustness via randomized smoothing. *Proceedings of the 36th International Conference on Machine Learning, PMLR 97*, 1310–1320. https://proceedings.mlr.press/v97/cohen19c.html",
    "Finlayson, S. G., Bowers, J. D., Ito, J., Zittrain, J. L., Beam, A. L., & Kohane, I. S. (2019). Adversarial attacks on medical machine learning. *Science, 363*(6433), 1287–1289. https://doi.org/10.1126/science.aaw4399",
    "Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing adversarial examples. *3rd International Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1412.6572",
    "Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. *6th International Conference on Learning Representations (ICLR 2018)*. https://arxiv.org/abs/1706.06083",
    "Vassilev, A., Oprea, A., Fordyce, A., Anderson, H., Davies, X., & Hamin, M. (2025). *Adversarial machine learning: A taxonomy and terminology of attacks and mitigations* (NIST AI 100-2e2025). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.AI.100-2e2025",
]
box = text(s, MARGIN, 1.5, SW - 2 * MARGIN, 5.4, REFS, size=13, color=INK, after=6, spacing=1.0, kind="ref")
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


# ---- word count for slides 2-8 ---------------------------------------------------------------------------
def words(shape):
    """Tokens that contain a letter or digit; separators such as "·" and "=" are not words."""
    if not shape.has_text_frame:
        return 0
    return sum(1 for t in shape.text_frame.text.split() if re.search(r"[A-Za-z0-9]", t))


tot = {"title": 0, "prose": 0, "matrix": 0, "label": 0}
for idx, sl in enumerate(prs.slides, start=1):
    if not 2 <= idx <= 8:
        continue
    per = {"title": 0, "prose": 0, "matrix": 0, "label": 0}
    for sh in sl.shapes:
        if sh.name in per:
            per[sh.name] += words(sh)
    for k in tot:
        tot[k] += per[k]
    print(f"slide {idx}: title+kicker {per['title']}, body prose {per['prose']}, matrix cells {per['matrix']}, "
          f"chart/label text {per['label']}")
print(f"slides 2-8: title+kicker {tot['title']}, body prose {tot['prose']}, matrix cells {tot['matrix']}, "
      f"chart/label text {tot['label']}; titles + body = {tot['title'] + tot['prose']}")
