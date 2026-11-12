"""Build the Module 9 adversarial defense strategies deck (16:9, ten slides) with python-pptx.

Usage:  uv run --quiet --with python-pptx python build_deck.py
Output: Bandari_Ruthvik_Nath_Module9_Adversarial_Defense_Strategies.pptx
"""
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "Bandari_Ruthvik_Nath_Module9_Adversarial_Defense_Strategies.pptx"
DATE = "November 12, 2026"

# ---- palette (shared with the Module 6 deck) ----------------------------------------------------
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
# risk-matrix fills
R_LOW = RGBColor(0xDC, 0xEF, 0xE6)
R_MED = RGBColor(0xFB, 0xEB, 0xC8)
R_HIGH = RGBColor(0xF6, 0xD2, 0xB8)
R_CRIT = RGBColor(0xF1, 0xB9, 0xB2)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5
MARGIN = 0.6


# ---- helpers ----------------------------------------------------------------------------------
def rich(paragraph, text, size, color, bold=False, italic=False):
    """Add runs to a paragraph; **bold** and *italic* markers inside `text` are honoured."""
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
         anchor=MSO_ANCHOR.TOP, spacing=1.1, after=6, italic=False):
    """Text box. `paras` is a str or list of str (one paragraph each)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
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
    """Bulleted list with a coloured square marker drawn as a real bullet character."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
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
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if outline is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = outline
        s.line.width = Pt(1)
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


def dot(slide, cx, cy, d, fill, label="", size=12, fg=WHITE):
    o = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - d / 2), Inches(cy - d / 2), Inches(d), Inches(d))
    o.shadow.inherit = False
    o.fill.solid()
    o.fill.fore_color.rgb = fill
    o.line.color.rgb = WHITE
    o.line.width = Pt(1.5)
    tf = o.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    if label:
        rich(p, label, size, fg, bold=True)
    return o


def header(slide, title, kicker):
    rect(slide, 0, 0, 0.18, SH, ACCENT)
    text(slide, MARGIN, 0.42, SW - 2 * MARGIN, 0.3, kicker.upper(), size=12, color=ACCENT, bold=True)
    text(slide, MARGIN, 0.72, SW - 2 * MARGIN, 0.8, title, size=30, color=NAVY, bold=True, spacing=1.0)


def footer(slide, source, n):
    line(slide, MARGIN, SH - 0.55, SW - MARGIN, SH - 0.55, RULE, 0.75)
    text(slide, MARGIN, SH - 0.45, SW - 2 * MARGIN - 0.6, 0.3, source, size=11, color=MUTED)
    text(slide, SW - MARGIN - 0.5, SH - 0.45, 0.5, 0.3, str(n), size=11, color=MUTED, align=PP_ALIGN.RIGHT)


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = " ".join(body.split())


def stat(slide, x, y, w, value, label, color=ACCENT, h=1.35):
    rect(slide, x, y, w, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(slide, x, y, 0.08, h, color)
    text(slide, x + 0.3, y + 0.14, w - 0.45, 0.6, value, size=30, color=color, bold=True, after=0)
    text(slide, x + 0.3, y + 0.78, w - 0.45, h - 0.85, label, size=13, color=INK, after=0, spacing=1.0)




MSFT = "Microsoft Defender Security Research Team, 2019"
EUAI = "Regulation (EU) 2024/1689, 2024"


def card(slide, x, y, w, h, color):
    rect(slide, x, y, w, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(slide, x, y, w, 0.08, color)


# ---- slide 1: title ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, SH, NAVY)
rect(s, MARGIN, 1.4, 0.9, 0.08, TEAL)
text(s, MARGIN, 1.65, 12.0, 1.7, ["Defending AI Systems:", "Industry Adversarial Defense Strategies"],
     size=42, color=WHITE, bold=True, spacing=1.0, after=0)
text(s, MARGIN, 3.45, 12.0, 1.0, "What Google, Microsoft, Meta and Tesla do, what it costs, and what comes next",
     size=21, color=SOFT, spacing=1.1)
text(s, MARGIN, 4.85, 12.0, 1.4, ["Ruthvik Nath Bandari",
                                    "AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD", DATE],
     size=16, color=SOFT, after=4)
notes(s, """I am presenting as a cybersecurity defense strategist. In Module 8 I assessed adversarial attacks; this deck
looks at the other side: how major companies defend their AI systems, how well those defenses work, what they cost, which
defense technologies are emerging, and what regulators now require. Every number in the deck comes from a company
engineering publication, a peer-reviewed paper or the text of the EU AI Act, and the sources are on the last slide.""")

# ---- slide 2: four companies --------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "How four industry leaders defend their AI", "Step 1 · companies")
cw, ch, cy = (SW - 2 * MARGIN - 3 * 0.18) / 4, 4.3, 1.75
COS = [
    (ACCENT, "Google · Gemini 2.5", "Adversarial fine-tuning against prompt injection", "~47% lower",
     "attack success, 3 attacks (benchmark)", "Adaptive TAP: 94.6%; with warning: 6.2%.",
     "Shi et al., 2025"),
    (TEAL, "Microsoft · Defender AV", "Monotonic models in a stacked ensemble", "200,000",
     "devices/month where one monotonic model uniquely blocks malware (field)",
     "Clean features can't lower it.", MSFT),
    (GOLD, "Meta · LlamaFirewall", "Layered detectors guarding AI agents", "3 layers",
     "detector, LLM auditor, code scanner", "In production at Meta.",
     "Chennabasappa et al., 2025"),
    (RED, "Tesla · Autopilot", "No public defense disclosure found", "Reverse lane",
     "stickers misled Autopilot 2018.6.1", "Tesla: “not a real-world concern.”",
     "Tencent Keen Security Lab, 2019"),
]
for i, (c_, co, tech, val, lab_, body, tag) in enumerate(COS):
    x = MARGIN + i * (cw + 0.18)
    card(s, x, cy, cw, ch, c_)
    text(s, x + 0.22, cy + 0.22, cw - 0.4, 0.3, co.upper(), size=11, color=c_, bold=True, after=0)
    text(s, x + 0.22, cy + 0.52, cw - 0.4, 0.8, tech, size=16, color=NAVY, bold=True, after=0, spacing=1.0)
    text(s, x + 0.22, cy + 1.38, cw - 0.4, 0.5, val, size=24, color=c_, bold=True, after=0)
    text(s, x + 0.22, cy + 1.9, cw - 0.4, 0.75, lab_, size=13, color=MUTED, after=0, spacing=1.0)
    text(s, x + 0.22, cy + 2.72, cw - 0.4, 1.0, body, size=14, color=INK, after=0, spacing=1.05)
    text(s, x + 0.22, cy + ch - 0.55, cw - 0.4, 0.45, tag, size=11, color=MUTED, italic=True, after=0, spacing=1.0)
text(s, MARGIN, 6.25, 12.1, 0.4, "**Finding:** only Microsoft publishes a field figure.",
     size=16, color=INK, after=0)
footer(s, f"Sources: Shi et al. (2025); {MSFT.replace(', 2019', ' (2019)')}; Chennabasappa et al. (2025); "
          "Tencent Keen Security Lab (2019).", 2)
notes(s, """Google DeepMind adversarially fine-tuned Gemini 2.5 on prompt-injection attacks generated by its own automated
red-teaming. Across three adaptive attack techniques, attack success fell by about 47 percent on average compared with Gemini
2.0, a benchmark result from Google's own evaluation suite. But an adaptive TAP attack still
succeeded 94.6 percent of the time in the calendar scenario; adding a prompt-level warning defense to the adversarially
trained model brought that down to 6.2 percent. Microsoft's Defender antivirus adds monotonic models, which only weigh
malicious features, so attackers cannot evade them by adding clean features such as trusted certificates or strings copied
from games. They are combined with other classifiers in a stacked ensemble, and one of them uniquely blocks malware on an
average of 200,000 distinct devices a month; Microsoft notes they detect less malware overall than classic models. Meta's
LlamaFirewall, which the paper says is used in production at Meta, layers PromptGuard 2, a jailbreak detector, with
AlignmentCheck, an LLM that audits an agent's reasoning, and CodeShield, a static analyser for generated code; its
benchmark results are on the next slide. For Tesla I found no public description of adversarial
defenses. The public record is Tencent Keen Security Lab's 2019 research, in which small stickers on the road made
Autopilot version 2018.6.1 treat a fake lane as real and steer toward the reverse lane. Tesla's response, published by Keen
Lab, called it "not a real-world concern" because drivers can override Autopilot and should be ready to do so; in effect,
human supervision is Tesla's stated mitigation. That last point is my reading of Tesla's statement, not a Tesla claim.
A finding in itself: of the four companies, only Microsoft publishes a field number, measured on real customer devices;
Google's and Meta's numbers come from benchmarks and red-team suites, and none of the four publishes field attack rates.""")

# ---- slide 3: ensembles and distillation --------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Ensembles work in industry; defensive distillation does not", "Step 1 · ensembles")
lw = 6.55
card(s, MARGIN, 1.75, lw, 4.55, TEAL)
text(s, MARGIN + 0.3, 1.97, lw - 0.5, 0.3, "LAYERED DETECTORS · META ATTACK SUCCESS (BENCHMARK)", size=12, color=TEAL,
     bold=True, after=0)
BARS = [("No defense", 17.6, RED), ("PromptGuard 2", 7.5, GOLD), ("AlignmentCheck", 2.89, GOLD),
        ("Both layers", 1.75, TEAL)]
bx0, bmax = MARGIN + 2.25, 3.4
for i, (lab_, v, c_) in enumerate(BARS):
    y = 2.45 + i * 0.6
    text(s, MARGIN + 0.3, y, 1.9, 0.45, lab_, size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE, after=0)
    rect(s, bx0, y + 0.06, max(bmax * v / 17.6, 0.06), 0.33, c_)
    text(s, bx0 + bmax * v / 17.6 + 0.12, y, 1.0, 0.45, f"{v:g}%", size=14, color=INK, bold=True,
         anchor=MSO_ANCHOR.MIDDLE, after=0)
text(s, MARGIN + 0.3, 4.95, lw - 0.55, 1.2, [
    "**Microsoft:** stacked ensemble of hardened models.",
], size=15, color=INK, after=0)
rx, rw = MARGIN + lw + 0.2, SW - 2 * MARGIN - lw - 0.2
card(s, rx, 1.75, rw, 4.55, RED)
text(s, rx + 0.3, 1.97, rw - 0.5, 0.3, "DEFENSIVE DISTILLATION", size=12, color=RED, bold=True, after=0)
bullets(s, rx + 0.3, 2.4, rw - 0.55, 3.8, [
    "**Claimed:** attack success 95% → 0.5% (Papernot et al., 2016, as cited in Carlini & Wagner, 2017).",
    "**Broken:** C&W attacks: 100% success.",
    "**Industry:** no public production use found.†",
], size=16, after=14, marker_color=RED)
text(s, MARGIN, 6.4, 12.1, 0.3, "† Author's search, November 2026.", size=12, color=MUTED,
     italic=True, after=0)
footer(s, f"Sources: Chennabasappa et al. (2025); {MSFT.replace(', 2019', ' (2019)')}; Carlini & Wagner (2017).", 3)
notes(s, """Ensemble and layered defenses are the clearest industry success. Meta's numbers show why: on AgentDojo,
PromptGuard 2 alone cut attack success from 17.6 to 7.5 percent, AlignmentCheck alone to 2.89 percent, and both together to
1.75 percent, because the cheap classifier catches known patterns and the LLM auditor catches subtler goal hijacking.
Microsoft combines all its Defender classifiers in stacked ensembles, and its monotonic models detect malware that other
models miss when attackers add clean features. Defensive distillation is the opposite story. Carlini and Wagner note that
it was reported to cut the success of existing attacks from 95 percent to 0.5 percent, but their new attacks succeeded on
distilled and undistilled networks with 100 percent probability, so it did not significantly increase robustness. I
searched company engineering blogs and papers and found no public report of a major company using defensive distillation
in production; that is the result of my search, not proof that nobody uses it. The 95 to 0.5 percent figure is Papernot
and colleagues' 2016 result as reported by Carlini and Wagner. The only distillation in the Meta paper is ordinary knowledge
distillation that Meta is exploring to cut AlignmentCheck's latency, an efficiency technique, not defensive distillation.
The bars are benchmark results on AgentDojo; task utility fell from 47.7 to 42.7 percent with both layers.""")

# ---- slide 4: costs and trade-offs ---------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "The cost of robustness, and how teams cut it", "Step 1 · costs")
sw4 = (SW - 2 * MARGIN - 3 * 0.18) / 4
for i, (v, lab_, c_) in enumerate([
        ("6.9×", "PGD-7 training time (CIFAR-10)", RED),
        ("−7.8 pts", "clean accuracy (95.0% → 87.3%)", RED),
        ("31×", "ImageNet cost, 128 GPUs†", GOLD),
        ("110 s", "to certify one image (0.15 s to predict)", GOLD)]):
    stat(s, MARGIN + i * (sw4 + 0.18), 1.75, sw4, v, lab_, c_, h=1.5)
text(s, MARGIN, 3.37, 12.1, 0.62, [
    "**Derived:** ≈77 extra hours per CIFAR-10 model (5,418 − 780 min); no company publishes dollar costs.",
    "*† Xie et al., 2019, as cited in Shafahi et al., 2019.*"], size=13, color=INK, after=2)
text(s, MARGIN, 4.07, 12.1, 0.3, "HOW TEAMS BALANCE SECURITY AND PERFORMANCE", size=12, color=TEAL, bold=True,
     after=0)
BAL = [("Cheaper training (research)", "“Free” adversarial training: similar robustness, normal cost.",
        "Shafahi et al., 2019"),
       ("Smaller detectors", "22M PromptGuard 2: 19.3 vs. 92.4 ms.",
        "Chennabasappa et al., 2025"),
       ("Targeted fine-tuning", "Gemini 2.5 Flash kept a top LMArena score.",
        "Shi et al., 2025")]
for i, (t_, body, tag) in enumerate(BAL):
    x = MARGIN + i * (3.95 + 0.18)
    card(s, x, 4.42, 3.95, 1.95, TEAL)
    text(s, x + 0.25, 4.6, 3.45, 0.4, t_, size=17, color=NAVY, bold=True, after=0)
    text(s, x + 0.25, 5.02, 3.45, 0.9, body, size=15, color=INK, after=0, spacing=1.05)
    text(s, x + 0.25, 6.0, 3.45, 0.3, tag, size=11, color=MUTED, italic=True, after=0)
footer(s, "Sources: Shafahi et al. (2019); Cohen et al. (2019); Chennabasappa et al. (2025); Shi et al. (2025).", 4)
notes(s, """Robustness has a measurable price. In Shafahi and colleagues' CIFAR-10 table, a normally trained WideResNet
reached 95.01 percent clean accuracy in 780 minutes but 0 percent accuracy under a PGD-20 attack. Seven-step PGD
adversarial training raised PGD-20 accuracy to 45.84 percent, but it took 5,418 minutes, about 6.9 times longer, and clean
accuracy fell to 87.25 percent, a drop of 7.8 points. The same paper notes that K-step PGD training costs roughly K plus one
times more computation, and it reviews ImageNet work by Xie and colleagues that cost 31 times normal training and needed a
distributed implementation on 128 GPUs. Certified defenses move the cost to inference: Cohen and colleagues took 110 seconds
to certify one ImageNet image with 100,000 noise samples, although a plain prediction with 100 samples took 0.15 seconds.
As a derived figure, PGD-7 training took 5,418 minus 780, or 4,638 extra minutes, about 77 extra hours of training per
CIFAR-10 model; the paper does not state the GPU used for this table, so I do not convert it to GPU-hours or dollars, and
none of the company sources in this deck publishes a dollar cost for adversarial robustness. Teams balance this in three
ways. Cheaper training: Shafahi's free adversarial training reached 46.82 percent PGD-20
accuracy in 785 minutes, roughly the cost of normal training, though clean accuracy was 85.96 percent. Smaller detectors:
Meta offers a 22-million-parameter PromptGuard 2 that classifies in 19.3 milliseconds on an A100 against 92.4 for the
86-million version, with lower recall, 88.7 against 97.5 percent at a 1 percent false-positive rate. Targeted fine-tuning:
Google reports that adversarially trained Gemini 2.5 Flash scored 1,392 on the LMArena leaderboard at launch, matching other
top models, and argues that adversarial training need not hurt general capability if teams make a concerted effort.""")

# ---- slide 5: emerging technologies ---------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Emerging defenses: certified, detection, AI vs. AI", "Step 2 · emerging")
EM = [
    (ACCENT, "Certified defenses", "Randomized smoothing", "49%",
     "certified ImageNet accuracy, L2 0.5 (clean 67%)", "A proof, not a failed attack.",
     "Cohen et al., 2019"),
    (TEAL, "Detection", "Attack classifiers", "97.5%",
     "PromptGuard 2 recall, 1% FPR (benchmark)", "CodeShield: 96% precision on insecure code.",
     "Chennabasappa et al., 2025"),
    (GOLD, "AI vs. AI", "Attacker LLMs, auditor LLMs", "84%",
     "attack-success drop, LLM auditor (benchmark)", "Google's attacker LLMs create training attacks.",
     "Shi et al., 2025; Chennabasappa et al., 2025"),
]
for i, (c_, k_, t_, v, lab_, body, tag) in enumerate(EM):
    x = MARGIN + i * (3.95 + 0.18)
    card(s, x, 1.75, 3.95, 3.55, c_)
    text(s, x + 0.25, 1.95, 3.45, 0.3, k_.upper(), size=11, color=c_, bold=True, after=0)
    text(s, x + 0.25, 2.25, 3.45, 0.4, t_, size=18, color=NAVY, bold=True, after=0)
    text(s, x + 0.25, 2.72, 3.45, 0.5, v, size=28, color=c_, bold=True, after=0)
    text(s, x + 0.25, 3.27, 3.45, 0.55, lab_, size=13, color=MUTED, after=0, spacing=1.0)
    text(s, x + 0.25, 3.95, 3.45, 0.9, body, size=15, color=INK, after=0, spacing=1.05)
    text(s, x + 0.25, 4.9, 3.45, 0.3, tag, size=11, color=MUTED, italic=True, after=0)
rect(s, MARGIN, 5.5, 12.13, 0.9, NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
text(s, MARGIN + 0.3, 5.5, 11.6, 0.9, "**Lesson: test adaptively.** Reused attacks fell from 92% to 18% on Gemini 2.5; "
     "adaptive ones still hit 94.6%.", size=17, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, after=0)
footer(s, "Sources: Cohen et al. (2019); Chennabasappa et al. (2025); Shi et al. (2025).", 5)
notes(s, """Three defense technologies are emerging. Certified defenses give a mathematical guarantee instead of an
empirical one. Cohen and colleagues' randomized smoothing classifies many Gaussian-noised copies of an input and returns the
majority class; on ImageNet it certified 49 percent top-1 accuracy against any L2 perturbation smaller than 0.5, with 67
percent standard accuracy. Their paper points out that many heuristic defenses were later broken by stronger attacks, which
is exactly what a certificate prevents within its radius. I found no public report of certified defenses in a company
production system. Detection is the most deployed approach for language models: Meta's PromptGuard 2 detects 97.5 percent
of jailbreak attempts at a 1 percent false-positive rate, and CodeShield finds insecure generated code with 96 percent
precision and 79 percent recall. AI now sits on both sides. Google's automated red-teaming uses attacker models, such as an
actor-critic pair and a TAP-style attack, to generate prompt injections, and those attacks become adversarial training data
for Gemini. Meta's AlignmentCheck uses an LLM to audit an agent's chain of thought and cut AgentDojo attack success by 84
percent. The biggest lesson from Google is to evaluate adaptively: prompts optimised against Gemini 2.0 succeeded only 18
percent of the time on Gemini 2.5, and the authors say they would have wrongly concluded it was robust had they not run new
adaptive attacks, one of which reached 94.6 percent.""")

# ---- slide 6: regulation -------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Regulation: the EU AI Act will make robustness a legal duty", "Step 2 · regulation")
REG = [("Art. 15(1)", "Accuracy, robustness, cybersecurity over the lifecycle"),
       ("Art. 15(4)", "Backup or fail-safe plans"),
       ("Art. 15(5)", "“Prevent, detect, respond to, resolve and control for” poisoning, evasion, confidentiality attacks"),
       ("Art. 99(4)", "Fines up to €15M or 3% of turnover")]
for i, (art, body) in enumerate(REG):
    y = 1.75 + i * 1.12
    c_ = RED if art.startswith("Art. 99") else ACCENT
    rect(s, MARGIN, y, 1.75, 0.95, c_, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(s, MARGIN, y, 1.75, 0.95, art, size=16, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0)
    rect(s, MARGIN + 1.9, y, 5.2, 0.95, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    text(s, MARGIN + 2.1, y, 4.85, 0.95, body, size=15, color=INK, anchor=MSO_ANCHOR.MIDDLE, after=0,
         spacing=1.0)
card(s, 8.0, 1.75, 4.73, 2.95, TEAL)
text(s, 8.25, 1.97, 4.3, 0.3, "WHAT IT MEANS FOR DEFENDERS", size=12, color=TEAL, bold=True, after=0)
bullets(s, 8.25, 2.4, 4.3, 3.6, [
    "**Timing:** high-risk duties apply from Dec 2027 (Annex III) / Aug 2028 (Annex I) after the 2026 Digital Omnibus.",
    "**Threats, not techniques:** “appropriate to … the risks.”",
], size=16, after=16, marker_color=TEAL)
text(s, MARGIN, 6.3, 12.1, 0.3, "High-risk AI systems only.", size=12, color=MUTED,
     italic=True, after=0)
footer(s, "Source: Regulation (EU) 2024/1689 (2024), Articles 15, 99 and 113, as amended by Regulation (EU) 2026/1744.", 6)
notes(s, """The EU AI Act is the clearest regulatory driver. Article 15(1) requires high-risk AI systems to achieve an
appropriate level of accuracy, robustness and cybersecurity and to perform consistently across their lifecycle. Article
15(4) says robustness may be achieved through technical redundancy, including backup or fail-safe plans. Article 15(5)
requires resilience against unauthorised third parties who try to alter a system's use, outputs or performance, and its
last subparagraph names AI-specific threats: measures to prevent, detect, respond to, resolve and control for data
poisoning, model poisoning, inputs designed to make the model err, which it calls adversarial examples or model evasion,
confidentiality attacks and model flaws. Article 99(4) sets fines of up to 15 million euros or 3 percent of worldwide annual
turnover, whichever is higher, for breaches of provider obligations. The Act does not prescribe a technique: it says the
cybersecurity solutions must be appropriate to the relevant circumstances and the risks. So the defenses in this deck map
onto it: adversarial training and detectors answer 15(5), and ensembles and human override answer the redundancy and
fail-safe language of 15(4). My inference is that the adaptive red-team results Google and Meta publish are the kind of
evidence a provider would use to show compliance. On timing: the 2026 Digital Omnibus on AI, Regulation (EU) 2026/1744
of 8 July 2026, amended Article 113 so that these duties apply from 2 December 2027 for stand-alone high-risk systems
listed in Annex III and from 2 August 2028 for high-risk systems in products covered by Annex I legislation. It left
Article 15 unchanged and added a cap for small mid-cap companies to Article 99. That is why the title says "will make".""")

# ---- slide 7: defense strategy comparison chart ------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Defense strategy comparison chart", "Strategy chart")
COLS = [("Technique", 2.05), ("Category", 1.75), ("Public industry use", 2.0), ("Effectiveness", 2.35),
        ("Cost", 2.2), ("Action", 1.78)]
GO, MAYBE, NO = TEAL, GOLD, RED
ROWS = [
    ("Adversarial training", "Robust training", ACCENT, "Google (Gemini 2.5)", "~47% lower ASR (bench.)",
     "6.9× time, −7.8 pts (CIFAR-10 research)", "Use; test adaptively", GO),
    ("Ensemble / layers", "Architecture", TEAL, "Microsoft, Meta", "ASR 17.6% → 1.75% (bench.)",
     "Utility −5 pts; latency", "Default baseline", GO),
    ("Monotonic models", "Robust by design", TEAL, "Microsoft Defender", "200,000 devices/mo. (field)",
     "Lower overall detection", "Use for malware", GO),
    ("Attack detectors", "Detection", GOLD, "Meta (PromptGuard 2)", "97.5% recall (bench.)",
     "19–92 ms (22M–86M models)", "Front-line filter", GO),
    ("Randomized smoothing", "Certified", ACCENT, "None found", "49% certified (research)",
     "110 s/image; clean 67%", "Pilot, high stakes", MAYBE),
    ("Defensive distillation", "Robust training", RED, "None found", "Broken: 100% attack success",
     "Effort, no gain", "Avoid", NO),
    ("Human override", "Operational", GREY, "Tesla (driver)", "Not published",
     "Constant driver attention", "Backstop only", MAYBE),
]
tx, ty, hh, rh = MARGIN, 1.62, 0.42, 0.62
x = tx
for name, w in COLS:
    rect(s, x, ty, w - 0.04, hh, NAVY)
    text(s, x + 0.1, ty, w - 0.2, hh, name, size=13, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE, after=0)
    x += w
for r, (tech, cat, cc, use, eff, cost, act, ac) in enumerate(ROWS):
    y = ty + hh + 0.05 + r * rh
    rect(s, tx, y, sum(w for _, w in COLS) - 0.04, rh - 0.05, LIGHT if r % 2 == 0 else WHITE)
    cells = [tech, cat, use, eff, cost, act]
    x = tx
    for j, (val, (_, w)) in enumerate(zip(cells, COLS)):
        if j == 1:
            rect(s, x + 0.08, y + 0.1, 0.1, rh - 0.25, cc)
            text(s, x + 0.26, y, w - 0.3, rh - 0.05, val, size=13, color=INK, anchor=MSO_ANCHOR.MIDDLE, after=0,
                 spacing=1.0)
        elif j == 5:
            rect(s, x + 0.05, y + 0.08, w - 0.14, rh - 0.21, ac, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.3)
            text(s, x + 0.05, y + 0.08, w - 0.14, rh - 0.21, val, size=12, color=WHITE, bold=True,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0)
        else:
            text(s, x + 0.1, y, w - 0.2, rh - 0.05, val, size=13, color=NAVY if j == 0 else INK, bold=(j == 0),
                 anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0)
        x += w
text(s, MARGIN, 6.5, 12.1, 0.3, "“None found”: author's search. ASR: attack success rate. bench.: benchmark.", size=12, color=MUTED, italic=True, after=0)
footer(s, "Sources: as cited on slides 2–5. Actions: author's recommendations.", 7)
notes(s, """The chart compares seven defenses across one consistent set of columns: the category of defense, who
publicly uses it, the best effectiveness evidence, the cost, and my recommended action. Green means adopt, gold means use
with care, red means avoid. Adversarial training, ensembles, monotonic models and detectors all have public production use
and measured results, so they are the default stack, with adaptive testing because Google showed that static tests
overstate robustness. Randomized smoothing gives the only provable guarantee, but certification is slow and costs clean
accuracy, so I would pilot it only where a guarantee is worth that price, such as safety-critical perception. Defensive
distillation was broken by Carlini and Wagner and I found no production user, so I would not invest in it. Human override
is Tesla's stated mitigation; it is a necessary backstop that the EU AI Act's fail-safe language supports, but Tesla has
published no data on how well it works, and it depends on constant driver attention.""")

# ---- slide 8: risk assessment matrix ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Risk assessment matrix: residual risk and defense", "Risk assessment")
gx0, gy0, cell = 2.0, 1.75, 0.82
L_ANCH = ["Rare", "Unlikely", "Possible", "Likely", "Almost certain"]
I_ANCH = ["Minor", "Limited", "Moderate", "Major", "Severe"]
for li in range(5):
    for ii in range(5):
        L, I = li + 1, 5 - ii
        sc = L * I
        fill = R_LOW if sc <= 4 else R_MED if sc <= 9 else R_HIGH if sc <= 14 else R_CRIT
        rect(s, gx0 + li * cell, gy0 + ii * cell, cell, cell, fill, outline=WHITE)
for k in range(5):
    text(s, gx0 + k * cell - 0.05, gy0 + 5 * cell + 0.05, cell + 0.1, 0.5, [str(k + 1), L_ANCH[k]], size=10,
         color=MUTED, align=PP_ALIGN.CENTER, after=0, spacing=0.9)
    text(s, gx0 - 1.05, gy0 + k * cell + cell / 2 - 0.15, 1.0, 0.3, f"{I_ANCH[4 - k]}  {5 - k}", size=10, color=MUTED,
         align=PP_ALIGN.RIGHT, after=0)
text(s, gx0, gy0 + 5 * cell + 0.6, 5 * cell, 0.3, "LIKELIHOOD →", size=12, color=NAVY, bold=True,
     align=PP_ALIGN.CENTER, after=0)
lab = text(s, gx0 - 1.95, gy0 + 2.5 * cell - 0.15, 1.2, 0.3, "IMPACT →", size=12, color=NAVY, bold=True,
           align=PP_ALIGN.CENTER, after=0)
lab.rotation = -90
THREATS = [
    (1, 5, 4, 0, 0, RED, "Prompt injection on AI agents", "adversarial training"),
    (2, 4, 4, 0, 0, RED, "Malware evading ML antivirus", "monotonic ensemble"),
    (3, 3, 4, -0.18, 0, GOLD, "Training-data poisoning", "data checks"),
    (4, 3, 4, 0.18, 0, GOLD, "Trusting a broken defense", "adaptive red-teaming"),
    (5, 2, 5, 0, 0, ACCENT, "Stickers fool vehicle vision", "human override"),
    (6, 2, 4, 0, 0, TEAL, "Article 15 non-compliance", "documented tests"),
]
for n, L, I, ox, oy, c_, _, _ in THREATS:
    dot(s, gx0 + (L - 0.5) * cell + ox, gy0 + (5 - I + 0.5) * cell + oy, 0.36, c_, str(n), size=13)
lx0 = 6.45
text(s, lx0, 1.75, 6.3, 0.3, "THREAT  →  PRIORITY DEFENSE", size=12, color=ACCENT, bold=True, after=0)
text(s, lx0 + 5.6, 1.75, 0.7, 0.3, "L×I", size=12, color=ACCENT, bold=True, align=PP_ALIGN.RIGHT, after=0)
for k, (n, L, I, _, _, c_, thr, dfn) in enumerate(THREATS):
    y = 2.12 + k * 0.5 + (0.3 if n > 5 else 0)
    dot(s, lx0 + 0.16, y + 0.14, 0.28, c_, str(n), size=11)
    text(s, lx0 + 0.45, y, 5.3, 0.4, f"**{thr}** → {dfn}", size=13, color=INK, after=0)
    text(s, lx0 + 5.75, y, 0.55, 0.35, f"{L}×{I}", size=12, color=MUTED, align=PP_ALIGN.RIGHT, after=0)
    if n == 5:
        text(s, lx0 + 0.45, y + 0.33, 5.3, 0.3, "2019 demo; no field case known", size=12, color=MUTED,
             italic=True, after=0)
footer(s, "Ratings: author's assessment of residual risk. Evidence: sources cited on slides 2–6.", 8)
notes(s, """The matrix rates six threats on five-point likelihood and impact scales, as residual risk after the industry
defenses in this deck; the ratings are mine. Prompt injection on AI agents is almost certain and major, because Google's
adaptive attack still reached 94.6 percent against an adversarially trained Gemini 2.5; the priority defense is adversarial
training plus detectors and system-level layers. Malware that evades ML antivirus is likely and major, because Microsoft
reports attackers adding clean features such as trusted certificates; monotonic models inside an ensemble are the answer.
Training-data poisoning is possible and major; the EU AI Act names it explicitly, so data checks and detection are needed.
Trusting a broken defense is also possible and major: defensive distillation looked strong until Carlini and Wagner broke
it, and Gemini looked robust until adaptive attacks were run, so adaptive red-teaming is the control. Physical stickers
that fool vehicle vision are unlikely, since I found demonstrations such as Keen Lab's but no documented criminal case, yet
the impact is severe; human override is the stated mitigation, and I would add sensor redundancy, which is my inference
rather than a Tesla statement. The slide labels this rating "2019 demo; no field case known". Non-compliance with Article 15 is unlikely for a team that documents its robustness testing, but fines
reach 15 million euros or 3 percent of turnover, so the impact is major. All ratings are residual risk after the defenses
on slides 2 to 6.""")

# ---- slide 9: reflection --------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Reflection: from attacking models to defending them", "What I learned")
MODS = [("M1", "Intrusion detection"), ("M3", "Autoencoder IDS"), ("M4", "Fraud detection"),
        ("M6", "FGSM on my IDS"), ("M8", "PGD adversarial training"), ("M9", "FGSM training lab")]
mw = (SW - 2 * MARGIN - 5 * 0.15) / 6
for i, (m, d_) in enumerate(MODS):
    x = MARGIN + i * (mw + 0.15)
    c_ = RED if m in ("M6", "M8", "M9") else ACCENT
    rect(s, x, 1.8, mw, 1.45, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, x, 1.8, mw, 0.08, c_)
    text(s, x + 0.18, 1.98, mw - 0.3, 0.4, m, size=22, color=c_, bold=True, after=0)
    text(s, x + 0.18, 2.5, mw - 0.3, 0.7, d_, size=16, color=INK, after=0, spacing=1.0)
bullets(s, MARGIN, 3.75, 12.1, 3.0, [
    "**Learned:** adversarial training is a production tool with a real cost.",
    "**Now I ask:** did an adaptive attacker test this defense?",
    "**Aspiration:** AI security engineering: layered, red-teamed models.",
    "**Next step:** adaptive PGD checks on every model; my M9 FGSM-trained model scored 87% vs. FGSM, 18% vs. PGD.",
], size=20, after=18)
footer(s, "AAI6680 AI for Cybersecurity: course labs and presentations, Modules 1–9.", 9)
notes(s, """In Modules 1, 3, 4 and 5 I built an intrusion detector, an autoencoder anomaly detector, a fraud detector and a
phishing detector, and I judged them by accuracy. In Module 6 I attacked my own intrusion detector with FGSM, and in Module
8 I ran FGSM, PGD and Carlini-Wagner evasion attacks on MNIST and CIFAR-10 and trained models with PGD adversarial
training. This assignment showed me that the same technique is what Google uses on Gemini, and that its extra training time
and lost clean accuracy are budget decisions a company must make. It also changed my first question about any defense:
not whether it stops a fixed set of attacks, but whether an adaptive attacker has tried to break it, because both defensive
distillation and Gemini's early results looked strong until someone adapted. My aspiration is to work in AI security or
machine learning engineering, building models with layered defenses and adaptive red-team testing whose results could
stand as evidence under rules such as Article 15 of the EU AI Act. My concrete next step comes from my Module 9 lab on
Fashion-MNIST: adversarial training with FGSM raised accuracy against FGSM at epsilon 0.1 from 11.0 to 86.7 percent, but a
20-step PGD attack cut that model to 18.2 percent, a sign of gradient masking. So from now on every model I evaluate will
get an adaptive multi-step attack, not just the attack it was trained on.""")

# ---- slide 10: references ----------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "References", "APA 7th edition")
REFS = [
    "Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks. In *2017 IEEE Symposium on Security and Privacy (SP)* (pp. 39–57). IEEE. https://doi.org/10.1109/SP.2017.49",
    "Chennabasappa, S., Nikolaidis, C., Song, D., Molnar, D., Ding, S., Wan, S., Whitman, S., Deason, L., Doucette, N., Montilla, A., Gampa, A., de Paola, B., Gabi, D., Crnkovich, J., Testud, J.-C., He, K., Chaturvedi, R., Zhou, W., & Saxe, J. (2025). *LlamaFirewall: An open source guardrail system for building secure AI agents* (arXiv:2505.03574). arXiv. https://doi.org/10.48550/arXiv.2505.03574",
    "Cohen, J. M., Rosenfeld, E., & Kolter, J. Z. (2019). Certified adversarial robustness via randomized smoothing. In *Proceedings of the 36th International Conference on Machine Learning* (Vol. 97, pp. 1310–1320). PMLR. https://proceedings.mlr.press/v97/cohen19c.html",
    "Microsoft Defender Security Research Team. (2019, July 25). New machine learning model sifts through the good to unearth the bad in evasive malware. *Microsoft Security Blog*. https://www.microsoft.com/en-us/security/blog/2019/07/25/new-machine-learning-model-sifts-through-the-good-to-unearth-the-bad-in-evasive-malware/",
    "Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence and amending … (Artificial Intelligence Act). (2024). *Official Journal of the European Union*, L 2024/1689. https://data.europa.eu/eli/reg/2024/1689/oj (as amended by Regulation (EU) 2026/1744 of 8 July 2026)",
    "Shafahi, A., Najibi, M., Ghiasi, M. A., Xu, Z., Dickerson, J., Studer, C., Davis, L. S., Taylor, G., & Goldstein, T. (2019). Adversarial training for free! In *Advances in Neural Information Processing Systems 32* (NeurIPS 2019). https://proceedings.neurips.cc/paper_files/paper/2019/hash/7503cfacd12053d309b6bed5c89de212-Abstract.html",
    "Shi, C., Lin, S., Song, S., Hayes, J., Shumailov, I., Yona, I., Pluto, J., Pappu, A., Choquette-Choo, C. A., Nasr, M., Sitawarin, C., Gibson, G., Terzis, A., & Flynn, J. (2025). *Lessons from defending Gemini against indirect prompt injections* (arXiv:2505.14534). arXiv. https://doi.org/10.48550/arXiv.2505.14534",
    "Tencent Keen Security Lab. (2019, March 29). *Tencent Keen Security Lab: Experimental security research of Tesla Autopilot*. https://keenlab.tencent.com/en/2019/03/29/Tencent-Keen-Security-Lab-Experimental-Security-Research-of-Tesla-Autopilot/",
]
box = text(s, MARGIN, 1.55, SW - 2 * MARGIN, 5.35, REFS, size=13.5, color=INK, after=6, spacing=1.0)
for p in box.text_frame.paragraphs:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.35))))
    pPr.set("indent", str(-Emu(Inches(0.35))))
footer(s, "Secondary citations: Xie et al. (2019) via Shafahi et al. (2019); Papernot et al. (2016) via Carlini & Wagner (2017).", 10)
notes(s, """These are the eight sources in APA 7th edition: three peer-reviewed papers on attacks, certified defenses and
the cost of adversarial training; three company publications from Google DeepMind, Meta and Microsoft describing defenses
they use; Tencent Keen Security Lab's Tesla Autopilot research with Tesla's response; and the official text of the EU AI
Act, as amended in 2026 by the Digital Omnibus on AI, Regulation (EU) 2026/1744.""")

prs.save(OUT)
print(f"Wrote {OUT}")
