"""Build the Module 8 real-world adversarial attacks deck (16:9, ten slides) with python-pptx.

Usage:  uv run --quiet --with python-pptx python build_deck.py
Output: Bandari_Ruthvik_Nath_Module8_Real_World_Adversarial_Attacks.pptx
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
OUT = HERE / "Bandari_Ruthvik_Nath_Module8_Real_World_Adversarial_Attacks.pptx"
DATE = "November 5, 2026"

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


def case_card(slide, x, y, w, h, color, sector, title, body, size=15):
    rect(slide, x, y, w, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(slide, x, y, w, 0.08, color)
    text(slide, x + 0.25, y + 0.22, w - 0.5, 0.3, sector.upper(), size=11, color=color, bold=True, after=0)
    text(slide, x + 0.25, y + 0.5, w - 0.5, 0.45, title, size=17, color=NAVY, bold=True, after=0, spacing=1.0)
    text(slide, x + 0.25, y + 1.0, w - 0.5, h - 1.05, body, size=size, color=INK, after=4, spacing=1.05)


CH5 = "Parisi (2019, Ch. 5)"

# ---- slide 1: title ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, SH, NAVY)
rect(s, MARGIN, 1.4, 0.9, 0.08, RED)
text(s, MARGIN, 1.65, 12.0, 1.7, ["Real-World Adversarial Attacks:", "A Risk Assessment Across Industries"],
     size=42, color=WHITE, bold=True, spacing=1.0, after=0)
text(s, MARGIN, 3.45, 12.0, 1.0, "Documented cases, a risk matrix, and anomaly-detection defenses",
     size=21, color=SOFT, spacing=1.1)
text(s, MARGIN, 4.85, 12.0, 1.4, ["Ruthvik Nath Bandari",
                                    "AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD", DATE],
     size=16, color=SOFT, after=4)
notes(s, """I am presenting as a risk-assessment analyst. The one threat I assess is adversarial attacks on machine
learning: deliberate manipulation of a model's inputs, training data or outputs so that it decides wrongly or leaks what it
knows. I review documented cases across industries, explain how attackers craft their inputs, rate the threats on a risk
matrix, and recommend mitigations based on the anomaly detection methods of Chapter 5 and the NIST and MITRE adversarial
machine learning frameworks.""")

# ---- slide 2: the threat and its impact -----------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "The threat: adversarial manipulation of ML decisions", "One threat and its impact")
text(s, MARGIN, 1.7, 12.1, 0.5, "Attackers make a model **decide wrongly**, for profit.",
     size=19, color=INK, after=0)
stat(s, MARGIN, 2.35, 3.9, "US$77M", "face-check tax fraud · ATLAS AML.CS0004", RED)
stat(s, MARGIN + 4.1, 2.35, 3.9, "US$3.4M", "ID.me benefit fraud · ATLAS AML.CS0017", RED)
stat(s, MARGIN + 8.2, 2.35, 3.9, "US$60", "potential poisoning cost · Carlini et al., 2024", GOLD)
VEC = [("CORE VECTOR", "Evasion", "Crafted input fools the model", ACCENT, 4.6),
       ("RELATED", "Poisoning", "Tainted training data", GOLD, 3.65),
       ("RELATED", "Privacy & extraction", "Queries leak data or the model", TEAL, 3.65)]
x = MARGIN
for k_, t_, d_, c_, w_ in VEC:
    rect(s, x, 4.05, w_, 1.55, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, x, 4.05, w_, 0.08, c_)
    text(s, x + 0.25, 4.25, w_ - 0.4, 0.3, k_, size=11, color=MUTED, bold=True, after=0)
    text(s, x + 0.25, 4.55, w_ - 0.4, 0.4, t_, size=20 if k_ == "CORE VECTOR" else 17, color=c_, bold=True, after=0)
    text(s, x + 0.25, 5.0, w_ - 0.4, 0.55, d_, size=14, color=INK, after=0)
    x += w_ + 0.2
text(s, MARGIN, 5.9, 12.1, 0.8, "*Analyst's inference:* finance, security tools, healthcare most exposed; "
     "evasion most common.", size=15, color=INK)
footer(s, "Sources: MITRE (n.d.); Carlini et al. (2024); Vassilev et al. (2025) for the attack classes. "
          "Ranking: author's inference.", 2)
notes(s, """The one threat I assess is adversarial manipulation of machine learning decision systems: an attacker crafts
what a model sees, or what it learns from, so that it makes the wrong decision, and the attacker profits. The impact is
financial first. MITRE ATLAS case AML.CS0004 documents two people in China who fooled a government tax system's face
recognition with hijacked camera feeds and fraudulently collected 77 million US dollars through invoices from a shell
company. Case AML.CS0017 documents a man who passed ID.me's identity checks with wigs and forged licences and collected at
least 3.4 million dollars in California unemployment benefits. Carlini and colleagues estimate that an attacker could have
poisoned 0.01 percent of the LAION-400M training set for about 60 dollars; that is a potential cost, not an incident.
Evasion is the core vector: a crafted input fools a trained model at the moment it is used. NIST's taxonomy places two
related vectors in the same threat: poisoning, which corrupts the training data, and privacy attacks such as membership
inference and model extraction, which use queries to leak training records or copy the model; extraction often prepares a
stronger evasion attack. My own reading of the cases that follow, not a NIST finding, is that finance and identity
verification, security products and healthcare are most exposed, and that evasion is the most common vector.""")

# ---- slide 3: documented cases ----------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Documented attacks across six domains", "Step 1 · case evidence")
cw, ch, gx, gy = 3.95, 2.2, 0.18, 0.2
CASES = [
    (ACCENT, "Autonomous vehicles", "Stop-sign stickers",
     "Read as Speed Limit 45 in 84.8% of frames from a moving vehicle.", "Eykholt et al., 2018"),
    (RED, "Facial recognition", "Tax-system camera hijack",
     "Stolen photos via virtual camera: **US$77M**.", "ATLAS AML.CS0004"),
    (RED, "Identity verification", "ID.me checks bypassed",
     "Wigs, forged licences: **US$3.4M**.", "ATLAS AML.CS0017"),
    (GOLD, "Malware detection", "Cylance bypassed (2019)",
     "Appended benign strings: universal bypass.", "ATLAS AML.CS0003"),
    (GOLD, "Spam filtering", "Proofpoint evaded (2019)",
     "Copied via leaked scores; emails passed.", "ATLAS AML.CS0008"),
    (TEAL, "Healthcare & finance", "Records, models leak",
     "Hospital membership >70% accurate; cloud models copied.", "Shokri et al., 2017; Tramèr et al., 2016"),
]
for k, (c_, sec, ttl, body, tag) in enumerate(CASES):
    x = MARGIN + (k % 3) * (cw + gx)
    y = 1.75 + (k // 3) * (ch + gy)
    rect(s, x, y, cw, ch, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, y, cw, 0.08, c_)
    text(s, x + 0.25, y + 0.2, cw - 0.5, 0.3, sec.upper(), size=11, color=c_, bold=True, after=0)
    text(s, x + 0.25, y + 0.48, cw - 0.5, 0.4, ttl, size=18, color=NAVY, bold=True, after=0)
    text(s, x + 0.25, y + 0.95, cw - 0.5, 0.8, body, size=16, color=INK, after=0, spacing=1.05)
    text(s, x + 0.25, y + ch - 0.38, cw - 0.5, 0.3, tag, size=11, color=MUTED, italic=True, after=0)
footer(s, "Sources: Eykholt et al. (2018); MITRE (n.d.); Shokri et al. (2017); Tramèr et al. (2016).", 3)
notes(s, """Six documented cases cover the domains in the brief. Autonomous vehicles: Eykholt and colleagues put black and
white stickers that resemble graffiti on a real stop sign, and a road-sign classifier read it as Speed Limit 45 in 100
percent of lab images and in 84.8 percent of video frames captured from a moving vehicle. Facial recognition: MITRE ATLAS
case AML.CS0004 describes attackers who bought identity data and high-definition face photos on a black market, turned the
photos into videos with blinking eyes, and injected them through a virtual camera on modified phones to pass a tax
system's face check; the scheme began in 2018 and collected 77 million dollars. Identity verification and fraud: in case
AML.CS0017 a man filed at least 180 false unemployment claims between October 2020 and December 2021 through ID.me and
received at least 3.4 million dollars; he was sentenced in May 2023. Malware detection: in 2019 Skylight Cyber
reverse-engineered CylancePROTECT and found that appending strings from benign files to malware bypassed it, because a
secondary model could override the core model (AML.CS0003). Spam filtering: researchers found that Proofpoint left model
scores in email headers, trained a copy of the model on them, and crafted emails that scored as safe; this is
CVE-2019-20634 (AML.CS0008). Privacy in healthcare and finance: Shokri and colleagues inferred whether a record was in a
model trained on Texas hospital discharge data with over 70 percent accuracy. Tramèr and colleagues extracted a decision
tree from BigML and a logistic regression model from Amazon Machine Learning that matched the targets on 100 percent of
tested inputs; that figure applies to those model types on those two services.""")

# ---- slide 4: how adversarial examples are crafted per domain --------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "How attackers craft adversarial inputs, by domain", "Step 2 · attack vectors")
STAGES = ["1  Learn", "2  Craft", "3  Deliver"]
ROWS4 = [
    ("Road signs", ACCENT, ["Optimise vs. model", "Graffiti-like stickers", "Real road sign"]),
    ("Face checks", RED, ["Buy photos and IDs", "Animate into video", "Virtual camera"]),
    ("Malware", GOLD, ["Patents, talks, logs", "Add benign strings", "Universal bypass"]),
    ("Spam filter", GOLD, ["Copy from leaked scores", "Test on the copy", "Emails pass as safe"]),
    ("Medical AI†", TEAL, ["Access the model", "Tiny pixel or code edits", "Image or claim filed"]),
]
lx, cx0, cwid, cgap, ry0, rh4 = MARGIN, 2.55, 3.15, 0.35, 1.75, 0.76
for j, st in enumerate(STAGES):
    x = cx0 + j * (cwid + cgap)
    rect(s, x, ry0, cwid, 0.5, NAVY)
    text(s, x, ry0, cwid, 0.5, st, size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
         after=0)
for i, (dom, c_, cells) in enumerate(ROWS4):
    y = ry0 + 0.65 + i * rh4
    rect(s, lx, y, 1.8, rh4 - 0.14, c_, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(s, lx, y, 1.8, rh4 - 0.14, dom, size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0)
    for j, cell in enumerate(cells):
        x = cx0 + j * (cwid + cgap)
        rect(s, x, y, cwid, rh4 - 0.14, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
        text(s, x + 0.12, y, cwid - 0.24, rh4 - 0.14, cell, size=15, color=INK, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, after=0)
        if j < 2:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + cwid + 0.06), Inches(y + (rh4 - 0.14) / 2 - 0.12),
                                   Inches(cgap - 0.12), Inches(0.24))
            a.fill.solid(); a.fill.fore_color.rgb = GREY
            a.line.fill.background(); a.shadow.inherit = False
text(s, MARGIN, 6.15, 12.1, 0.3, "† Medical AI: demonstrated (proof of concept), not a documented incident.",
     size=12, color=MUTED, italic=True, after=0)
footer(s, "Sources: Eykholt et al. (2018); MITRE (n.d.); Finlayson et al. (2019); Vassilev et al. (2025).", 4)
notes(s, """Across domains, attackers follow the same three steps: learn how the model behaves, craft an input that pushes
it over a decision boundary, and deliver that input through the channel the model trusts. For road signs, Eykholt and
colleagues optimised a perturbation against the classifier and printed it as stickers that look like graffiti. For face
checks, the tax-fraud attackers bought photos, animated them, and replaced the phone camera with a virtual feed. For
malware, Skylight learned how Cylance scored files from public talks, patents and verbose logging, then appended strings
from benign files. For spam, researchers trained a copy of Proofpoint's model from scores it left in email headers, tested
emails against the copy, and sent the ones that scored as safe. In medicine, Finlayson and colleagues showed a mole image
altered by a tiny amount per pixel that a model labelled malignant with 100 percent confidence, and they warn that
adversarial techniques could search for billing-code combinations that maximise reimbursement. The medical row is a
demonstrated proof of concept, not a documented crime. The pattern for a risk analyst is that most attacks start by
probing or copying the model, so exposed confidence scores and logs give attackers a head start; NIST notes that
black-box attackers with only query access can still craft adversarial examples.""")

# ---- slide 5: poisoning + evolution ---------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "How attacks evolved: lab to criminal tools", "Step 2 · poisoning and evolution")
TL = [("2016", "Tay poisoned; API models copied", GOLD),
      ("2017", "Hospital records inferred", TEAL),
      ("2018", "Stop-sign stickers", ACCENT),
      ("2018 on", "Face-check tax fraud", RED),
      ("2019", "Cylance, Proofpoint bypassed", GOLD),
      ("2020–21", "ID.me benefit fraud", RED),
      ("2024", "Deepfake KYC kit sold", RED)]
tx0, tx1, ty = MARGIN + 0.85, SW - MARGIN - 0.85, 2.55
line(s, tx0, ty, tx1, ty, NAVY, 2.5)
step = (tx1 - tx0) / (len(TL) - 1)
for i, (yr, lab, c_) in enumerate(TL):
    cx = tx0 + i * step
    dot(s, cx, ty, 0.32, c_)
    text(s, cx - 0.85, 1.8, 1.7, 0.4, yr, size=17, color=c_, bold=True, align=PP_ALIGN.CENTER, after=0)
    text(s, cx - 0.85, 2.88, 1.7, 0.9, lab, size=14, color=INK, align=PP_ALIGN.CENTER, after=0, spacing=1.0)
text(s, MARGIN, 4.0, 12.1, 0.3, "TRAINING-DATA POISONING", size=12, color=GOLD, bold=True, after=0)
for k, (sec, ttl, body, tag) in enumerate([
        ("Incident · 2016", "Tay learned from its attackers", "Abusive tweets retrained it; offline within 24 hours.",
         "ATLAS AML.CS0009"),
        ("Estimate · 2024", "Expired domains, swapped data", "0.01% of LAION-400M could be poisoned for about US$60.",
         "Carlini et al., 2024")]):
    x = MARGIN + k * 6.15
    rect(s, x, 4.38, 5.95, 2.0, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, 4.38, 5.95, 0.08, GOLD)
    text(s, x + 0.25, 4.56, 5.45, 0.3, sec.upper(), size=11, color=GOLD, bold=True, after=0)
    text(s, x + 0.25, 4.84, 5.45, 0.4, ttl, size=18, color=NAVY, bold=True, after=0)
    text(s, x + 0.25, 5.3, 5.45, 0.6, body, size=16, color=INK, after=0)
    text(s, x + 0.25, 5.98, 5.45, 0.3, tag, size=11, color=MUTED, italic=True, after=0)
footer(s, "Sources: MITRE (n.d., AML.CS0003, CS0004, CS0008, CS0009, CS0017, CS0034); Tramèr et al. (2016); "
          "Shokri et al. (2017); Eykholt et al. (2018); Carlini et al. (2024).", 5)
notes(s, """The timeline shows attack sophistication moving from research demonstrations to commercial products to tools
sold to criminals. In 2016 Microsoft's Tay chatbot was poisoned, and Tramèr and colleagues copied models from public
prediction APIs. In 2017 Shokri and colleagues showed membership inference on hospital data. In 2018 the stop-sign sticker
attack moved adversarial examples into the physical world, and in the same year the face-check tax-fraud scheme in China
began, according to MITRE ATLAS case AML.CS0004. In 2019 two commercial security products, Cylance and Proofpoint, were
bypassed. From October 2020 to December 2021 the ID.me benefit fraud ran. In 2024 Cato CTRL researchers found ProKYC, a
deepfake tool sold to criminals to defeat KYC face and liveness checks (AML.CS0034). Two poisoning examples stand out. Tay
used its Twitter conversations as training data; a coordinated group exploited its repeat-after-me feature to skew that
data, and Microsoft took Tay offline within 24 hours. In 2024 Carlini and colleagues showed that many web-scale datasets
are lists of URLs; by buying expired domains an attacker could swap the content, and they estimate that 0.01 percent of
LAION-400M or COYO-700M could have been poisoned for about 60 dollars. That is an estimate of what an attacker could do,
not a recorded incident. NIST's 2025 edition of its taxonomy adds generative AI attacks, which shows how fast the field is
moving.""")

# ---- slide 6: risk assessment matrix -----------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Risk assessment matrix: likelihood × impact", "Risk assessment")
gx0, gy0, cell = 2.0, 1.75, 0.82      # grid origin (top-left) and cell size
LEVEL = lambda L, I: L * I              # noqa: E731
L_ANCH = ["Rare", "Unlikely", "Possible", "Likely", "Almost certain"]
I_ANCH = ["Minor", "Limited", "Moderate", "Major", "Severe"]
for li in range(5):          # likelihood 1..5 left→right
    for ii in range(5):      # impact 5..1 top→bottom
        L, I = li + 1, 5 - ii
        sc = LEVEL(L, I)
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
# (num, likelihood, impact, offset_x, offset_y, colour, legend text)
THREATS = [
    (1, 5, 4, -0.18, 0, RED, "Face/ID-check bypass (finance)"),
    (2, 5, 4, 0.18, 0, GOLD, "Malware, spam-filter evasion (security)"),
    (3, 3, 4, 0, 0, GOLD, "Training-data poisoning (all)"),
    (4, 3, 3, 0, 0, TEAL, "Model extraction (finance)"),
    (5, 2, 4, 0, 0, TEAL, "Membership inference (healthcare)"),
    (6, 2, 5, 0, 0, ACCENT, "Perception evasion (vehicles)"),
    (7, 2, 3, 0, 0, TEAL, "Adversarial claims, PoC (healthcare)"),
]
for n, L, I, ox, oy, c_, _ in THREATS:
    cx = gx0 + (L - 0.5) * cell + ox
    cy = gy0 + (5 - I + 0.5) * cell + oy
    dot(s, cx, cy, 0.36, c_, str(n), size=13)
lx0 = 6.45
text(s, lx0, 1.75, 6.3, 0.3, "THREATS RATED: LIKELIHOOD × IMPACT", size=12, color=ACCENT, bold=True, after=0)
for k, (n, L, I, _, _, c_, desc) in enumerate(THREATS):
    y = 2.12 + k * 0.42
    dot(s, lx0 + 0.16, y + 0.13, 0.28, c_, str(n), size=11)
    text(s, lx0 + 0.45, y, 5.4, 0.35, desc, size=13, color=INK, after=0)
    text(s, lx0 + 5.85, y, 0.55, 0.35, f"{L}×{I}", size=12, color=MUTED, align=PP_ALIGN.RIGHT, after=0)
rect(s, lx0, 5.2, 6.3, 1.25, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
text(s, lx0 + 0.25, 5.3, 5.85, 1.35, [
    "**Likelihood:** incidents, tools, access needed.",
    "**Impact:** money, safety, privacy.",
    "*Author's ratings. PoC = proof of concept.*",
], size=13, color=INK, after=3)
footer(s, "Ratings: author's assessment. Evidence: MITRE (n.d.); Carlini et al. (2024); Shokri et al. (2017); "
          "Eykholt et al. (2018); Finlayson et al. (2019).", 6)
notes(s, """The risk matrix rates seven threats on a five-point likelihood scale and a five-point impact scale; these are my
ratings from the evidence on the earlier slides. Likelihood rises when real incidents are documented, when tools are sold,
and when the attacker needs little access. Impact reflects money lost, safety, and privacy or regulatory harm. Face and
identity-check bypass for fraud is almost certain, with real losses of 77 million and 3.4 million dollars and a deepfake
KYC tool on sale, so it sits in the critical corner with malware and spam-filter evasion, which security vendors face from
adaptive attackers every day. Training-data poisoning is possible and high impact, because Carlini showed it is cheap and
Tay showed it works on live systems. Model extraction is possible with moderate impact: the model is stolen intellectual
property and a stepping stone to stronger attacks, as NIST notes. Membership inference on patient data is less likely
because it needs public query access to a model trained on that data, but a breach of health records is severe. Physical
attacks on vehicle perception are rated unlikely, since I found lab demonstrations but no documented criminal case, yet
their impact is the highest because lives are at stake. Adversarial changes to medical images or billing codes are
plausible given the incentives Finlayson describes but are not yet documented, so I rate them unlikely with moderate
impact. The top-right cluster tells an organisation where to spend first.""")

# ---- slide 7: why sectors are susceptible -----------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Why some industries are more exposed", "Step 2 · susceptibility")
SECT = [
    (RED, "Finance & identity", "Camera-based onboarding; each pass pays.", "KYC face checks"),
    (TEAL, "Healthcare", "Medical fraud is “a $250 billion industry.”", "Claims review, imaging†"),
    (ACCENT, "Autonomous systems", "Anyone can alter inputs; errors can kill.", "Sign perception"),
]
for i, (c_, sec, why, app) in enumerate(SECT):
    x = MARGIN + i * (3.95 + 0.18)
    rect(s, x, 1.75, 3.95, 2.85, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, 1.75, 3.95, 0.08, c_)
    text(s, x + 0.25, 1.98, 3.45, 0.4, sec, size=20, color=c_, bold=True, after=0)
    text(s, x + 0.25, 2.5, 3.45, 0.3, "WHY SUSCEPTIBLE", size=11, color=MUTED, bold=True, after=0)
    text(s, x + 0.25, 2.8, 3.45, 0.8, why, size=17, color=INK, after=0)
    text(s, x + 0.25, 3.7, 3.45, 0.3, "HIGHEST-RISK APPLICATION", size=11, color=MUTED, bold=True, after=0)
    text(s, x + 0.25, 4.0, 3.45, 0.5, app, size=17, color=NAVY, bold=True, after=0)
text(s, MARGIN, 4.75, 12.1, 0.3, "† Medical AI: proof of concept, not a documented incident.",
     size=12, color=MUTED, italic=True, after=0)
text(s, MARGIN, 5.25, 12.1, 0.3, "SHARED RISK FACTORS", size=12, color=RED, bold=True, after=0)
FACT = ["Exposed scores", "Untrusted training data", "Direct payout"]
for i, f_ in enumerate(FACT):
    x = MARGIN + i * (3.95 + 0.18)
    rect(s, x, 5.6, 3.95, 0.8, WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2, outline=RULE)
    text(s, x, 5.6, 3.95, 0.8, f_, size=16, color=INK, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
         after=0)
footer(s, "Sources: Finlayson et al. (2019); MITRE (n.d.); Tramèr et al. (2016); Eykholt et al. (2018).", 7)
notes(s, """Three sectors are most exposed, for different reasons. Finance and identity verification rely on remote
onboarding that trusts whatever the camera sends, and each successful bypass pays out directly, as the tax-fraud and ID.me
cases show; the highest-risk application is KYC face and liveness checking, along with fraud scoring. Healthcare combines
strong incentives with sensitive data. Finlayson and colleagues write that medical fraud is "a $250 billion industry" and
argue that strong motives plus vulnerable algorithms make health care "a plausible ground zero for the emergence of
adversarial examples into real-world practice." Their mole-image and billing-code examples are demonstrations, not
documented incidents, which is why the slide marks medical AI as a proof of concept. Patient records used for training can
also leak through membership inference, as Shokri showed. Autonomous systems are exposed because anyone can alter a road
sign, and a wrong decision can be fatal. Three risk factors repeat across sectors: models that expose confidence scores,
as in Cylance's logs, Proofpoint's headers and the ML APIs Tramèr attacked; models that learn from untrusted data, as Tay
did; and decisions where each success pays out.""")

# ---- slide 8: mitigation with Chapter 5 + governance trend ---------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Mitigation: Chapter 5 anomaly detection plus AI risk governance", "AI concepts · current trend")
text(s, MARGIN, 1.75, 7.2, 0.3, "CHAPTER 5: LEARN NORMAL, SCORE DEVIATION", size=12, color=TEAL, bold=True,
     after=0)
MIT = [
    ("Evasion", "clean-input features", "autoencoder reconstruction error (Module 3)"),
    ("Extraction", "each client's query rate", "rate z-score → throttle"),
    ("Poisoning", "trusted training data", "outlier score → drop batch"),
]
for i, (atk, norm, score) in enumerate(MIT):
    y = 2.15 + i * 1.22
    rect(s, MARGIN, y, 1.6, 1.05, TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(s, MARGIN, y, 1.6, 1.05, atk, size=16, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0)
    rect(s, MARGIN + 1.75, y, 5.45, 1.05, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    text(s, MARGIN + 1.95, y + 0.1, 5.1, 0.4, f"**Normal:** {norm}", size=15, color=INK, after=0)
    text(s, MARGIN + 1.95, y + 0.53, 5.1, 0.45, f"**Flag:** {score}", size=15, color=INK, after=0)
text(s, MARGIN, 5.9, 7.2, 0.6, "**Limit:** detectors can be evaded; layer them.", size=15, color=MUTED)
rect(s, 8.15, 1.75, 4.6, 4.45, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
rect(s, 8.15, 1.75, 4.6, 0.08, ACCENT)
text(s, 8.4, 1.98, 4.1, 0.6, "TREND: AI RISK GOVERNANCE", size=12, color=ACCENT, bold=True, after=0)
bullets(s, 8.4, 2.45, 4.15, 4.0, [
    "**Risk register:** threats mapped to NIST classes and ATLAS cases.",
    "**Pre-release red teaming** replaying ATLAS cases.",
    "**Audit logs** of detector alerts.",
], size=18, after=20)
footer(s, f"Sources: {CH5} (anomaly-detection approach); Vassilev et al. (2025); MITRE (n.d.); Tramèr et al. (2016).", 8)
notes(s, """Chapter 5 of the textbook, Network Anomaly Detection with AI, frames detection as learning what normal looks
like and flagging what does not fit, instead of relying only on known attack signatures. I apply that approach to each
vector; the specific detectors are my choices, not techniques I am attributing to the chapter. Against evasion, learn the
feature statistics of clean inputs and score each new input by how badly an autoencoder trained on clean data reconstructs
it, the same reconstruction-error method I used in my Module 3 intrusion-detection lab; inputs with high error go to human
review or a safe fallback. Against model extraction, learn each client's usual query rate and spread and flag a client
whose rate today sits far above its own baseline, measured as a z-score; Tramèr's attacks relied on many systematic
queries, and Tramèr also suggests rounding confidence scores. Against poisoning, treat trusted historical data as normal
and score each new training batch with an unsupervised outlier detector, such as the Isolation Forest I compared in
Module 3, dropping outliers before retraining; NIST lists outlier detection among training-data sanitization methods.
Detection has limits: NIST notes that detecting adversarial examples is as difficult as building a defense, so these
checks must be layered with hidden scores, rate limits and human review. The current trend is AI risk governance. NIST AI
100-2 E2025 says its taxonomy is meant to inform standards for assessing and managing the security of AI systems by
establishing a common language, and it leaves risk tolerance to each organisation. MITRE ATLAS supplies real case studies.
In practice that means three accountability controls: a risk register in which each threat on my matrix carries its NIST
attack class, its ATLAS case and an owner; red-team testing before release that replays the ATLAS cases, which NIST
mentions alongside pre-deployment evaluations; and logging, so detector alerts become audit evidence.""")

# ---- slide 9: reflection ---------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Reflection: from building detectors to defending them", "What I learned")
MODS = [("M1", "Intrusion detection"), ("M3", "Autoencoder"), ("M4", "Fraud model"),
        ("M5", "Phishing filter"), ("M6", "Attacked my IDS"), ("M8", "Risk view")]
mw = (SW - 2 * MARGIN - 5 * 0.15) / 6
for i, (m, d_) in enumerate(MODS):
    x = MARGIN + i * (mw + 0.15)
    c_ = RED if m in ("M6", "M8") else ACCENT
    rect(s, x, 1.8, mw, 1.45, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, x, 1.8, mw, 0.08, c_)
    text(s, x + 0.18, 1.98, mw - 0.3, 0.4, m, size=22, color=c_, bold=True, after=0)
    text(s, x + 0.18, 2.5, mw - 0.3, 0.7, d_, size=16, color=INK, after=0, spacing=1.0)
bullets(s, MARGIN, 3.75, 12.1, 3.0, [
    "**Changed:** the models I built are the kind attackers beat.",
    "**Now I ask:** what does it expose, learn from, pay out?",
    "**Aspiration:** AI security and healthcare AI, red-teamed before deployment.",
], size=22, after=24)
footer(s, "AAI6680 AI for Cybersecurity: course labs and presentations, Modules 1–8.", 9)
notes(s, """Looking back across the course, in Modules 1, 3, 4 and 5 I built an intrusion detector on CICIDS-2017, an
autoencoder anomaly detector, a fraud detector and a phishing detector, and I judged each one by accuracy. In the Module 6
lab I attacked my own intrusion detector with FGSM and saw how small changes could hide attacks. This assignment widened
that view: the same kinds of models I built, fraud scoring, spam and phishing filters and malware classifiers, are the ones
attackers have beaten in the real world, sometimes for millions of dollars. As a result, the first questions I now ask about
any model are what it exposes, what data it learns from, and who profits from fooling it. My aspiration is to work in AI
security and in healthcare AI, building models that are red-teamed and monitored before they make decisions about money or
patients.""")

# ---- slide 10: references ---------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "References", "APA 7th edition")
REFS = [
    "Carlini, N., Jagielski, M., Choquette-Choo, C. A., Paleka, D., Pearce, W., Anderson, H., Terzis, A., Thomas, K., & Tramèr, F. (2024). Poisoning web-scale training datasets is practical. In *2024 IEEE Symposium on Security and Privacy (SP)* (pp. 407–425). IEEE. https://doi.org/10.1109/SP54263.2024.00179",
    "Eykholt, K., Evtimov, I., Fernandes, E., Li, B., Rahmati, A., Xiao, C., Prakash, A., Kohno, T., & Song, D. (2018). Robust physical-world attacks on deep learning visual classification. In *2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 1625–1634). IEEE. https://doi.org/10.1109/CVPR.2018.00175",
    "Finlayson, S. G., Bowers, J. D., Ito, J., Zittrain, J. L., Beam, A. L., & Kohane, I. S. (2019). Adversarial attacks on medical machine learning. *Science, 363*(6433), 1287–1289. https://doi.org/10.1126/science.aaw4399",
    "MITRE. (n.d.). *ATLAS: Adversarial threat landscape for artificial-intelligence systems* [Case studies AML.CS0003, AML.CS0004, AML.CS0008, AML.CS0009, AML.CS0017, AML.CS0034]. Retrieved November 5, 2026, from https://atlas.mitre.org/",
    "Parisi, A. (2019). *Hands-on artificial intelligence for cybersecurity: Implement smart AI systems for preventing cyber attacks and detecting threats and network anomalies*. Packt Publishing.",
    "Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017). Membership inference attacks against machine learning models. In *2017 IEEE Symposium on Security and Privacy (SP)* (pp. 3–18). IEEE. https://doi.org/10.1109/SP.2017.41",
    "Tramèr, F., Zhang, F., Juels, A., Reiter, M. K., & Ristenpart, T. (2016). Stealing machine learning models via prediction APIs. In *Proceedings of the 25th USENIX Security Symposium* (pp. 601–618). USENIX Association. https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/tramer",
    "Vassilev, A., Oprea, A., Fordyce, A., Anderson, H., Davies, X., & Hamin, M. (2025). *Adversarial machine learning: A taxonomy and terminology of attacks and mitigations* (NIST AI 100-2 E2025). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.AI.100-2e2025",
]
box = text(s, MARGIN, 1.6, SW - 2 * MARGIN, 5.2, REFS, size=14, color=INK, after=7, spacing=1.0)
for p in box.text_frame.paragraphs:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.35))))
    pPr.set("indent", str(-Emu(Inches(0.35))))
footer(s, "Chapter citation: Parisi (2019), Chapter 5 “Network Anomaly Detection with AI.”", 10)
notes(s, """These are the eight sources used in the deck, in APA 7th edition. Chapter 5 of Parisi's textbook supplies the
anomaly detection concepts, NIST AI 100-2 E2025 and MITRE ATLAS supply the taxonomy and the documented case studies, and
the five peer-reviewed papers supply the attack evidence for autonomous vehicles, healthcare, finance and web-scale
training data.""")

prs.save(OUT)
print(f"Wrote {OUT}")
