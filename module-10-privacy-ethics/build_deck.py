"""Build the Module 10 privacy and AI ethics deck (16:9, ten slides) with python-pptx.

Usage:  uv run --quiet --with python-pptx python build_deck.py
Output: Bandari_Ruthvik_Nath_Module10_Privacy_and_AI_Ethics.pptx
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
OUT = HERE / "Bandari_Ruthvik_Nath_Module10_Privacy_and_AI_Ethics.pptx"
DATE = "November 12, 2026"

# ---- palette (shared with the Module 6 and 8 decks) ----------------------------------------------------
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


def table_cell(slide, x, y, w, h, body, fill=LIGHT, size=12, color=INK, bold=False, align=PP_ALIGN.LEFT):
    rect(slide, x, y, w, h, fill)
    text(slide, x + 0.1, y, w - 0.2, h, body, size=size, color=color, bold=bold, align=align,
         anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0)


GDPR = "GDPR (2016)"
AIA = "AI Act (2024)"
RMF = "NIST (2023)"


def card(slide, x, y, w, h, color, label, ttl, body, tag=None, size=18):
    rect(slide, x, y, w, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(slide, x, y, w, 0.08, color)
    text(slide, x + 0.25, y + 0.2, w - 0.5, 0.3, label.upper(), size=11, color=color, bold=True, after=0)
    text(slide, x + 0.25, y + 0.5, w - 0.5, 0.45, ttl, size=19, color=NAVY, bold=True, after=0)
    text(slide, x + 0.25, y + 1.1, w - 0.5, h - 1.5, body, size=size, color=INK, after=12, spacing=1.08)
    if tag:
        text(slide, x + 0.25, y + h - 0.4, w - 0.5, 0.3, tag, size=11, color=MUTED, italic=True, after=0)


def strip(slide, y, h, body, color=RED, size=16):
    rect(slide, MARGIN, y, SW - 2 * MARGIN, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    rect(slide, MARGIN, y, 0.08, h, color)
    text(slide, MARGIN + 0.3, y, 11.6, h, body, size=size, color=INK, anchor=MSO_ANCHOR.MIDDLE, after=0)


# ---- slide 1: title ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, SH, NAVY)
rect(s, MARGIN, 1.4, 0.9, 0.08, TEAL)
text(s, MARGIN, 1.65, 12.0, 1.7, ["Privacy and AI Ethics", "in AI-Driven Cybersecurity"],
     size=42, color=WHITE, bold=True, spacing=1.0, after=0)
text(s, MARGIN, 3.45, 12.0, 1.0, "A compliance analyst's review", size=21, color=SOFT, spacing=1.1)
text(s, MARGIN, 4.85, 12.0, 1.4, ["Ruthvik Nath Bandari",
                                    "AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD", DATE],
     size=16, color=SOFT, after=4)
notes(s, """I am presenting as a compliance analyst. The question is how organizations use AI and analytics for
security, such as insider-risk monitoring, workforce monitoring and facial recognition for loss prevention, while staying
within privacy law and acting ethically. Step 1 analyses privacy regulation through three organizations and the
privacy-by-design choices they made or were ordered to make. Step 2 covers ethics: bias, governance frameworks and
transparency. A comparison chart of four frameworks closes the analysis, followed by my reflection.""")

# ---- slide 2: the tension ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Security AI runs on personal data", "The tension")
stat(s, MARGIN, 1.8, 3.9, "€20M / 4%", "GDPR maximum fine", RED)
stat(s, MARGIN + 4.1, 1.8, 3.9, "€35M / 7%", "AI Act maximum, banned AI", RED)
stat(s, MARGIN + 8.2, 1.8, 3.9, "5 years", "Rite Aid face-recognition ban", GOLD)
LEV = [("Recital 49", "Security can be a legitimate interest"),
       ("Art. 22", "No solely automated significant decisions"),
       ("Art. 25", "Privacy by design and default"),
       ("Art. 35", "DPIA before risky monitoring")]
text(s, MARGIN, 3.5, 12.1, 0.3, "GDPR LEVERS FOR SECURITY TEAMS", size=12, color=ACCENT, bold=True, after=0)
lw = (SW - 2 * MARGIN - 3 * 0.2) / 4
for i, (k_, d_) in enumerate(LEV):
    x = MARGIN + i * (lw + 0.2)
    rect(s, x, 3.9, lw, 2.0, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, x, 3.9, lw, 0.08, ACCENT)
    text(s, x + 0.22, 4.1, lw - 0.4, 0.4, k_, size=19, color=ACCENT, bold=True, after=0)
    text(s, x + 0.22, 4.65, lw - 0.4, 1.1, d_, size=18, color=INK, after=0, spacing=1.05)
footer(s, f"Sources: {GDPR}, Recital 49, Arts. 22, 25, 35, 83; {AIA}, Art. 99; FTC (2023).", 2)
notes(s, """AI-driven security tools process personal data: network and endpoint logs, badge and scanner events, email
content and camera images all relate to identifiable people. That puts them under privacy law. The stakes are real: under
GDPR Article 83(5) the most serious infringements can cost up to 20 million euros or 4 percent of worldwide annual
turnover, whichever is higher, and under AI Act Article 99(3) prohibited AI practices can cost up to 35 million euros or 7
percent. In the US, the FTC banned Rite Aid from using facial recognition for surveillance for five years. Four GDPR
provisions frame every security deployment. Recital 49 accepts that processing personal data to protect network and
information security is a legitimate interest, but only to the extent strictly necessary and proportionate, and it names
examples such as stopping unauthorised access, malicious code and denial-of-service attacks. Article 22 gives people the
right not to be subject to a decision based solely on automated processing that significantly affects them. Article 25
requires data protection by design and by default, so that only data necessary for each purpose is processed. Article 35
requires a data protection impact assessment before processing likely to be high risk, including systematic evaluation
of people by automated processing.""")

# ---- slide 3: step 1 organizations -------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Three security-monitoring cases", "Step 1: Privacy regulation analysis")
cw, gx = 3.95, 0.18
ORGS = [
    (ACCENT, "Insider / workforce monitoring", "Amazon France Logistique",
     ["**Challenge:** per-worker scanner indicators.",
      "**Impact:** €32M cut to €15M; 3 contested indicators lawful, 31-day blanket retention not; "
      "weak camera-software access (Art. 32) upheld."]),
    (TEAL, "Insider-risk detection", "Microsoft Purview",
     ["**Challenge:** spot insider data leakage.",
      "**Response:** pseudonyms by default; role-based access; audit logs."]),
    (GOLD, "Loss-prevention AI", "Rite Aid",
     ["**Challenge:** in-store face matching, 2012–2020.",
      "**Impact:** thousands of false matches; five-year ban."]),
]
for k, (c_, lab_, ttl, body) in enumerate(ORGS):
    card(s, MARGIN + k * (cw + gx), 1.75, cw, 4.75, c_, lab_, ttl, body, size=19)
footer(s, "Sources: Conseil d'État (2025); Microsoft (2026); FTC (2023).", 3)
notes(s, """Three organizations show how privacy law shapes security monitoring of people. First, Amazon France
Logistique used handheld scanners in its warehouses to compute indicators on each employee, such as idle time and the
interval between barcode scans. The CNIL fined it 32 million euros in December 2023. On appeal, the Conseil d'Etat ruled on
23 December 2025 that the three contested indicators, including idle time, could rest on legitimate interest under GDPR
Article 6(1)(f), and reduced the fine to 15 million euros. It upheld the finding that keeping all indicators for 31 days,
whatever their purpose, breached data minimisation. Amazon did not contest two breaches of Article 32, the GDPR's security
duty, for insufficient measures securing access to the video-surveillance software that ran cameras in one warehouse, or
the information failures under Articles 12 and 13. That is the cybersecurity lesson inside a privacy case: the monitoring
system itself must be secured. Second, Microsoft Purview Insider Risk Management correlates signals to identify insider
risks such as IP theft, data leakage and security violations. Microsoft states that it is built with privacy by design:
users are pseudonymized by default, and role-based access controls and audit logs are in place. Third, Rite Aid used AI
facial recognition in hundreds of US stores from 2012 to 2020 to identify people it considered likely shoplifters. The FTC
says the system generated thousands of false-positive matches, that employees followed and accused customers because of
them, and that Rite Aid did not test accuracy. Its order bans the technology for surveillance for five years and requires
Rite Aid to delete the images and any algorithms or products built from them.""")

# ---- slide 4: step 1 privacy by design ------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Privacy by design: chosen, ordered or recommended", "Step 1: Privacy regulation analysis")
text(s, MARGIN, 1.75, 12.1, 0.3, "PRIVACY BY DESIGN (ART. 25), LABELLED BY SOURCE", size=12, color=TEAL,
     bold=True, after=0)
PBD = [("Amazon", "design choice", "Idle time flagged only after 10 minutes.", TEAL),
       ("Microsoft", "design choice", "Analysts see pseudonyms (“AnonIS8-988”) by default.", TEAL),
       ("Rite Aid", "FTC-ordered", "Delete biometrics within five years.", GOLD),
       ("Analyst", "recommendation", "Purpose-based retention; federated learning.", ACCENT)]
for i, (org, kind, d_, c_) in enumerate(PBD):
    y = 2.15 + i * 1.1
    rect(s, MARGIN, y, 2.9, 0.95, c_, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(s, MARGIN, y, 2.9, 0.95, [f"**{org}**", kind], size=16, color=WHITE, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0)
    rect(s, MARGIN + 3.05, y, SW - 2 * MARGIN - 3.05, 0.95, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    text(s, MARGIN + 3.3, y, 8.6, 0.95, d_, size=20, color=INK, anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0)
footer(s, f"Sources: Conseil d'État (2025); Microsoft (2026); FTC (2023); {GDPR}, Art. 25; {RMF}, §3.6.", 4)
notes(s, """The cases show how regulation changes security programs. Regulators and courts test the legal basis signal
by signal: the Conseil d'Etat accepted Amazon's three contested indicators under legitimate interest although the CNIL had
rejected them, so each metric needs its own necessity case. What survived appeal were the retention finding, keeping every
indicator for 31 days regardless of purpose, and the uncontested access-security findings under Article 32. The right side
labels each privacy-by-design example by where it came from. Two are voluntary design choices by organizations. Amazon's
idle-time indicator was only generated after more than ten consecutive minutes of scanner inactivity and did not cover
breaks, which helped the court find it proportionate. Microsoft's Insider Risk Management shows analysts a randomized
pseudonym such as AnonIS8-988 instead of the user's name by default, so investigators judge the behaviour before they know
the person; Microsoft says this helps promote objectivity. One example was ordered: the FTC order requires Rite Aid to
delete biometric data within five years and to post clear notice of facial recognition in stores. The last row is my
recommendation: set retention per purpose instead of one blanket window, and where possible train where the data lives.
NIST's AI RMF says privacy-enhancing technologies, de-identification and aggregation support privacy-enhanced AI;
federated learning, which I used in this module's lab, keeps raw data on each client and shares only model updates.""")

# ---- slide 5: step 2 bias ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Bias: face AI errs more for some groups", "Step 2: Ethics implementation")
stat(s, MARGIN, 1.8, 3.9, "34.7%", "max error, darker-skinned women: commercial face-analysis AI "
     "(Buolamwini & Gebru, 2018)", RED, h=1.5)
stat(s, MARGIN + 4.1, 1.8, 3.9, "0.8%", "lighter-skinned men, same systems", TEAL, h=1.5)
stat(s, MARGIN + 8.2, 1.8, 3.9, "Thousands", "Rite Aid security false matches", GOLD, h=1.5)
text(s, MARGIN, 3.65, 12.1, 0.3, "NIST BIAS CATEGORIES APPLIED TO SECURITY AI (MY MAPPING)", size=12, color=ACCENT,
     bold=True, after=0)
BIAS = [("Systemic", "False matches clustered in Black and Asian areas."),
        ("Computational & statistical", "Benchmarks mostly lighter-skinned faces."),
        ("Human-cognitive", "Staff acted on false alerts.")]
for i, (k_, d_) in enumerate(BIAS):
    x = MARGIN + i * (3.95 + 0.18)
    rect(s, x, 4.05, 3.95, 1.85, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    rect(s, x, 4.05, 3.95, 0.08, ACCENT)
    text(s, x + 0.25, 4.25, 3.45, 0.4, k_, size=18, color=NAVY, bold=True, after=0)
    text(s, x + 0.25, 4.75, 3.45, 1.1, d_, size=18, color=INK, after=0, spacing=1.05)
footer(s, f"Sources: Buolamwini & Gebru (2018); FTC (2023); {RMF}, §3.7.", 5)
notes(s, """Bias is the first ethics problem. Buolamwini and Gebru evaluated three commercial gender classification
systems, a form of face-analysis AI, and found that darker-skinned women were the most misclassified group, with error
rates of up to 34.7 percent, while the maximum error for lighter-skinned men was 0.8 percent. They also found that two
common face benchmarks were 79.6 and 86.2 percent lighter-skinned. That study is not a security deployment, but Rite Aid's
is: the FTC says Rite Aid's loss-prevention system generated thousands of false-positive matches, that it was more likely
to produce false positives in stores in plurality-Black and Asian communities than in plurality-White communities, and that
the harm fell particularly on women and people of color. NIST's AI RMF names three categories of bias, each of which can
exist without any intent to discriminate: systemic, computational and statistical, and human-cognitive. Applying them to
security AI is my own mapping: where a system is deployed, and the false-match pattern the FTC found, is a systemic issue;
unrepresentative benchmark and training data create computational bias; and staff who act on alerts without checking add
human-cognitive bias. For a security team the ethical consequence is that unequal false-positive rates mean some groups are
stopped, investigated or accused more often.""")

# ---- slide 6: step 2 governance ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Governance: run security AI through a risk lifecycle", "Step 2: Ethics implementation")
STEPS = [("GOVERN", "Owner, policy, risk tolerance", "NIST AI RMF"),
         ("MAP", "DPIA; screen for banned uses", "GDPR Art. 35; AI Act Art. 5"),
         ("MEASURE", "Errors per group; attack tests", "AI Act Art. 15"),
         ("MANAGE", "Human review, contest, retire", "GDPR Art. 22")]
sw_ = (SW - 2 * MARGIN - 3 * 0.35) / 4
for i, (k_, d_, src) in enumerate(STEPS):
    x = MARGIN + i * (sw_ + 0.35)
    rect(s, x, 1.8, sw_, 0.6, NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
    text(s, x, 1.8, sw_, 0.6, k_, size=17, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0)
    rect(s, x, 2.6, sw_, 2.2, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(s, x + 0.25, 2.8, sw_ - 0.5, 1.2, d_, size=21, color=INK, after=0, spacing=1.1)
    text(s, x + 0.25, 4.1, sw_ - 0.5, 0.6, src, size=14, color=ACCENT, bold=True, after=0, spacing=1.0)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + sw_ + 0.06), Inches(1.98), Inches(0.23),
                               Inches(0.24))
        a.fill.solid(); a.fill.fore_color.rgb = GREY
        a.line.fill.background(); a.shadow.inherit = False
strip(s, 5.2, 1.1, "**NIST** is voluntary; the **AI Act** binds: high-risk AI must resist poisoning.",
      color=ACCENT, size=19)
footer(s, f"Sources: {RMF}; {AIA}, Arts. 5, 15; {GDPR}, Arts. 22, 35.", 6)
notes(s, """Governance turns principles into a repeatable process. I use the four functions of the NIST AI Risk Management
Framework as the backbone, because GOVERN is designed to cut across the other three. Govern: assign an owner, a policy
and a risk tolerance for each security model. Map: run a GDPR Article 35 impact assessment before monitoring people and
screen the use case against the AI Act's prohibited practices. Measure: test error rates for each demographic group and
test the model against attacks; Article 15 of the AI Act requires high-risk systems to achieve appropriate accuracy,
robustness and cybersecurity and names data poisoning, model poisoning and adversarial examples or model evasion. Manage:
keep a human in the loop, because Article 22(3) gives people at least the right to human intervention, to express their
view and to contest a decision, and retire models that cannot be controlled, as the FTC required of Rite Aid. NIST
describes its framework as voluntary and lists the characteristics of trustworthy AI, including secure and resilient,
privacy-enhanced, and fair with harmful bias managed. The AI Act adds binding rules: since February 2025 it prohibits AI
that builds facial recognition databases by untargeted scraping of facial images from the internet or CCTV footage, and AI
that infers emotions in the workplace except for medical or safety reasons.""")

# ---- slide 7: step 2 transparency ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Transparency: explainable, contestable security AI", "Step 2: Ethics implementation")
TR = [(ACCENT, "For engineers", "Model cards", "Results by group and intended use.", None),
      (TEAL, "For people flagged", "Notice and contest", "Notify people; human review on request.", None),
      (GOLD, "For oversight", "Access and audit logs", "Role-based access; audit logs.", None)]
for k, (c_, lab_, ttl, body, tag) in enumerate(TR):
    card(s, MARGIN + k * (3.95 + 0.18), 1.8, 3.95, 2.6, c_, lab_, ttl, body, tag, size=20)
strip(s, 4.75, 1.1, "**Rite Aid lesson:** group results would have exposed the gap.", size=19)
footer(s, f"Sources: Mitchell et al. (2019); FTC (2023); {GDPR}, Art. 22; Microsoft (2026); {RMF}.", 7)
notes(s, """Transparency has three audiences. For engineers, Mitchell and colleagues propose model cards: short documents
that accompany a trained model, report its evaluation across groups such as demographic or phenotypic groups, and disclose
the context in which it is intended to be used. For the people affected, the FTC order requires Rite Aid to notify people
when their biometric data is enrolled and when action is taken against them based on the system, to post clear notice in
stores, and to investigate and answer complaints; GDPR Article 22(3) gives the right to human intervention and to contest
a solely automated decision. For oversight, Microsoft states that Insider Risk Management has role-based access controls
and audit logs to help ensure user-level privacy, and NIST notes that documentation can enhance transparency and improve
human review, and that organizations can face trade-offs between interpretability and privacy, which should be recorded
with the person who accepted them. The closing point is my inference: the FTC says Rite Aid did not test the system's
accuracy, and a model card with results broken down by group is exactly the artefact that would have revealed the
false-match gap before customers were accused.""")

# ---- slide 8: compliance framework comparison chart -------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Compliance framework comparison chart", "Framework comparison")
COLS = [("GDPR", "Binding", ACCENT), ("EU AI Act", "Binding, phased", RED),
        ("NIST AI RMF", "Voluntary", TEAL), ("FTC orders", "Case-by-case (US)", GOLD)]
ROWS = [
    ("Scope", ["EU personal data", "AI systems by risk tier", "Any AI, any sector", "Unfair practices"]),
    ("Privacy duty", ["Lawful basis, minimisation, DPIA", "Bans face scraping, workplace emotion AI",
                      "“Privacy-enhanced”; PETs", "Notice, deletion, retention limits"]),
    ("AI security duty", ["Security as legitimate interest", "High-risk: resist poisoning, evasion",
                          "“Secure and resilient”", "Security program, assessments"]),
    ("Exposure", ["€20M or 4% turnover", "€35M or 7% turnover", "No fine", "Bans; delete data, models"]),
    ("Security-team action", ["DPIA; retention per signal", "Inventory AI; screen bans",
                              "Operating model", "Test accuracy per group"]),
]
lx, lw0, cg = MARGIN, 1.9, 0.06
cwid = (SW - 2 * MARGIN - lw0 - 4 * cg) / 4
y0, hh, rh = 1.55, 0.62, 0.66
for j, (name, sub, c_) in enumerate(COLS):
    x = lx + lw0 + cg + j * (cwid + cg)
    rect(s, x, y0, cwid, hh, c_)
    text(s, x, y0 + 0.04, cwid, 0.3, name, size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER, after=0)
    text(s, x, y0 + 0.33, cwid, 0.25, sub, size=11, color=WHITE, align=PP_ALIGN.CENTER, after=0)
for i, (lab_, cells) in enumerate(ROWS):
    y = y0 + hh + cg + i * (rh + cg)
    last = i == len(ROWS) - 1
    table_cell(s, lx, y, lw0, rh, lab_, fill=NAVY, size=13, color=WHITE, bold=True)
    for j, cell_ in enumerate(cells):
        x = lx + lw0 + cg + j * (cwid + cg)
        table_cell(s, x, y, cwid, rh, cell_, fill=R_LOW if last else LIGHT, size=13, bold=last)
yi = y0 + hh + cg + len(ROWS) * (rh + cg) + 0.08
strip(s, yi, 0.62, "**Actionable insight:** NIST lifecycle as compliance evidence; fix retention, access, "
      "accuracy tests first.", size=14)
footer(s, f"Sources: {GDPR}, Recital 49, Arts. 5, 25, 35, 83; {AIA}, Arts. 5, 15, 99; {RMF}; FTC (2023); "
          "Conseil d'État (2025).", 8)
notes(s, """The chart compares four frameworks a security team meets, across five categories. GDPR is binding EU law for
personal data of people in the EU; it requires a lawful basis, data minimisation and impact assessments, accepts network and
information security as a legitimate interest when strictly necessary and proportionate, and allows fines up to 20 million
euros or 4 percent of turnover. The EU AI Act is binding and phased in; it regulates AI systems by risk tier, prohibits
untargeted face scraping and workplace emotion recognition, requires high-risk systems to be robust against poisoning and
evasion, and allows fines up to 35 million euros or 7 percent for prohibited practices. The NIST AI RMF is voluntary and
sector-agnostic; it names privacy-enhanced and secure and resilient as characteristics of trustworthy AI and imposes no
fine, so adopting it is a choice. FTC orders in the US are made case by case against unfair practices; the Rite Aid order
shows they can impose bans, deletion of data and models, notice, retention limits, an information security program and
independent assessments. The actionable insight: use NIST's lifecycle as the operating model, and keep its records as
evidence for GDPR and AI Act compliance. In the cases I reviewed, the failures were retention and access security at Amazon
and missing accuracy testing at Rite Aid, so those controls deserve priority.""")

# ---- slide 9: reflection ---------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Reflection: accurate is not acceptable", "What I learned")
MODS = [("M1", "Intrusion detection"), ("M3", "Autoencoder IDS"), ("M4", "Fraud"),
        ("M5, M7", "Phishing"), ("M6, M8–9", "Adversarial attacks & training"), ("M10", "Federated learning")]
mw = (SW - 2 * MARGIN - 5 * 0.15) / 6
for i, (m, d_) in enumerate(MODS):
    x = MARGIN + i * (mw + 0.15)
    c_ = TEAL if m == "M10" else RED if m.startswith("M6") else ACCENT
    rect(s, x, 1.8, mw, 1.45, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, x, 1.8, mw, 0.08, c_)
    text(s, x + 0.18, 1.98, mw - 0.3, 0.4, m, size=20, color=c_, bold=True, after=0)
    text(s, x + 0.18, 2.5, mw - 0.3, 0.7, d_, size=15, color=INK, after=0, spacing=1.0)
bullets(s, MARGIN, 3.6, 12.1, 3.0, [
    "**Detectors (M1–M7):** which features are necessary?",
    "**Adversarial labs:** robust is not fair; test errors per group.",
    "**FL lab:** train where the data lives.",
    "**Aspiration:** AI security engineering; each model ships with a DPIA and model card.",
], size=19, after=14)
footer(s, "AAI6680 AI for Cybersecurity: course labs and presentations, Modules 1–10.", 9)
notes(s, """Looking back, in Modules 1, 3, 4, 5 and 7 I built an intrusion detector, an autoencoder anomaly detector, a
fraud detector and phishing detectors, and I judged each one by accuracy. In Modules 6, 8 and 9 I attacked models with
adversarial examples and hardened them with adversarial training, so I added robustness to the list. This module adds two
more tests, one per stage. For the detectors: the intrusion and fraud data I trained on describe real people's behaviour,
so the privacy question is whether each feature is necessary and how long it is kept, which is exactly where Amazon was
caught. For the adversarial labs: robustness does not make a model fair, and the Rite Aid case shows a security model
whose false matches fell unequally, so I now report errors per group. For the federated learning lab: training where the
data lives is a practical privacy-by-design answer. My aspiration is to work in AI security or machine learning
engineering, where I would ship each model with an impact assessment, a model card with results by group, and a
robustness test, not only an accuracy score.""")

# ---- slide 10: references ---------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "References", "APA 7th edition")
REFS = [
    "Artificial Intelligence Act, Regulation (EU) 2024/1689. (2024). *Official Journal of the European Union*, OJ L, 2024/1689, 12.7.2024. http://data.europa.eu/eli/reg/2024/1689/oj",
    "Buolamwini, J., & Gebru, T. (2018). Gender shades: Intersectional accuracy disparities in commercial gender classification. *Proceedings of Machine Learning Research, 81*, 77–91. https://proceedings.mlr.press/v81/buolamwini18a.html",
    "Conseil d'État. (2025, December 23). *Décision n° 492830, Société Amazon France Logistique* [Decision No. 492830, Amazon France Logistique company] (ECLI:FR:CECHR:2025:492830.20251223). https://www.conseil-etat.fr/fr/arianeweb/CE/decision/2025-12-23/492830",
    "Federal Trade Commission. (2023, December 19). *Rite Aid banned from using AI facial recognition after FTC says retailer deployed technology without reasonable safeguards* [Press release]. https://www.ftc.gov/news-events/news/press-releases/2023/12/rite-aid-banned-using-ai-facial-recognition-after-ftc-says-retailer-deployed-technology-without",
    "General Data Protection Regulation, Regulation (EU) 2016/679. (2016). *Official Journal of the European Union*, L 119, 1–88. http://data.europa.eu/eli/reg/2016/679/oj",
    "Microsoft. (2026, June 22). *Manage username privacy in Insider Risk Management*. Microsoft Learn. https://learn.microsoft.com/en-us/purview/insider-risk-management-settings-privacy",
    "Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019). Model cards for model reporting. In *Proceedings of the Conference on Fairness, Accountability, and Transparency* (pp. 220–229). ACM. https://doi.org/10.1145/3287560.3287596",
    "National Institute of Standards and Technology. (2023). *Artificial intelligence risk management framework (AI RMF 1.0)* (NIST AI 100-1). https://doi.org/10.6028/NIST.AI.100-1",
]
box = text(s, MARGIN, 1.55, SW - 2 * MARGIN, 5.3, REFS, size=13, color=INK, after=6, spacing=1.0)
for p in box.text_frame.paragraphs:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.35))))
    pPr.set("indent", str(-Emu(Inches(0.35))))
footer(s, "Short forms in citations: GDPR, AI Act, NIST and FTC refer to the entries above.", 10)
notes(s, """These are the eight sources used in the deck, in APA 7th edition. Two are binding EU regulations, one is a
French supreme administrative court decision, one is an FTC enforcement announcement, one is Microsoft's product
documentation, one is a NIST framework, and two are peer-reviewed papers on bias and model documentation.""")

prs.save(OUT)
print(f"Wrote {OUT}")
