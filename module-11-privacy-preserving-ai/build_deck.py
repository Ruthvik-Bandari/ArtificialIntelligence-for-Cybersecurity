"""Build the Module 11 privacy-preserving AI deck (16:9, ten slides) with python-pptx.

Usage:  uv run --no-project --quiet --with python-pptx python build_deck.py
Output: Bandari_Ruthvik_Nath_Module11_Privacy_Preserving_AI.pptx

Every figure on the slides comes from a source in the reference list or from the author's
Module 10 federated-learning lab (labelled as such). The script prints a word count for
slides 2-9 at the end: "prose" is every text box except footers, chart and diagram labels.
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
OUT = HERE / "Bandari_Ruthvik_Nath_Module11_Privacy_Preserving_AI.pptx"
DATE = "November 25, 2026"

# ---- palette (shared with the Module 6, 8 and 10 decks) -------------------------------------------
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
# matrix fills: favorable, mixed, unfavorable
R_LOW = RGBColor(0xDC, 0xEF, 0xE6)
R_MED = RGBColor(0xFB, 0xEB, 0xC8)
R_CRIT = RGBColor(0xF1, 0xB9, 0xB2)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5
MARGIN = 0.6


# ---- helpers ----------------------------------------------------------------------------------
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


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, radius=None, outline=None, dash=False):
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
        if dash:
            ln = s.line._get_or_add_ln()
            ln.append(ln.makeelement(qn("a:prstDash"), {"val": "dash"}))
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


def arrow(slide, x1, y1, x2, y2, color=GREY, width=2.0):
    """Straight connector with a triangle head at (x2, y2)."""
    c = line(slide, x1, y1, x2, y2, color, width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def dot(slide, cx, cy, d, fill, label="", size=12, fg=WHITE):
    o = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - d / 2), Inches(cy - d / 2), Inches(d), Inches(d))
    o.name = "label"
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


def card(slide, x, y, w, h, color, label, ttl, body, tag=None, size=18):
    rect(slide, x, y, w, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(slide, x, y, w, 0.08, color)
    text(slide, x + 0.25, y + 0.2, w - 0.5, 0.3, label.upper(), size=11, color=color, bold=True, after=0)
    text(slide, x + 0.25, y + 0.5, w - 0.5, 0.45, ttl, size=19, color=NAVY, bold=True, after=0)
    text(slide, x + 0.25, y + 1.05, w - 0.5, h - 1.5, body, size=size, color=INK, after=10, spacing=1.08)
    if tag:
        text(slide, x + 0.25, y + h - 0.42, w - 0.5, 0.3, tag, size=13, color=color, bold=True, after=0)


def strip(slide, y, h, body, color=RED, size=16):
    rect(slide, MARGIN, y, SW - 2 * MARGIN, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    rect(slide, MARGIN, y, 0.08, h, color)
    text(slide, MARGIN + 0.3, y, 11.6, h, body, size=size, color=INK, anchor=MSO_ANCHOR.MIDDLE, after=0)


def hbars(slide, x, y, w, title, rows, lab_w=2.85, bar_h=0.42, gap=0.1):
    """Horizontal bar chart on a 0-100 scale; rows are (label, value, value_text, color)."""
    text(slide, x, y, w, 0.3, title.upper(), size=12, color=ACCENT, bold=True, after=0, kind="label")
    yy = y + 0.42
    bw = w - lab_w - 1.0
    for lab, val, vtxt, c in rows:
        text(slide, x, yy, lab_w - 0.12, bar_h, lab, size=14, color=INK, align=PP_ALIGN.RIGHT,
             anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="label")
        rect(slide, x + lab_w, yy + 0.05, bw, bar_h - 0.1, LIGHT)
        rect(slide, x + lab_w, yy + 0.05, bw * val / 100, bar_h - 0.1, c)
        text(slide, x + lab_w + bw * val / 100 + 0.08, yy, 1.0, bar_h, vtxt, size=14, color=c, bold=True,
             anchor=MSO_ANCHOR.MIDDLE, after=0, kind="label")
        yy += bar_h + gap
    return yy


def block_arrow(slide, x, y, w=0.28, h=0.32, color=MUTED):
    """Solid right-pointing block arrow, visible at projection distance."""
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.name = "label"
    a.fill.solid()
    a.fill.fore_color.rgb = color
    a.line.fill.background()
    a.shadow.inherit = False
    return a


# ---- slide 1: title ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, SH, NAVY)
rect(s, MARGIN, 1.4, 0.9, 0.08, TEAL)
text(s, MARGIN, 1.65, 12.0, 1.7, ["Privacy-Preserving AI", "Against Cross-Bank Fraud"],
     size=42, color=WHITE, bold=True, spacing=1.0, after=0)
text(s, MARGIN, 3.45, 12.0, 1.0, "Industry adoption of federated learning, differential privacy and homomorphic "
     "encryption", size=21, color=SOFT, spacing=1.1)
text(s, MARGIN, 4.85, 12.0, 1.4, ["Ruthvik Nath Bandari",
                                    "AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD", DATE],
     size=16, color=SOFT, after=4)
notes(s, """I am presenting as a privacy technology specialist. The question is how far industry has adopted
privacy-preserving AI in cybersecurity, and whether it works. I focus on one threat: cross-bank payment fraud, where
business email compromise and account takeover move stolen money through accounts at other banks, and each bank's detector
sees only part of the picture. Step 1 covers federated learning, differential privacy and homomorphic encryption: who uses
them, how well they work and what makes them hard to run. Step 2 covers case studies, performance trade-offs and costs,
with a comparison matrix. I close with the AI governance trend that is moving adoption forward and a reflection on the
course.""")

# ---- slide 2: threat and impact ----------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Payment fraud hides in the gaps between banks", "The threat and its impact")
stat(s, MARGIN, 1.75, 3.9, "$3.05B", "lost to business email compromise in 2025", RED)
stat(s, MARGIN + 4.1, 1.75, 3.9, "$20.877B", "all cybercrime reported to the FBI, up 26%", MUTED)
stat(s, MARGIN + 8.2, 1.75, 3.9, "58%", "of attempted theft frozen after FBI alerts", TEAL)
text(s, MARGIN, 3.5, 5.5, 3.2, [
    "**One threat:** cross-bank payment fraud. Email compromise and account takeover route stolen money through "
    "other banks.",
    "Each bank sees only its slice; privacy rules limit pooling.",
], size=19, after=16, spacing=1.08, anchor=MSO_ANCHOR.MIDDLE)
# diagram: FBI IC3 Recovery Asset Team case, 2025
dx = 6.5
text(s, dx, 3.45, SW - MARGIN - dx, 0.3, "FBI CASE, 2025: ONE RECIPIENT ACCOUNT, SEVERAL VICTIMS", size=12,
     color=ACCENT, bold=True, after=0, kind="label")
for i, (when, who) in enumerate([("March 2025", "Missouri property buyer wires $1.3M+"),
                                 ("April 2025", "Oregon city office wires $6M+")]):
    y = 3.9 + i * 1.12
    rect(s, dx, y, 3.1, 0.92, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    text(s, dx + 0.18, y + 0.08, 2.8, 0.8, [f"**{when}**", who], size=14, color=INK, after=0, spacing=1.0,
         kind="label")
    arrow(s, dx + 3.12, y + 0.46, 10.08, 4.82, RED, 2.25)
rect(s, 10.12, 4.3, 2.61, 1.05, RED, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
text(s, 10.12, 4.3, 2.61, 1.05, ["**Same recipient account**", "+ wires from other victims"], size=14, color=WHITE,
     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="label")
rect(s, dx, 6.1, SW - MARGIN - dx, 0.62, TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
text(s, dx + 0.2, 6.1, SW - MARGIN - dx - 0.4, 0.62, "IC3 linked the reports; the sending bank recalled the $6M wire",
     size=14, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE, after=0, kind="label")
footer(s, "Sources: Federal Bureau of Investigation (FBI, 2026), field data from complaints; Bank for International "
          "Settlements (BIS, 2023).", 2)
notes(s, """The threat is cross-bank payment fraud: business email compromise and account takeover, where stolen money
moves through accounts at other banks. The FBI defines business email compromise as a scam in which fraudsters compromise
email or other communication to conduct unauthorized transfers of funds. In 2025 it cost $3,046,598,558 across 24,768
complaints to the FBI's Internet Crime Complaint Center, IC3, and that is the impact of this threat. For scale, all
cybercrime losses reported to IC3 in 2025 were $20.877 billion, a 26 percent increase on 2024, with investment fraud the
largest part. These are field figures from complaints, so they include only what victims reported. The cross-bank pattern
is explicit in the report: account-takeover incidents can contain 50 or more transactions to different recipient accounts
at multiple banks at the same time. The diagram is a case from the same report. In March 2025 a Missouri senior closing on
a property wired over $1.3 million to a fraudulent account; the IC3 Recovery Asset Team froze it and found that wires from
additional victims had also come into the account. Its owner had been told by a scammer to send $1 million on to an
account in Hong Kong. In April 2025 an Oregon city government office reported a business email compromise loss of over $6
million. The team found the same recipient account in its March records, the receiving bank alerted the sending bank, and
the $6 million wire was recalled. Across 3,900 Financial Fraud Kill Chain incidents in 2025, the team froze $679,013,183 of
$1,163,919,846 in attempted theft, a 58 percent success rate. Linking records across institutions stopped these losses,
but BIS notes that pooling data to do this at scale runs into data protection, data localization, legal and regulatory
limits.""")

# ---- slide 3: Chapter 5 applied ------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Chapter 5 anomaly detection, trained across banks", "AI concepts · Parisi (2019, Chapter 5)")
text(s, MARGIN, 1.75, 5.75, 0.3, "CHAPTER 5 METHOD: GAUSSIAN ANOMALY DETECTION", size=12, color=ACCENT, bold=True,
     after=0, kind="label")
STEPS = [("1", "Learn normal", "mean, variance per payment feature"),
         ("2", "Score", "Gaussian probability per event"),
         ("3", "Flag", "below the best-F1 threshold")]
for i, (n_, k_, d_) in enumerate(STEPS):
    y = 2.12 + i * 0.78
    rect(s, MARGIN, y, 5.75, 0.68, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    dot(s, MARGIN + 0.4, y + 0.34, 0.44, ACCENT, n_, size=15)
    text(s, MARGIN + 0.8, y, 4.85, 0.68, f"**{k_}:** {d_}", size=17, color=INK, anchor=MSO_ANCHOR.MIDDLE,
         after=0, spacing=1.0)
# problem diagram: a laundering chain across three banks
bx0, bw_, bg = 6.75, 1.86, 0.2
text(s, bx0, 1.75, SW - MARGIN - bx0, 0.3, "THE PROBLEM: EACH BANK SEES ONE HOP", size=12, color=ACCENT,
     bold=True, after=0, kind="label")
CHAIN = []
for b, name in enumerate(["Bank A", "Bank B", "Bank C"]):
    x = bx0 + b * (bw_ + bg)
    rect(s, x, 2.12, bw_, 1.82, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, outline=RULE)
    text(s, x, 2.17, bw_, 0.3, name, size=14, color=NAVY, bold=True, align=PP_ALIGN.CENTER, after=0, kind="label")
    cx = x + bw_ / 2
    G = [(cx - 0.45, 2.68), (cx + 0.45, 2.68), (cx, 3.08)]
    for (ax, ay), (bx_, by_) in [(G[0], G[1]), (G[0], G[2]), (G[1], G[2]), (G[2], (cx, 3.52))]:
        line(s, ax, ay, bx_, by_, GREY, 1.5)
    for gx_, gy_ in G:
        dot(s, gx_, gy_, 0.3, GREY)
    CHAIN.append((cx, 3.52))
for (x1, y1), (x2, y2) in zip(CHAIN, CHAIN[1:]):
    arrow(s, x1 + 0.2, y1, x2 - 0.22, y2, RED, 2.5)
for cx, cy in CHAIN:
    dot(s, cx, cy, 0.36, RED)
text(s, bx0, 4.02, SW - MARGIN - bx0, 0.45, "Aurora (synthetic): siloed rules caught ≤25% of launderers; pooled "
     "cross-border, about 80%.", size=14, color=INK, after=0, spacing=1.0)
# mitigation: author's federated Chapter 5 design
text(s, MARGIN, 4.62, SW - 2 * MARGIN, 0.3, "MITIGATION · AUTHOR'S DESIGN: THE CHAPTER 5 DETECTOR TRAINED ACROSS BANKS",
     size=12, color=TEAL, bold=True, after=0, kind="label")
FLOW = [("Banks send only n, Σx, Σx² per feature", NAVY), ("Secure aggregation, optional DP noise", ACCENT),
        ("Joint mean and variance", ACCENT), ("Each bank scores locally, tunes own F1 threshold", TEAL)]
fw, fg = (SW - 2 * MARGIN - 3 * 0.42) / 4, 0.42
for i, (lab_, c_) in enumerate(FLOW):
    x = MARGIN + i * (fw + fg)
    rect(s, x, 4.98, fw, 0.95, c_, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(s, x + 0.12, 4.98, fw - 0.24, 0.95, lab_, size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0)
    if i < 3:
        block_arrow(s, x + fw + 0.07, 5.3)
strip(s, 6.08, 0.68, "**Evidence:** Aurora's FL hybrid cut false positives by over 75% versus siloed rules.", color=TEAL, size=15)
footer(s, "Sources: Parisi (2019, Chapter 5), Gaussian anomaly detection; BIS (2023, pp. 43, 62–63), benchmark on "
          "synthetic data. Flow: author's design.", 3)
notes(s, """Chapter 5 of Parisi's textbook, Network Anomaly Detection with AI, supplies the method. Its Gaussian anomaly
detector estimates the mean and variance of each feature from network logs, computes the Gaussian probability of each event
as a product over the features, and flags events whose probability falls below a threshold, chosen as the one with the best
F1 score on labeled data. The chapter also trains supervised classifiers such as k-nearest neighbors, a decision tree and
naive Bayes. I built this kind of Gaussian detector in Module 1. Applied to payments, the features become per-account
behavior such as amounts and timing. The problem is the training view: in the top diagram a laundering chain crosses three
banks, and each bank sees one hop that can look normal. Project Aurora measured this on synthetic payments covering 155,250
entities, 29 financial institutions and six countries over two months. In silos, rules caught only up to 25 percent of
money launderers and machine learning models more than twice as many; with a pooled cross-border view, a graph neural
network caught about 80 percent. The bottom row is my own design for applying Chapter 5 to the mitigation. Because the
detector needs only each feature's mean and variance, each bank sends three numbers per feature, the count n, the sum of x
and the sum of x squared, through secure aggregation, optionally with differential privacy noise added. The aggregator
returns the joint mean, the sum divided by n, and the joint variance, the mean of the squares minus the squared mean. Each
bank then scores its own events with the Chapter 5 Gaussian and tunes its own F1 threshold on its own labels, so no
transaction leaves the bank. Without noise the joint statistics equal those of pooled data; with noise they are
approximate. This design is a proposal I have not tested. The closest published evidence is Aurora's hybrid arrangement,
which combined homomorphic encryption on identifiers, local differential privacy on transaction flows and federated learning
across borders, and cut false positives by over 75 percent compared with siloed rules.""")

# ---- slide 4: step 1 adoption ------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Who uses FL, DP and HE in security", "Step 1 · Adoption in cybersecurity")
cw, gx = 3.95, 0.18
TECH = [
    (ACCENT, "Federated learning · threat intel", "Swift and 13 banks",
     "Banks could “verify intelligence on suspicious accounts in real-time”; FL trained a shared fraud model.",
     "Pilot · 2025"),
    (TEAL, "Differential privacy · analytics", "Google Chrome",
     "~14 million noisy reports a day (ε = 0.5343 each) on settings malware hijacks.",
     "Limited production · 2014"),
    (GOLD, "Homomorphic encryption · AI processing", "Edge and BIS Aurora",
     "Edge checks encrypted credentials against breach lists; Aurora encrypted IDs before its AML models.",
     "Shipped · 2021"),
]
for k, (c_, lab_, ttl, body, tag) in enumerate(TECH):
    card(s, MARGIN + k * (cw + gx), 1.75, cw, 3.2, c_, lab_, ttl, body, tag, size=19)
strip(s, 5.2, 1.3, "**Most widely deployed:** DP overall (NIST). In security, HE ships in Edge; FL for fraud is in "
      "pilots. No industry survey found.", color=TEAL, size=19)
footer(s, "Sources: Swift (2025); Dave and Santhanagopalan (2024); Erlingsson et al. (2014); Lauter et al. (2021); "
          "BIS (2023, pp. 50–51); Near et al. (2025).", 4)
notes(s, """Federated learning for collaborative threat intelligence: in September 2025 Swift reported experiments with
13 international banks, including ANZ, BNY and Intesa Sanpaolo, with technology partners including Google Cloud. In the
first use case, privacy-enhancing technologies enabled participants to verify intelligence on suspicious accounts in real
time. In the second, participants combined them with federated learning, which trains the model locally at each bank so
customer data is not shared. Google Cloud's December 2024 post says the approach is meant to enable collaborative
intelligence without compromising proprietary data, and describes the design: federated learning with confidential
computing such as trusted execution environments, a secure aggregation protocol, Rhino Health building the platform and
Capgemini integrating it. Differential privacy in security analytics: Google's RAPPOR, published by Erlingsson, Pihur and
Korolova at ACM CCS 2014, adds randomized-response noise on each client. Chrome deployed it for some users who had opted in
to send usage statistics, collecting daily from about 14 million respondents with a one-time privacy level of epsilon
equal to 0.5343 per report, to learn the distribution of settings such as the home page, which malicious software often
changes without consent. Homomorphic encryption in secure AI processing: Project Aurora encrypted personal identifiers,
including account identifiers, with homomorphic encryption and obfuscated transaction data with local differential privacy
before its machine learning models were trained on them. Microsoft's Edge Password Monitor, built on Microsoft SEAL, runs
the breach match on an encrypted credential so neither Microsoft nor anyone else learns the password; it is a security
feature rather than a machine learning model. Which is most widely adopted? NIST SP 800-226 says differential privacy has
been deployed in production by large technology companies and the U.S. Census Bureau, so it is the most widely deployed
overall. In security products, homomorphic encryption breach lookups ship in Edge, and federated learning for fraud is still
in pilots on synthetic data. I found no industry-wide adoption survey, so this ranking rests on the deployments documented
here.""")

# ---- slide 5: step 1 effectiveness and limits -----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Effective, but the most private design cuts false alerts least", "Step 1 · Effectiveness and limitations")
end_a = hbars(s, MARGIN, 1.75, 6.1, "False positives cut vs siloed rules · BIS benchmark", [
    ("Pooled, HE + local DP", 80, "80%", ACCENT),
    ("Hybrid, HE + local DP + FL", 75, "over 75%", ACCENT),
    ("Fully federated, FL only", 40, "40%", GOLD),
])
hbars(s, MARGIN, end_a + 0.25, 6.1, "Accuracy · my Module 10 FL lab, MNIST", [
    ("Each client alone, all 10 digits", 20.0, "20.0%", RED),
    ("FL, non-IID clients", 81.6, "81.6%", GOLD),
    ("FL, IID clients", 97.3, "97.3%", ACCENT),
    ("Centralized", 98.1, "98.1%", NAVY),
])
rx = 7.05
text(s, rx, 1.75, SW - MARGIN - rx, 0.3, "PRACTICAL CHALLENGES", size=12, color=ACCENT, bold=True, after=0)
bullets(s, rx, 2.15, SW - MARGIN - rx, 3.0, [
    "**HE:** a fully encrypted Aurora pipeline proved unfeasible, even at 70 GB of RAM.",
    "**DP:** Chrome needed 14,000+ clients reporting a home page to detect it.",
    "**FL:** updates can leak; non-IID data cut my lab to 81.6%.",
], size=18, after=14)
rect(s, rx, 5.0, SW - MARGIN - rx, 1.7, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
rect(s, rx, 5.0, 0.08, 1.7, TEAL)
text(s, rx + 0.3, 5.0, SW - MARGIN - rx - 0.45, 1.7, "**Privacy and detection together?** Yes, but full federation, "
     "the most private, cut false positives least.", size=18, anchor=MSO_ANCHOR.MIDDLE, after=0)
footer(s, "Sources: BIS (2023, pp. 49, 58, 62–63), benchmark on synthetic data; Erlingsson et al. (2014); "
          "author's Module 10 lab (own result).", 5)
notes(s, """How effective are these technologies at keeping both privacy and security effectiveness? The top chart shows
Aurora's false-positive results. Every privacy-enhanced collaboration beat siloed rule-based monitoring, but by different
amounts. The pooled cross-border arrangement, with homomorphic encryption and local differential privacy applied before
pooling, detected three times as many launderers and cut false positives by 80 percent. The hybrid, which adds federated
learning across borders, detected almost twice as many and cut false positives by over 75 percent. The fully federated
arrangement, the most private because transaction data never leave each institution, detected twice as many but cut false
positives by only 40 percent and missed the network links between launderers. On recall the picture is mixed: the national
pooled arrangement had the lowest recall, about 60 percent, and the fully federated one was slightly below the hybrid's 70
percent, so the title is about false alerts. My Module 10 lab, an MNIST experiment rather than a security dataset, points
the same way: each client's model alone averaged 20.0 percent on all ten digits, federated learning reached 81.6 percent
with non-IID clients and 97.3 percent with IID clients, against 98.1 percent centralized. Practical challenges: Aurora found
a fully homomorphic pipeline unfeasible because of the size of the encrypted data, even on distributed infrastructure with
up to 70 GB of RAM, so it encrypted only identifiers. In Chrome's deployment, RAPPOR could identify a home page only if more
than about 14,000 clients reported it, and NIST says differentially private training typically lowers accuracy, sometimes
significantly. Federated updates can leak training data through reconstruction, so BIS suggests secure multiparty
computation or secure aggregation, and clients whose data differ a lot make the model diverge. Banks also need common data
standards and legal clarity, which slide 8 covers.""")

# ---- slide 6: step 2 case studies --------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Case studies and how each balanced privacy", "Step 2 · Case studies")
CASES = [
    (ACCENT, "Multi-party pilot", "Swift and 13 banks, 2025",
     "2× a one-bank model (10 million synthetic transactions).",
     "synthetic first, real data next."),
    (ACCENT, "Multi-party benchmark", "Project Aurora, 2023",
     "2–3× more launderers than rules (29 simulated institutions).",
     "HE on IDs, local DP on flows."),
    (TEAL, "Field result", "Chrome RAPPOR, 2014",
     "31 unexpected home pages mapped from ~14 million reports.",
     "aggregate statistics only."),
    (GOLD, "Field deployment", "Edge Password Monitor, 2021",
     "Breach checks on encrypted credentials.",
     "reveals 2 username-hash bytes; HE scans ~60,000 entries, not 4 billion."),
]
w4 = (SW - 2 * MARGIN - 3 * 0.18) / 4
for k, (c_, lab_, ttl, res, bal) in enumerate(CASES):
    x = MARGIN + k * (w4 + 0.18)
    rect(s, x, 1.75, w4, 3.75, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, 1.75, w4, 0.08, c_)
    text(s, x + 0.22, 1.95, w4 - 0.44, 0.3, lab_.upper(), size=11, color=c_, bold=True, after=0)
    text(s, x + 0.22, 2.25, w4 - 0.44, 0.7, ttl, size=17, color=NAVY, bold=True, after=0, spacing=1.0)
    text(s, x + 0.22, 3.0, w4 - 0.44, 1.2, res, size=17, color=INK, after=0, spacing=1.05)
    line(s, x + 0.22, 4.1, x + w4 - 0.22, 4.1, RULE, 1)
    text(s, x + 0.22, 4.2, w4 - 0.44, 1.25, f"**Balance:** {bal}", size=16, color=INK, after=0, spacing=1.05)
strip(s, 5.7, 1.0, "**Most successful:** narrow production queries (Chrome, Edge). Top fraud gains (Swift, Aurora) "
      "are synthetic-data results.", color=ACCENT, size=17)
footer(s, "Sources: Swift (2025); BIS (2023); Erlingsson et al. (2014); Lauter et al. (2021).", 6)
notes(s, """Four case studies, each labeled by the kind of evidence. Swift's pilot with 13 banks is the clearest
multi-party collaboration: trained on synthetic data from ten million artificial transactions, the federated model was
twice as effective at identifying known frauds as a model trained on one institution's data, and a second use case let
participants verify intelligence on suspicious accounts in real time. Swift balanced privacy and effectiveness by testing
on synthetic data first; its next phase will use real transaction data. Project Aurora is a benchmark: a proof of concept
on synthetic data simulating 29 institutions in six countries, where privacy-enhanced collaboration found two to three
times more launderers than rule-based monitoring. It balanced by applying each technology according to the sensitivity of
the data: homomorphic encryption for personal identifiers such as account numbers, and local differential privacy for
transaction flow data. Chrome's RAPPOR is a field result: from about 14 million reports it recovered 31 unexpected
home-page domains, although the authors note not all of them are necessarily malicious. It balances by revealing
population statistics, never one user's answer. Edge Password Monitor is a field deployment: breach checks run on encrypted
credentials. Microsoft made homomorphic encryption practical by sharding the breach database on the first two bytes of a
hash of the username, which the browser sends with each query, so the server evaluates one shard instead of the whole
database. In Microsoft's example, 4 billion credentials become about 60,000 per shard. The trade is that those two bytes
of the username hash leave the device in the clear. The most successful production deployments answer narrow,
well-defined questions. The largest fraud gains come from Swift and Aurora, but neither has yet reported results on live
transaction data.""")

# ---- slide 7: technology comparison matrix ------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Technology comparison: privacy vs performance vs cost", "Comparison matrix · cost-benefit")
COLS = ["Privacy", "Performance (fraud detection)", "Cost (compute, time, effort)"]
GOOD, MIX, BAD = R_LOW, R_MED, R_CRIT
ROWS = [
    ("Siloed (today)", "baseline to beat",
     [("Strong", "nothing shared", GOOD), ("Weak", "rules found ≤25% of launderers", BAD),
      ("High", "90–95% of alerts are false", BAD)]),
    ("Federated learning", "best for cross-bank models",
     [("Moderate", "updates can leak; add secure aggregation", MIX),
      ("Moderate", "2× a one-bank model (Swift); 40% fewer false positives than rules (Aurora)", MIX),
      ("Medium", "compute, network, coordination", MIX)]),
    ("Differential privacy", "best for shared statistics",
     [("Strong", "provable bound set by ε", GOOD),
      ("Moderate", "noise costs accuracy, yet HE + local DP was Aurora's best", MIX),
      ("Low", "light compute; needs millions of records", GOOD)]),
    ("Homomorphic encryption", "best for IDs, lookups",
     [("Strong", "data stays encrypted in use", GOOD),
      ("Narrow", "lookups work; a full AML pipeline did not", MIX),
      ("High", "compute and memory", BAD)]),
]
lx, lw0, cg = MARGIN, 2.7, 0.06
cwid = (SW - 2 * MARGIN - lw0 - 3 * cg) / 3
y0, hh, rh = 1.6, 0.5, 0.9
for j, name in enumerate(COLS):
    x = lx + lw0 + cg + j * (cwid + cg)
    rect(s, x, y0, cwid, hh, NAVY)
    text(s, x, y0, cwid, hh, name, size=16, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
         after=0, kind="label")
text(s, lx, y0, lw0, hh, ["Green favorable,", "amber mixed, red poor"], size=12, color=MUTED, after=0,
     anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, kind="label")
for i, (lab_, sub, cells) in enumerate(ROWS):
    y = y0 + hh + cg + i * (rh + cg)
    rect(s, lx, y, lw0, rh, ACCENT if i else GREY)
    text(s, lx + 0.15, y, lw0 - 0.25, rh, [f"**{lab_}**", sub], size=15, color=WHITE, anchor=MSO_ANCHOR.MIDDLE,
         after=0, spacing=1.0, kind="label")
    for j, (rating, ev, fill) in enumerate(cells):
        x = lx + lw0 + cg + j * (cwid + cg)
        rect(s, x, y, cwid, rh, fill)
        text(s, x + 0.14, y, cwid - 0.24, rh, [f"**{rating}**", ev], size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE,
             after=0, spacing=1.0, kind="matrix")
yi = y0 + hh + cg + len(ROWS) * (rh + cg) + 0.06
strip(s, yi, 0.68, "**Cost-benefit:** against ~$274B in bank compliance costs, PETs cut false alerts 40–80% (Aurora) "
      "for added compute, lowest for DP. Best value: a hybrid.", color=TEAL, size=15)
footer(s, "Ratings: author's synthesis of slides 3–6. Sources: BIS (2023, pp. 10, 19, 43, 58); Swift (2025); "
          "Erlingsson et al. (2014); Lauter et al. (2021); Near et al. (2025).", 7)
notes(s, """The matrix compares the three technologies with today's siloed baseline on privacy, detection performance and
cost. The ratings are my synthesis of the evidence on the previous slides. Siloed monitoring shares nothing, but rules
caught only up to 25 percent of launderers in Aurora, and BIS cites estimates that 90 to 95 percent of all alerts are false
positives, which costs analyst time. Federated learning keeps raw data at each bank, but model updates can leak, so it
needs secure aggregation or secure multiparty computation. Its two results have different baselines: Swift's federated
model was twice as effective as a model trained on one bank's data, and Aurora's fully federated arrangement cut false
positives by 40 percent compared with siloed rules. Its costs are extra computation, communication and coordination.
Differential privacy gives a provable bound set by epsilon. BIS lists higher computational costs as a limitation of
homomorphic encryption and federated learning but not of differential privacy, so I rate its compute cost low; its real
cost is scale, since NIST says it works best with very large datasets and typically lowers model accuracy. I rate its
performance moderate rather than weak because local differential privacy on transaction flows, combined with homomorphic
encryption on identifiers, was part of Aurora's best arrangement. Homomorphic encryption keeps data encrypted while it is
processed and works for narrow lookups such as Edge's breach check, but a fully encrypted pipeline was unfeasible in
Aurora, and BIS lists higher computational costs and slower processing. Cost-benefit: BIS cites a 2022 study that put
financial institutions' compliance costs at about $274 billion globally, up about 28 percent from 2020. Against that, the
measured benefit in Aurora was two to three times more launderers found and 40 to 80 percent fewer false positives. The
costs are mainly compute and coordination, and BIS adds that shared transaction monitoring utilities can be more
cost-effective than each bank running its own. My recommendation is the hybrid that Aurora tested: encrypt identifiers, add
noise to transaction flows and train jointly, with secure aggregation.""")

# ---- slide 8: trend and adoption factors ----------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Governance is making privacy-enhancing tech auditable", "Current trend: AI governance · adoption factors")
rect(s, MARGIN, 1.75, 5.9, 4.95, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
rect(s, MARGIN, 1.75, 5.9, 0.08, ACCENT)
text(s, MARGIN + 0.25, 1.95, 5.4, 0.3, "THE TREND", size=12, color=ACCENT, bold=True, after=0)
bullets(s, MARGIN + 0.25, 2.3, 5.4, 2.15, [
    "**NIST SP 800-226 (2025):** how security staff should check DP claims.",
    "**AI link:** DP in AI may carry federal requirements (EO 13960; NIST, p. 8).",
    "**Publishing ε** “establishes trust and accountability” (p. 14).",
], size=16, after=8)
text(s, MARGIN + 0.25, 4.5, 5.4, 0.3, "NIST DP PYRAMID: EACH LAYER RESTS ON THE ONE BELOW", size=12, color=ACCENT,
     bold=True, after=0, kind="label")
PYR = [("ε and unit of privacy", 2.5, NAVY), ("Algorithms, utility, bias", 3.9, ACCENT),
       ("Security, access control, trust, data collection", 5.3, TEAL)]
for i, (lab_, pw, c_) in enumerate(PYR):
    py = 4.88 + i * 0.6
    rect(s, MARGIN + 2.95 - pw / 2, py, pw, 0.52, c_, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(s, MARGIN + 2.95 - pw / 2, py, pw, 0.52, lab_, size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0, kind="label")
rx = 6.75
text(s, rx, 1.75, SW - MARGIN - rx, 0.3, "WHY IT MITIGATES THE THREAT", size=12, color=ACCENT, bold=True, after=0,
     kind="label")
CHAINS = ["Auditable guarantee", "Regulators accept sharing", "Banks train together", "Cross-bank fraud visible"]
cbw, cga = 1.22, 0.33
for i, lab_ in enumerate(CHAINS):
    x = rx + i * (cbw + cga)
    rect(s, x, 2.12, cbw, 1.1, TEAL if i == 3 else NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    text(s, x + 0.06, 2.12, cbw - 0.12, 1.1, lab_, size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="label")
    if i < 3:
        block_arrow(s, x + cbw + 0.03, 2.51, w=0.27, h=0.32)
text(s, rx, 3.3, SW - MARGIN - rx, 0.4, "BIS: legal clarity on privacy-enhanced data is “crucial” (p. 61).",
     size=14, color=INK, italic=True, after=0)
text(s, rx, 3.8, SW - MARGIN - rx, 0.3, "WHAT DRIVES ADOPTION", size=12, color=ACCENT, bold=True, after=0)
FACT = ["Legal clarity", "Data standards (ISO 20022, LEI)", "Fit with bank systems",
        "Lower compute cost", "A trusted convener (Swift)"]
for i, f_ in enumerate(FACT):
    y = 4.17 + i * 0.51
    rect(s, rx, y, SW - MARGIN - rx, 0.44, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2)
    dot(s, rx + 0.25, y + 0.22, 0.2, GOLD)
    text(s, rx + 0.5, y, SW - MARGIN - rx - 0.6, 0.44, f_, size=16, color=INK, anchor=MSO_ANCHOR.MIDDLE, after=0)
footer(s, "Sources: Near et al. (2025, pp. 4, 8, 14); BIS (2023, pp. 14, 61, 67); Dave and Santhanagopalan (2024); "
          "Swift (2025). Mitigation chain: author's analysis.", 8)
notes(s, """The current trend is AI governance turning privacy-enhancing technologies into evidence that can be audited. In
March 2025 NIST published SP 800-226, Guidelines for Evaluating Differential Privacy Guarantees. It is written for business
owners, privacy and security staff, engineers and data scientists, it lists combating fraud among the uses of data
analytics, and it gives a differential privacy pyramid and a set of named privacy hazards for evaluating a claimed
guarantee. The AI governance link is explicit on page 8: NIST says that using differential privacy with machine learning or
other forms of AI may present specific requirements, and it cites Executive Order 13960 on promoting trustworthy AI in the
federal government. On page 14 it says that publishing privacy parameters establishes trust and accountability, and it
notes that smaller epsilon means stronger privacy but lower accuracy. The chain on the right is my analysis of why this
mitigates the threat: a guarantee that can be checked is what lets regulators accept sharing, sharing lets banks train
detectors together, and joint training exposes the cross-bank chains from slide 3. The second link rests on BIS, which says
on page 61 that it is crucial to obtain legal clarity regarding the classification of privacy-enhanced data, especially
personal data, so that institutions operate within the law. What drives adoption: legal clarity; shared data standards
such as ISO 20022 payment messages and the legal entity identifier, which BIS points to; fit with existing financial
systems, which Google Cloud names as a condition for widespread federated learning; lower compute cost, since BIS says the
cost of machine learning and privacy-enhancing technologies can grow non-linearly with data volume; and a trusted convener,
such as Swift, a member-owned cooperative that brought 13 banks into one experiment.""")

# ---- slide 9: reflection ---------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Reflection: from one-bank detectors to shared ones", "Self-reflection")
MODS = [("M1", "Gaussian IDS"), ("M2", "Classical ciphers"), ("M3", "Autoencoder IDS"), ("M4", "Fraud detection"),
        ("M6, M8–9", "Attacks, defenses"), ("M10", "Federated learning"), ("M11", "Privacy-preserving AI")]
mw = (SW - 2 * MARGIN - 6 * 0.14) / 7
for i, (m, d_) in enumerate(MODS):
    x = MARGIN + i * (mw + 0.14)
    c_ = TEAL if m in ("M10", "M11") else RED if m.startswith("M6") else GOLD if m == "M2" else ACCENT
    rect(s, x, 1.75, mw, 1.3, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, x, 1.75, mw, 0.08, c_)
    text(s, x + 0.16, 1.92, mw - 0.26, 0.4, m, size=19, color=c_, bold=True, after=0)
    text(s, x + 0.16, 2.4, mw - 0.26, 0.6, d_, size=15, color=INK, after=0, spacing=1.0)
bullets(s, MARGIN, 3.35, 12.1, 3.4, [
    "**M1, M3, M4:** one-dataset detectors; one bank's view caps them.",
    "**M2:** ciphers hide data; HE computes on it while encrypted.",
    "**What changed:** in Aurora and my M10 lab alike, the most private setup paid the most in performance; "
    "privacy is a budget I spend deliberately.",
    "**Aspiration:** AI security: shared detectors, attack-tested as in M6, M8–9, with ε reported.",
], size=19, after=14)
footer(s, "AAI6680 AI for Cybersecurity: course labs and decks, Modules 1–11; Parisi (2019, Chapter 5); "
          "BIS (2023).", 9)
notes(s, """Looking back over the course: in Module 1 I built a Gaussian anomaly detector on network flows, which is the
Chapter 5 method, in Module 3 an autoencoder detector, and in Module 4 a credit card fraud model. Each learned from one
dataset, and this module showed me that for fraud that crosses banks, a single institution's view sets the ceiling on what
those detectors can catch. Module 2 connects to homomorphic encryption: the classical ciphers I broke there only hide data,
and once decrypted the data is exposed to whoever computes on it, while homomorphic encryption lets a server compute on
data that stays encrypted. What changed my thinking is the trade-off on slide 5. In my Module 10 lab, federated training
lost accuracy against centralized training, and in Aurora the most private arrangement cut false alerts least. I used to
treat privacy as a yes-or-no property; I now treat it as a budget to spend deliberately, choosing where data stays
encrypted, where noise is acceptable and what is shared. In Modules 6, 8 and 9 I attacked models with adversarial examples
and defended them, which taught me to test a model the way an attacker would, and federated systems need that testing
because BIS warns that model updates can leak training data. My aspiration is to work in AI security, building fraud and
intrusion detectors that organizations can train together, attack-testing them, and reporting the privacy parameter
alongside accuracy.""")

# ---- slide 10: references ---------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "References", "APA 7th edition")
REFS = [
    "Bank for International Settlements. (2023). *Project Aurora: The power of data, technology and collaboration to combat money laundering across institutions and borders*. BIS Innovation Hub. https://www.bis.org/publ/othp66.htm",
    "Dave, V., & Santhanagopalan, A. (2024, December 10). *Google Cloud and Swift pioneer advanced AI and federated learning tech to help combat payments fraud*. Google Cloud Blog. https://cloud.google.com/blog/products/identity-security/google-cloud-and-swift-pioneer-advanced-ai-and-federated-learning-tech",
    "Erlingsson, Ú., Pihur, V., & Korolova, A. (2014). RAPPOR: Randomized aggregatable privacy-preserving ordinal response. In *Proceedings of the 2014 ACM SIGSAC Conference on Computer and Communications Security* (pp. 1054–1067). ACM. https://doi.org/10.1145/2660267.2660348",
    "Federal Bureau of Investigation. (2026). *2025 IC3 annual report*. Internet Crime Complaint Center. https://www.ic3.gov/AnnualReport/Reports/2025_IC3Report.pdf",
    "Lauter, K., Kannepalli, S., Laine, K., & Cruz Moreno, R. (2021, January 21). *Password Monitor: Safeguarding passwords in Microsoft Edge*. Microsoft Research Blog. https://www.microsoft.com/en-us/research/blog/password-monitor-safeguarding-passwords-in-microsoft-edge/",
    "Near, J. P., Darais, D., Lefkovitz, N., & Howarth, G. S. (2025). *Guidelines for evaluating differential privacy guarantees* (NIST Special Publication 800-226). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.SP.800-226",
    "Parisi, A. (2019). *Hands-on artificial intelligence for cybersecurity: Implement smart AI systems for preventing cyber attacks and detecting threats and network anomalies*. Packt Publishing.",
    "Swift. (2025, September 15). *Swift AI innovation creates blueprint for banks to stop fraud faster through cross-border collaboration* [Press release]. Yahoo Finance. https://finance.yahoo.com/news/swift-ai-innovation-creates-blueprint-080000419.html",
]
box = text(s, MARGIN, 1.5, SW - 2 * MARGIN, 5.4, REFS, size=14, color=INK, after=6, spacing=1.0, kind="ref")
for p in box.text_frame.paragraphs:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.35))))
    pPr.set("indent", str(-Emu(Inches(0.35))))
footer(s, "Short forms in citations: BIS = Bank for International Settlements; FBI = Federal Bureau of Investigation.", 10)
notes(s, """These are the eight sources used in the deck, in APA 7th edition: the course textbook, the FBI's annual
crime report, a BIS proof-of-concept report, a NIST guideline, a peer-reviewed ACM CCS paper, a Swift press release, and
technical posts from Microsoft Research and Google Cloud. Results from my Module 10 lab are my own work and are labeled
as such where they appear.""")


prs.save(OUT)
print(f"Wrote {OUT}")


# ---- word count for slides 2-9 ---------------------------------------------------------------------------
def words(shape):
    """Tokens that contain a letter or digit; separators such as "·" and "=" are not words."""
    if not shape.has_text_frame:
        return 0
    return sum(1 for t in shape.text_frame.text.split() if re.search(r"[A-Za-z0-9]", t))


tot = {"title": 0, "prose": 0, "matrix": 0, "label": 0}
for idx, sl in enumerate(prs.slides, start=1):
    if not 2 <= idx <= 9:
        continue
    per = {"title": 0, "prose": 0, "matrix": 0, "label": 0}
    for sh in sl.shapes:
        if sh.name in per:
            per[sh.name] += words(sh)
    for k in tot:
        tot[k] += per[k]
    print(f"slide {idx}: title+kicker {per['title']}, body prose {per['prose']}, matrix cells {per['matrix']}, "
          f"chart/diagram labels {per['label']}")
print(f"slides 2-9: title+kicker {tot['title']}, body prose {tot['prose']}, matrix cells {tot['matrix']}, "
      f"chart/diagram labels {tot['label']}; titles + body = {tot['title'] + tot['prose']}")
