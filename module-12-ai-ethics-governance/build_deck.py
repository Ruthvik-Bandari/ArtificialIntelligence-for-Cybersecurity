"""Build the Module 12 bias, transparency and accountability deck (16:9, ten slides) with python-pptx.

Usage:  uv run --no-project --quiet --with python-pptx python build_deck.py
Output: Bandari_Ruthvik_Nath_Module12_Bias_Transparency_Accountability.pptx

Every figure on the slides comes from a source in the reference list or from the author's own
course labs (Modules 5, 9 and 11, labelled as such). The script prints a word count for slides 2-9
at the end: "prose" is every text box except footers, chart and diagram labels.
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
OUT = HERE / "Bandari_Ruthvik_Nath_Module12_Bias_Transparency_Accountability.pptx"
DATE = "December 6, 2026"

# ---- palette (shared with the Module 6, 8, 10 and 11 decks) -------------------------------------------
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


def row_note(slide, x, y, w, h, color, label, body, tag, size=16):
    """Compact example row: colored rule, small caps label, body and an evidence tag."""
    rect(slide, x, y, w, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(slide, x, y, 0.08, h, color)
    text(slide, x + 0.28, y + 0.12, w - 0.45, 0.28, label.upper(), size=11, color=color, bold=True, after=0)
    text(slide, x + 0.28, y + 0.42, w - 0.45, h - 0.5, body, size=size, color=INK, after=0, spacing=1.05)
    text(slide, x + w - 2.2, y + 0.12, 2.05, 0.28, tag, size=11, color=MUTED, bold=True, align=PP_ALIGN.RIGHT,
         after=0, kind="label")


# ---- slide 1: title ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, SH, NAVY)
rect(s, MARGIN, 1.4, 0.9, 0.08, TEAL)
text(s, MARGIN, 1.65, 12.0, 1.7, ["Bias, Transparency and Accountability", "in Security AI"],
     size=42, color=WHITE, bold=True, spacing=1.0, after=0)
text(s, MARGIN, 3.45, 12.0, 1.0, "An AI governance consultant's review of how organizations put ethical AI into "
     "cybersecurity operations", size=21, color=SOFT, spacing=1.1)
text(s, MARGIN, 4.85, 12.0, 1.4, ["Ruthvik Nath Bandari",
                                    "AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD", DATE],
     size=16, color=SOFT, after=4)
notes(s, """I am presenting as an AI governance consultant. The question is how organizations put ethical AI into
security operations, and where they fall short. Step 1 covers bias and fairness: where bias appears in face recognition,
behavioral fraud scoring and threat classification, how organizations measure it, what reduces it and who carries the
harm. Step 2 covers transparency and accountability: explainable AI for alerts, governance structures, accountability
mechanisms and regulation by sector. Slide 7 is my ethical framework assessment chart, slide 8 turns it into a roadmap
for a security operations center, and I close with a reflection on the course. Every result is labeled as a field result,
a benchmark or one of my own lab results.""")

# ---- slide 2: bias types and examples -----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Bias appears in faces, behavior and threat labels", "Step 1 · Types of bias, with examples")
end_a = hbars(s, MARGIN, 1.75, 6.0, "Subjects with a false alert · threshold 0.56", [
    ("Black", 22 / 25 * 100, "22", RED),
    ("Asian", 8 / 25 * 100, "8", GOLD),
    ("White", 3 / 25 * 100, "3", GREY),
], lab_w=1.3)
end_b = hbars(s, MARGIN, end_a + 0.2, 6.0, "Same test · default threshold 0.60", [
    ("Black", 4 / 25 * 100, "4", RED),
    ("Asian", 2 / 25 * 100, "2", GOLD),
    ("White", 0, "0", GREY),
], lab_w=1.3)
text(s, MARGIN, end_b + 0.12, 6.0, 0.95, "UK police live face recognition, NPL field benchmark: Black subjects were 29% "
     "of recognition opportunities, White 45%. Gap significant at 0.56 (p < 0.01), not at 0.60.", size=14,
     color=MUTED, after=0, spacing=1.05, kind="label")
rx = 7.0
EX = [
    (RED, "Facial recognition · demographic", "Across 189 algorithms, false-positive rates often varied 10 to over "
     "100 times between groups; false negatives, usually under 3 times.", "BENCHMARK"),
    (GOLD, "Behavioral analysis · proxy", "UK DWP's fraud model flagged non-UK nationals more often, yet reviewers "
     "rejected their requests at the UK rate.", "FIELD"),
    (ACCENT, "Threat classification · dataset", "My phishing model scored PR-AUC 1.000 on synthetic mail but caught "
     "0.0% of 1,000 real phishing emails.", "OWN LAB · M5"),
]
for i, (c_, lab_, body, tag) in enumerate(EX):
    row_note(s, rx, 1.75 + i * 1.62, SW - MARGIN - rx, 1.48, c_, lab_, body, tag)
footer(s, "Sources: Mansfield (2023, pp. 1, 19); Grother et al. (2019, p. 2); DWP (2025, para. 21); Neupane et al. "
          "(2022, p. 8); author's Module 5 lab (own result).", 2)
notes(s, """What types of bias commonly occur? Three, one per security use. First, demographic bias in face recognition.
The chart is a field benchmark from the UK National Physical Laboratory, which tested the NEC NeoFace system used by the
Metropolitan Police and South Wales Police on video from five real live-face-recognition deployments in 2022, against a
demographically balanced watchlist of 178,000 images. At a face-match threshold of 0.56, 22 Black subjects had a false
alert against 8 Asian and 3 White subjects, even though Black subjects were only 29 percent of the recognition
opportunities and White subjects 45 percent; that imbalance is statistically significant, p below 0.01. At the default
threshold of 0.60 the counts fall to 4, 2 and 0 and the difference is not significant. NIST's 2019 benchmark of 189
mostly commercial algorithms from 99 developers, run on 18.27 million images of 8.49 million people, found the same pattern
at scale: false-positive rates often differ by factors of 10 to beyond 100 between demographic groups, while false
negatives usually differ by factors below 3. Second, proxy bias in behavioral analysis. The UK Department for Work and
Pensions risk-scores Universal Credit advance requests for fraud. Its 2025 fairness assessment found the model referred
non-UK nationals more often than UK nationals, but human decision makers rejected referred requests at an equivalent rate,
so the extra referrals did not reflect extra fraud. Third, dataset bias in threat classification. In my Module 5 lab,
every classifier reached a PR-AUC of 1.000 on synthetic phishing, but the ensemble caught 0.0 percent of 1,000 real
phishing emails, because it had learned the templates. A related class bias appears in research: a SHAP-explained
intrusion detector from Wang and colleagues was more confident on attacks with many connections, such as probes and denial
of service, than on privilege escalation.""")

# ---- slide 3: detection, mitigation, impact -------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Measure errors by group, then fix thresholds and process", "Step 1 · Detection, mitigation and impact")
cw, gx = 3.95, 0.18
COLS3 = [
    (ACCENT, "How bias is detected", [
        "**Split errors by group**, with significance tests (NPL).",
        "**Test the deployed algorithm** on its own operational images (NIST).",
        "**Compare referral and confirmed-fraud rates** per group (DWP).",
    ]),
    (TEAL, "What mitigates it", [
        "**Raise the threshold:** no significant gap at 0.60 or above (NPL).",
        "**Blind review:** DWP reviewers never see the risk score.",
        "**No action on an AI lead alone:** Detroit requires independent evidence.",
    ]),
    (RED, "Who carries the harm", [
        "**Black residents:** all known wrongful face-recognition arrests in Detroit, Robert Williams's included.",
        "**Non-UK nationals and some age groups:** extra fraud checks (DWP).",
    ]),
]
for k, (c_, ttl, items) in enumerate(COLS3):
    x = MARGIN + k * (cw + gx)
    rect(s, x, 1.75, cw, 3.6, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, 1.75, cw, 0.08, c_)
    text(s, x + 0.25, 1.98, cw - 0.5, 0.3, ttl.upper(), size=12, color=c_, bold=True, after=0)
    bullets(s, x + 0.25, 2.4, cw - 0.45, 2.9, items, size=16, after=10, marker_color=c_)
strip(s, 5.55, 1.2, "**Most effective so far:** threshold calibration, the only fix with measured results. "
      "**Own lab (M11):** DP-SGD cost 0.8 points of accuracy, yet high-earner recall fell .595 to .579, so report "
      "per-group metrics.", color=TEAL, size=16)
footer(s, "Sources: Mansfield (2023, pp. 4–5, 19); Grother et al. (2019, p. 3); DWP (2025, paras. 10, 15–24); ACLU "
          "(2024); author's Module 11 lab (own result).", 3)
notes(s, """How are organizations detecting and measuring bias? The National Physical Laboratory counted false alerts and
true matches separately for each gender, ethnicity and age group, used a demographically balanced reference set so the
watchlist itself added no bias, and tested differences at a 0.05 significance level set before the analysis. NIST's
demographic study says it is incumbent on the system owner to know their algorithm, and recommends measuring the accuracy
of the operational algorithm on the operational image data. The Department for Work and Pensions uses two metrics per
group: the share of requests the model rates high risk, and the share of those a human confirms as fraud, compared with
relative likelihoods. If the two disagree, that is the signal to look further. Which mitigation strategies are proving
most effective? Threshold calibration is the one with measured results: at 0.64 or above there were no false alerts at
all, and at 0.60 the gap between groups was not significant, so NPL recommends 0.6 or above where operationally possible.
The department sends a blend of high-risk and random control referrals to staff who do not see the risk rating or know a
model made the referral, a human always makes the decision, and because the age and nationality metrics disagreed, the
model will be retrained. After the wrongful arrest of Robert Williams, Detroit's settlement bars a photo lineup based only
on a face-recognition lead without independent evidence, and requires two supervisors to sign off before an arrest warrant
is sought. Impact: the ACLU notes that in each known face-recognition wrongful arrest in Detroit the person arrested was
Black. Non-UK nationals and some age groups face extra checks, and approved high-risk requests are paid a median one day
later. My own Module 11 lab shows why per-group reporting matters: DP-SGD at epsilon 0.5 reached 84.1 percent accuracy
against 84.9 percent without privacy, but recall for the high-earner class fell from .595 to .579, and precision fell
more.""")

# ---- slide 4: XAI and decision transparency -----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Explanations analysts can check, records others can audit", "Step 2 · Explainable AI and decision transparency")
text(s, MARGIN, 1.75, 6.2, 0.3, "SHAP-EXPLAINED INTRUSION ALERT (WANG ET AL., VIA NEUPANE ET AL.)", size=12, color=ACCENT,
     bold=True, after=0, kind="label")
FLOW4 = [("Alert: neptune attack (SYN flood)", NAVY), ("SHAP: top 4 features relate to DoS, SYN flood", ACCENT),
         ("Analyst confirms or escalates", TEAL)]
fw4 = (6.2 - 2 * 0.42) / 3
for i, (lab_, c_) in enumerate(FLOW4):
    x = MARGIN + i * (fw4 + 0.42)
    rect(s, x, 2.15, fw4, 1.25, c_, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    text(s, x + 0.1, 2.15, fw4 - 0.2, 1.25, lab_, size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="label")
    if i < 2:
        block_arrow(s, x + fw4 + 0.07, 2.62)
bullets(s, MARGIN, 3.7, 6.2, 2.9, [
    "**Local and global:** explains one alert and the whole model.",
    "**Limit:** SHAP cannot run in real time.",
    "**White-box models** are often preferred where audits are strict.",
], size=17, after=10)
rx = 7.05
text(s, rx, 1.75, SW - MARGIN - rx, 0.3, "DECISION RECORDS AND HONEST EVALUATION", size=12, color=ACCENT, bold=True,
     after=0)
bullets(s, rx, 2.15, SW - MARGIN - rx, 2.6, [
    "**Detroit:** each search form logs input-photo quality; prosecutors receive it.",
    "**EU AI Act:** instructions must state accuracy and cybersecurity metrics (Art. 13).",
    "**Own lab (M9):** FGSM training held 86.3% under FGSM; PGD cut it to 10.8%.",
], size=17, after=10)
rect(s, rx, 4.95, SW - MARGIN - rx, 1.75, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
rect(s, rx, 4.95, 0.08, 1.75, TEAL)
text(s, rx + 0.3, 4.95, SW - MARGIN - rx - 0.45, 1.75, "**How transparency is achieved:** feature attributions for "
     "analysts, written records for reviewers, strongest-attack results for buyers.", size=17,
     anchor=MSO_ANCHOR.MIDDLE, after=0)
footer(s, "Sources: Neupane et al. (2022, pp. 6, 8–9), research result; ACLU (2024); AI Act (2024), Art. 13; author's "
          "Module 9 lab (own result).", 4)
notes(s, """How are organizations making AI security decisions more transparent? On three levels. For analysts, feature
attributions. Neupane and colleagues' survey of explainable intrusion detection describes Wang and colleagues' framework,
the first use of SHAP for intrusion detection. Two neural networks classify traffic, and a SHAP module explains both single
predictions and the model as a whole. For a neptune attack, a flood of SYN packets, the top four features in the
explanation related to denial of service and SYN floods, which is what an analyst would expect, so the analyst can confirm
the alert with more confidence. The survey lists the limits: SHAP cannot work in real time, and it needs testing on more
datasets and stronger attacks. It also notes that white-box models such as rules and regressions are often preferred, or
required, where decisions need a high degree of auditing. LIME is the other common method, fitting a simple local model
around one prediction. For reviewers, written decision records. Detroit's settlement requires investigators to fill in
forms that record the quality of the input photo and how many other photos of the identified person were in the database
but did not come up, and those forms go to the prosecutor and can reach the defense. Under the EU AI Act, high-risk
systems must be transparent enough for deployers to interpret their output, and the instructions for use must state the
level of accuracy, robustness and cybersecurity they were tested against. For buyers, honest evaluation. In my Module 9
lab, a model trained with FGSM held 86.3 percent accuracy against FGSM at epsilon 0.1, but PGD at the same budget cut it
to 10.8 percent: gradient masking. A vendor that reports only the weaker attack is not being transparent.""")

# ---- slide 5: governance and accountability ----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Accountability needs an owner, an outside check and an off switch", "Step 2 · Governance and accountability")
text(s, MARGIN, 1.75, SW - 2 * MARGIN, 0.3, "GOVERNANCE STRUCTURE · NIST AI RMF AND ISO/IEC 42001", size=12,
     color=ACCENT, bold=True, after=0, kind="label")
CHAIN5 = [("Executive owner", "GOVERN 2.3", NAVY), ("Documented roles, human-AI oversight", "GOVERN 2.1, 3.2", ACCENT),
          ("Independent audit", "ISO/IEC 42001 certification", ACCENT), ("Appeal, override, switch off", "MANAGE 2.4, 4.1", TEAL)]
cw5 = (SW - 2 * MARGIN - 3 * 0.42) / 4
for i, (lab_, sub, c_) in enumerate(CHAIN5):
    x = MARGIN + i * (cw5 + 0.42)
    rect(s, x, 2.12, cw5, 1.05, c_, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    text(s, x + 0.12, 2.12, cw5 - 0.24, 1.05, [f"**{lab_}**", sub], size=15, color=WHITE, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="label")
    if i < 3:
        block_arrow(s, x + cw5 + 0.07, 2.48)
text(s, MARGIN, 3.45, SW - 2 * MARGIN, 0.3, "ACCOUNTABILITY MECHANISMS IN USE", size=12, color=ACCENT, bold=True,
     after=0)
MECH = [
    (GOLD, "AWS · 2024", "ISO/IEC 42001 certificate for Bedrock and three other AI services, from an accredited auditor."),
    (RED, "Detroit Police · 2024", "Two supervisors sign off; audit of face-recognition warrants since 2017; court "
     "enforces for four years."),
    (TEAL, "UK DWP · 2025", "A human makes every decision; fairness assessment published."),
    (ACCENT, "EU AI Act", "Automatic logs (Art. 12), kept at least six months by deployers (Art. 26)."),
]
for k, (c_, ttl, body) in enumerate(MECH):
    x = MARGIN + k * (cw5 + 0.42)
    rect(s, x, 3.82, cw5, 2.55, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    rect(s, x, 3.82, cw5, 0.08, c_)
    text(s, x + 0.2, 4.02, cw5 - 0.4, 0.3, ttl.upper(), size=12, color=c_, bold=True, after=0)
    text(s, x + 0.2, 4.4, cw5 - 0.4, 1.9, body, size=17, color=INK, after=0, spacing=1.05)
footer(s, "Sources: NIST (2023, pp. 23, 32–33); Duffer et al. (2024); ACLU (2024); DWP (2025, paras. 9–11); "
          "AI Act (2024), Arts. 12, 26.", 5)
notes(s, """What governance structures oversee AI security systems? The top row is the structure I see across the
sources. NIST's AI Risk Management Framework asks that executive leadership take responsibility for decisions about AI
risk, GOVERN 2.3; that roles and lines of communication are documented and clear, GOVERN 2.1; and that roles for human-AI
configurations and oversight are defined, GOVERN 3.2. An independent check comes from ISO/IEC 42001, a management system
standard with requirements and controls for responsible AI development and use. Amazon Web Services announced in November
2024 that it was the first major cloud provider certified for AI services, covering Amazon Bedrock, Amazon Q Business,
Amazon Textract and Amazon Transcribe, certified by Schellman Compliance, which the ANSI National Accreditation Board
accredits. The last link is the power to stop: MANAGE 2.4 asks for mechanisms to supersede, disengage or deactivate AI
systems that perform inconsistently with their intended use, and MANAGE 4.1 asks for appeal and override, incident
response and decommissioning. The bottom row shows accountability mechanisms in use. Detroit's settlement requires two
supervisory officials to sign off before a warrant is sought, an audit of all cases since 2017 in which face recognition
was used to obtain an arrest warrant, and training on the technology's higher misidentification rates for people of color;
the federal court can enforce it for four years. The UK Department for Work and Pensions says its departmental governance
covered the model's design and operation, including the public sector equality duty, that there is no automated decision
making, and it publishes the fairness assessment. Under the EU AI Act, high-risk systems must log events automatically,
and deployers must keep those logs for at least six months.""")

# ---- slide 6: regulation by sector ---------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Regulation sets a transparency floor, with gaps for security", "Step 2 · Regulatory requirements by sector")
HDR6 = ["Sector", "What the rule requires", "Effect on transparency"]
W6 = [2.6, 5.15, 4.13]
ROWS6 = [
    ("Biometric identification (EU)", "High-risk (Annex III); two people verify a match before action (Art. 14(5))",
     "Waivable for police and borders"),
    ("Any high-risk AI (EU)", "Bias examination of data (Art. 10); accuracy metrics (Art. 13); explanation on request "
     "(Art. 86)", "Documentation becomes mandatory"),
    ("Financial services (EU)", "Credit scoring is high-risk; fraud-detection AI is excluded (Annex III 5(b))",
     "Fraud models fall to voluntary practice"),
    ("Public sector (UK)", "Public sector equality duty (DWP)", "Fairness assessment published"),
    ("Policing (US, Detroit)", "Court-enforced settlement, not a statute", "Search records reach the defense"),
]
y = 1.65
x = MARGIN
for j, h_ in enumerate(HDR6):
    rect(s, x, y, W6[j], 0.5, NAVY)
    text(s, x + 0.15, y, W6[j] - 0.25, 0.5, h_, size=15, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE, after=0,
         kind="label")
    x += W6[j] + 0.03
y += 0.56
for i, row in enumerate(ROWS6):
    x = MARGIN
    for j, cell in enumerate(row):
        rect(s, x, y, W6[j], 0.74, ACCENT if j == 0 else LIGHT)
        text(s, x + 0.15, y, W6[j] - 0.25, 0.74, f"**{cell}**" if j == 0 else cell, size=14,
             color=WHITE if j == 0 else INK, anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="matrix")
        x += W6[j] + 0.03
    y += 0.78
strip(s, y + 0.12, 0.72, "**Influence:** binding rules force documentation and logs; security exemptions leave fraud "
      "and policing AI to voluntary frameworks.", color=ACCENT, size=16)
footer(s, "Sources: AI Act (2024), Arts. 10, 13, 14, 86, 113, Annex III; DWP (2025, para. 9); ACLU (2024). "
          "EU dates as published; later amendments not reviewed.", 6)
notes(s, """How do regulations influence transparency practices? They set a floor, and the floor has gaps exactly where
security AI sits. Remote biometric identification is high-risk under Annex III of the EU AI Act, and Article 14(5) says no
action may be taken on an identification unless at least two competent people have separately verified it; but that
requirement does not apply to law enforcement, migration, border control or asylum where Union or national law considers
it disproportionate. For any high-risk system, Article 10 requires the training data to be examined for possible biases
and measures to detect, prevent and mitigate them, and it even allows providers to process special categories of personal
data when strictly necessary for bias detection. Article 13 requires instructions for use that state accuracy, robustness
and cybersecurity metrics, and Article 86 gives a person affected by a decision based on an Annex III system the right to
clear and meaningful explanations. In financial services, credit scoring is high-risk, but Annex III point 5(b) explicitly
excludes AI used to detect financial fraud, so fraud models are not high-risk on that ground. As published, the regulation
applies from 2 August 2026, with Article 6(1) from 2 August 2027; I have not reviewed later amendments. In the UK public
sector, the Department for Work and Pensions cites the public sector equality duty, and it has published its fairness
assessment. In US policing there is no federal statute in my sources; in Detroit the rules came from a court-enforced
settlement, and its search forms reach prosecutors and can reach the defense. So regulation drives documentation,
logging and explanation where it binds, and voluntary frameworks have to cover the rest.""")

# ---- slide 7: ethical framework assessment chart ---------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Ethical Framework Assessment Chart", "Author's assessment · five criteria, four frameworks")
CRIT = ["Bias", "Transparency", "Accountability", "Enforceability", "Security fit", "Recommendation"]
GOOD, MIX, BAD, NA = R_LOW, R_MED, R_CRIT, LIGHT
FW = [
    ("NIST AI RMF", "voluntary, US", [
        ("Strong", "fairness measured (MEASURE 2.11)", GOOD), ("Strong", "explained, documented (2.8–2.9)", GOOD),
        ("Strong", "executive owner (GOVERN 2.3)", GOOD), ("Weak", "voluntary", BAD),
        ("Strong", "security tested (MEASURE 2.7)", GOOD), "Run the SOC by it"]),
    ("EU AI Act", "binding, EU", [
        ("Strong", "data bias examined (Art. 10)", GOOD), ("Strong", "metrics, explanation (Arts. 13, 86)", GOOD),
        ("Strong", "logs, oversight (Arts. 12, 14)", GOOD), ("Strong", "binding from Aug 2026", GOOD),
        ("Partial", "fraud AI excluded; police waivers", MIX), "Meet it even where exempt"]),
    ("ISO/IEC 42001", "certifiable standard", [
        ("Not rated", "full text not reviewed", NA), ("Not rated", "full text not reviewed", NA),
        ("Strong", "accredited third-party audit", GOOD), ("Partial", "voluntary, but audited", MIX),
        ("Partial", "management system; controls not reviewed", MIX), "Require it of AI vendors"]),
    ("Detroit FRT settlement", "court order, one city", [
        ("Partial", "bias training, no metrics", MIX), ("Strong", "search forms to prosecutor", GOOD),
        ("Strong", "two sign-offs; audit since 2017", GOOD), ("Strong", "court-enforced, 4 years", GOOD),
        ("Partial", "one use case only", MIX), "Never act on AI alone"]),
]
lw7, cg = 2.25, 0.05
cw7 = (SW - 2 * MARGIN - lw7 - 6 * cg) / 6
y0, hh, rh = 1.55, 0.5, 0.98
for j, name in enumerate(CRIT):
    x = MARGIN + lw7 + cg + j * (cw7 + cg)
    rect(s, x, y0, cw7, hh, TEAL if j == 5 else NAVY)
    text(s, x, y0, cw7, hh, name, size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
         after=0, kind="label")
text(s, MARGIN, y0, lw7, hh, ["Green strong, amber partial,", "red weak, grey not rated"], size=11, color=MUTED,
     after=0, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, kind="label")
for i, (lab_, sub, cells) in enumerate(FW):
    y = y0 + hh + cg + i * (rh + cg)
    rect(s, MARGIN, y, lw7, rh, ACCENT)
    text(s, MARGIN + 0.15, y, lw7 - 0.25, rh, [f"**{lab_}**", sub], size=14, color=WHITE, anchor=MSO_ANCHOR.MIDDLE,
         after=0, spacing=1.0, kind="label")
    for j, cell in enumerate(cells):
        x = MARGIN + lw7 + cg + j * (cw7 + cg)
        if j == 5:
            rect(s, x, y, cw7, rh, WHITE, outline=TEAL)
            text(s, x + 0.12, y, cw7 - 0.2, rh, f"**{cell}**", size=13, color=TEAL, anchor=MSO_ANCHOR.MIDDLE,
                 after=0, spacing=1.0, kind="matrix")
            continue
        rating, ev, fill = cell
        rect(s, x, y, cw7, rh, fill)
        text(s, x + 0.12, y, cw7 - 0.2, rh, [f"**{rating}**", ev], size=12, color=INK, anchor=MSO_ANCHOR.MIDDLE,
             after=0, spacing=1.0, kind="matrix")
yi = y0 + hh + cg + len(FW) * (rh + cg) + 0.08
strip(s, yi, 0.62, "**Verdict:** no single framework covers all five; combine NIST's process, the AI Act's floor and "
      "Detroit's human check.", color=TEAL, size=15)
footer(s, "Ratings: author's assessment of slides 2–6. Sources: NIST (2023, pp. 2, 23, 30); AI Act (2024); Duffer "
          "et al. (2024); ACLU (2024).", 7)
notes(s, """This is my ethical framework assessment chart. It rates four frameworks against five criteria. Bias asks
whether the framework requires bias to be measured or mitigated. Transparency asks whether it requires explanations or
documentation. Accountability asks whether it names who answers for a decision. Enforceability asks whether anyone can
compel compliance. Security fit asks whether it covers security AI specifically. NIST's AI RMF is strong on four
criteria: MEASURE 2.11 asks for fairness and bias to be evaluated and documented, MEASURE 2.8 and 2.9 cover transparency and
explanation, GOVERN 2.3 puts responsibility on executive leadership, and MEASURE 2.7 evaluates security and resilience;
but NIST itself calls the framework voluntary, so enforceability is weak. The EU AI Act is binding and strong on bias,
transparency and accountability, but I rate its security fit partial because fraud-detection AI is excluded from the credit
scoring category and police can waive the two-person check. For ISO/IEC 42001 I could read only the public description
through the AWS announcement, since the standard itself is paywalled, so I did not rate bias or transparency; its strength
is an accredited third-party audit of an AI management system, and its enforceability is partial because certification is
voluntary. The Detroit settlement is narrow, one police department and one use case, but it is the most enforceable
accountability mechanism here, with court enforcement for four years. Its bias rating is partial because it relies on
training and process rather than measured error rates. Recommendations, in the last column: use NIST to run the security
operations center, meet the AI Act's requirements even where security uses are exempt, require ISO/IEC 42001 certification
from AI vendors, and copy Detroit's rule that no action is taken on an AI lead alone.""")

# ---- slide 8: SOC roadmap ---------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Roadmap: governing AI in a security operations center", "Recommendations · actionable steps")
STEPS8 = [
    (NAVY, "1", "Own", "Inventory every security model; name an executive owner."),
    (ACCENT, "2", "Measure", "Per-group false alerts on own data; strongest attacks; real-world holdout."),
    (RED, "3", "Guard", "Threshold set at the equity point; blind review; no action on AI alone."),
    (GOLD, "4", "Explain", "SHAP for escalated alerts; decision forms; six-month logs."),
    (TEAL, "5", "Monitor", "Publish fairness results yearly; appeal route; off switch."),
]
w8 = (SW - 2 * MARGIN - 4 * 0.3) / 5
for i, (c_, n_, ttl, body) in enumerate(STEPS8):
    x = MARGIN + i * (w8 + 0.3)
    rect(s, x, 1.75, w8, 3.55, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    rect(s, x, 1.75, w8, 0.08, c_)
    dot(s, x + 0.5, 2.38, 0.56, c_, n_, size=18)
    text(s, x + 0.95, 2.13, w8 - 1.05, 0.5, ttl, size=20, color=NAVY, bold=True, anchor=MSO_ANCHOR.MIDDLE, after=0)
    text(s, x + 0.25, 2.9, w8 - 0.45, 2.3, body, size=16, color=INK, after=0, spacing=1.08)
    if i < 4:
        block_arrow(s, x + w8 + 0.02, 3.35, w=0.26)
strip(s, 5.55, 1.15, "**Track:** false-alert ratio between groups, share of alerts with an explanation, and time to "
      "switch a model off.", color=ACCENT, size=17)
footer(s, "Author's recommendations, drawing on NIST (2023); Mansfield (2023); DWP (2025); ACLU (2024); Neupane et al. "
          "(2022); AI Act (2024), Art. 26; own labs M5, M9.", 8)
notes(s, """Here is the roadmap I would give a security operations center, built from the evidence in this deck. Step
one, own: list every model that flags people or traffic, from face recognition at a door to phishing and fraud scoring, and
name an executive owner for each, as GOVERN 2.3 asks. Step two, measure: before go-live and after each retrain, count false
alerts and misses by group on the organization's own data, as NIST's demographic study advises, with a significance test
as NPL did; evaluate robustness with the strongest attack available, since my Module 9 lab showed FGSM results can hide a
collapse under PGD; and keep a real-world holdout set, because my Module 5 model that was perfect on synthetic data caught
none of the real phishing. Step three, guard: set alert thresholds at the point where group differences disappear, as NPL
recommends 0.6 or above; send blinded referrals to reviewers, as the DWP does; and never act on an AI lead without
independent evidence, as Detroit now requires. Step four, explain: attach SHAP explanations to escalated alerts, offline
if real-time is too slow, keep a decision form for each consequential action, and keep logs for at least six months,
which the EU AI Act requires of high-risk deployers. Step five, monitor: publish fairness results every year, give
affected people a route to appeal, and keep the ability to switch a model off, MANAGE 2.4 and 4.1. To track progress I
would use three measures: the ratio of false-alert rates between the best- and worst-served groups, the share of alerts
that carry an explanation, and the time it takes to take a model out of service.""")

# ---- slide 9: reflection ---------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Reflection: who pays for a model's errors", "Self-reflection")
MODS = [("M5", "Phishing on synthetic data"), ("M9", "FGSM vs PGD"), ("M10", "Federated learning"),
        ("M11", "Differential privacy"), ("M12", "Bias and governance")]
mw = (SW - 2 * MARGIN - 4 * 0.18) / 5
for i, (m, d_) in enumerate(MODS):
    x = MARGIN + i * (mw + 0.18)
    c_ = TEAL if m == "M12" else ACCENT
    rect(s, x, 1.75, mw, 1.2, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, x, 1.75, mw, 0.08, c_)
    text(s, x + 0.2, 1.92, mw - 0.3, 0.4, m, size=19, color=c_, bold=True, after=0)
    text(s, x + 0.2, 2.38, mw - 0.3, 0.5, d_, size=15, color=INK, after=0, spacing=1.0)
bullets(s, MARGIN, 3.25, 12.1, 3.5, [
    "**M5 and M9:** a score means little until tested on real data and the strongest attack.",
    "**M11 and this module:** averages hide who pays; I now ask which group absorbs the errors.",
    "**Changed view:** fairness is partly an operational setting, like a threshold, not only a model property.",
    "**Aspiration:** AI security and safety work where each detector ships with group error rates, an explanation "
    "and a named owner.",
], size=21, after=16)
footer(s, "AAI6680 AI for Cybersecurity: course labs and decks, Modules 5–12; Mansfield (2023).", 9)
notes(s, """Looking back over the course, the labs taught me the same lesson from different directions. In Module 5 my
phishing models were perfect on synthetic data and caught none of the real phishing. In Module 9 an adversarially trained
model looked robust until I used a stronger attack. In Modules 10 and 11, federated learning and differential privacy each
cost some accuracy, and in Module 11 the overall loss was small while recall and precision for the high-earner
class fell further. This module added
the human side: in the NPL study the same system was equitable at one threshold and not at another, so fairness is partly a
setting that an operator chooses, not only a property of the trained model. That changed how I think about my own work: I
now ask who absorbs a model's mistakes before I ask how accurate it is. My aspiration is to work in AI security and AI
safety, building detectors that ship with error rates broken down by group, an explanation for each alert, and a named
owner who can switch them off. The NIST AI RMF and the EU AI Act give me the vocabulary to make that case to an
organization.""")

# ---- slide 10: references ---------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "References", "APA 7th edition")
REFS = [
    "American Civil Liberties Union. (2024). *Summary of Detroit facial recognition settlement agreement (Williams v. City of Detroit)*. https://assets.aclu.org/live/uploads/2024/06/williams_settlement_one-pager_june_24-1.pdf",
    "Artificial Intelligence Act, Regulation (EU) 2024/1689. (2024). *Official Journal of the European Union*, OJ L, 2024/1689. http://data.europa.eu/eli/reg/2024/1689/oj",
    "Department for Work and Pensions. (2025, July 17). *Universal Credit Advances model: Fairness assessment*. GOV.UK. https://www.gov.uk/government/publications/fairness-assessment-including-statistical-analysis-of-the-universal-credit-advances-machine-learning-model-1-april-2024-to-31-march-2025",
    "Duffer, S., Singh, A., & Hallinan, P. (2024, November 25). *AWS achieves ISO/IEC 42001:2023 Artificial Intelligence Management System accredited certification*. AWS Machine Learning Blog. https://aws.amazon.com/blogs/machine-learning/aws-achieves-iso-iec-420012023-artificial-intelligence-management-system-accredited-certification/",
    "Grother, P., Ngan, M., & Hanaoka, K. (2019). *Face recognition vendor test (FRVT) part 3: Demographic effects* (NISTIR 8280). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.IR.8280",
    "Mansfield, T. (2023). *Facial recognition technology in law enforcement equitability study: Final report* (NPL Report MS 43). National Physical Laboratory. https://science.police.uk/site/assets/files/3396/frt-equitability-study_mar2023.pdf",
    "National Institute of Standards and Technology. (2023). *Artificial intelligence risk management framework (AI RMF 1.0)* (NIST AI 100-1). https://doi.org/10.6028/NIST.AI.100-1",
    "Neupane, S., Ables, J., Anderson, W., Mittal, S., Rahimi, S., Banicescu, I., & Seale, M. (2022). *Explainable intrusion detection systems (X-IDS): A survey of current methods, challenges, and opportunities* (arXiv:2207.06236). arXiv. https://doi.org/10.48550/arXiv.2207.06236",
]
box = text(s, MARGIN, 1.5, SW - 2 * MARGIN, 5.4, REFS, size=14, color=INK, after=6, spacing=1.0, kind="ref")
for p in box.text_frame.paragraphs:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.35))))
    pPr.set("indent", str(-Emu(Inches(0.35))))
footer(s, "Short forms in citations: ACLU, AI Act, DWP, NIST and NPL refer to the entries above.", 10)
notes(s, """These are the eight sources used in the deck, in APA 7th edition: two NIST publications, a National Physical
Laboratory evaluation for UK police, the EU AI Act, a UK government fairness assessment, the ACLU's summary of the Detroit
settlement, a survey of explainable intrusion detection, and the AWS announcement of its ISO/IEC 42001 certification.
Results from my Module 5, 9 and 11 labs are my own work and are labeled as such where they appear.""")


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
