"""Build the Module 13 AI digital forensics deck (16:9, ten slides) with python-pptx.

Usage:  uv run --no-project --quiet --with python-pptx python build_deck.py
Output: Bandari_Ruthvik_Nath_Module13_AI_Digital_Forensics.pptx

Every figure on the slides comes from a source in the reference list or from the author's own
course labs (Modules 5 and 9, labeled as such). The script prints a word count for slides 2-9
at the end: "prose" is every text box except footers, chart, diagram and matrix labels.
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
OUT = HERE / "Bandari_Ruthvik_Nath_Module13_AI_Digital_Forensics.pptx"
DATE = "December 11, 2026"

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
text(s, MARGIN, 1.65, 12.0, 1.7, ["AI in Digital Forensics:", "Tools, Evidence and Scale"],
     size=42, color=WHITE, bold=True, spacing=1.0, after=0)
text(s, MARGIN, 3.45, 12.0, 1.0, "A digital forensics consultant's view of how AI is changing cybercrime "
     "investigations, and what still holds it back", size=21, color=SOFT, spacing=1.1)
text(s, MARGIN, 4.85, 12.0, 1.4, ["Ruthvik Nath Bandari",
                                    "AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD", DATE],
     size=16, color=SOFT, after=4)
notes(s, """In this deck I take the role of a digital forensics consultant asked a practical question: where is AI
actually helping cybercrime investigators, and where does it create new risk? The first half, Step 1, looks at
techniques with measured results: a neural network that identifies file fragments for data recovery, a large language
model that triages malware at VirusTotal, and an academic test of ChatGPT on forensic timelines. It ends with the speed
and accuracy evidence and the problems teams hit when they adopt these tools. The second half, Step 2, covers a court
ruling that excluded AI-enhanced video, the proposed federal evidence rule for AI output, how investigators cope with
volume, using EncroChat as the large case, and the skills an AI-enhanced team needs. Slide 8 is my capability
assessment matrix, and I close with a short reflection. Results from my own course labs are labeled as mine.""")

# ---- slide 2: AI tools and techniques --------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "AI works best on narrow forensic tasks with a ground truth", "Step 1 · AI-powered tools and techniques")
end_a = hbars(s, MARGIN, 1.75, 6.0, "File-fragment typing accuracy · 75 file types", [
    ("FiFTy (CNN)", 77.5, "77.5%", ACCENT),
    ("Sceadan (prior best)", 69.0, "69%", GREY),
], lab_w=2.3, bar_h=0.5)
end_b = hbars(s, MARGIN, end_a + 0.25, 6.0, "Processing time per gigabyte (shorter is better)", [
    ("FiFTy (CNN)", 38 / 540 * 100, "≈38 s", ACCENT),
    ("Sceadan (prior best)", 100, "9 min", GREY),
], lab_w=2.3, bar_h=0.5)
text(s, MARGIN, end_b + 0.15, 6.0, 0.9, "Mittal et al.: a compact 1-D convolutional network reads raw 4,096-byte "
     "blocks, with no hand-built features. Research result, open-source tool.", size=14, color=MUTED, after=0,
     spacing=1.05, kind="label")
rx = 7.0
TOOLS2 = [
    (TEAL, "Data recovery · CNN", "Names the file type of raw disk or memory blocks so carvers can rebuild deleted "
     "files.", "RESEARCH"),
    (ACCENT, "Malware · LLM reasoning", "VirusTotal Code Insight (Gemini) summarizes every new binary for an analyst.", "IN PRODUCTION"),
    (GOLD, "Logs · LLM timeline analysis", "ChatGPT-4o searched, flagged and summarized Plaso timeline events.", "RESEARCH"),
]
for i, (c_, lab_, body, tag) in enumerate(TOOLS2):
    row_note(s, rx, 1.75 + i * 1.5, SW - MARGIN - rx, 1.36, c_, lab_, body, tag)
strip(s, 6.3, 0.55, "**Most effective:** tightly scoped models; LLMs only when tools or rules constrain them.",
      color=TEAL, size=16)
footer(s, "Sources: Mittal et al. (2021, abstract); Quintero et al. (2025); Studiawan et al. (2025, pp. 7–9).", 2)
notes(s, """Which AI techniques are most effective for digital forensics? The evidence points to models with a narrow
job and a clear right answer. The chart shows FiFTy, from Mittal, Korus and Memon. Data carving recovers deleted files
from raw disk or memory, and the first step is to say what type of file each block belongs to. FiFTy is a compact
one-dimensional convolutional network that reads raw byte blocks directly, with no hand-crafted features. On a dataset of
75 file types with 4,096-byte blocks it averaged 77.5 percent accuracy at about 38 seconds per gigabyte, against 69
percent and 9 minutes per gigabyte for Sceadan, the previous state of the art, measured in the same conditions. That is
both more accurate and more than ten times faster. The second technique is large language model reasoning over code.
VirusTotal's Code Insight uses Gemini to read a pruned version of each new binary and write a short analyst summary,
and it runs in production. The third is language models over logs: Studiawan, Breitinger and Scanlon tested ChatGPT-4o
on a Plaso timeline from a Windows 11 test machine, asking it to search for terms, flag rule-based anomalies and summarize
low-level events into high-level ones. Across all three, the pattern is that a model does well when its task is narrow
and someone can check its answer, and language models do well only when given tools or rules, as the next slide
shows.""")

# ---- slide 3: malware, attribution, NLP on logs -----------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "LLMs triage binaries and logs, but only with guidance", "Step 1 · Malware analysis, attribution and NLP")
text(s, MARGIN, 1.75, 6.0, 0.3, "VIRUSTOTAL CODE INSIGHT · 9,981 NEW APPLE BINARIES, OCT 18, 2025", size=12,
     color=ACCENT, bold=True, after=0, kind="label")
sw3 = (6.0 - 0.25) / 2
stat(s, MARGIN, 2.15, sw3, "164 vs 67", "judged malicious by the LLM vs by 70+ engines", color=ACCENT, h=1.5)
stat(s, MARGIN + sw3 + 0.25, 2.15, sw3, "30", "engine false positives it exposed, later fixed", color=TEAL, h=1.5)
bullets(s, MARGIN, 3.9, 6.0, 2.4, [
    "**Gain:** nearly 100 files the engines missed, many suspicious.",
    "**Limit:** files are judged alone; a benign Hopper tool got flagged.",
    "**Attribution:** it explains intent; linking to an actor stays human work.",
], size=16, after=9)
rx = 7.0
end3 = hbars(s, rx, 1.75, SW - MARGIN - rx, "ChatGPT-4o on a forensic timeline · mean score", [
    ("Rule anomalies, unaided", 12.7, "0.127", GREY),
    ("Rule anomalies, keywords given", 98.4, "0.984", ACCENT),
    ("Event summary, unaided", 13.4, "0.134", GREY),
    ("Event summary, parser given", 100, "1.000", TEAL),
], lab_w=2.75, bar_h=0.5, gap=0.12)
text(s, rx, end3 + 0.1, SW - MARGIN - rx, 0.6, "Mean of BLEU and ROUGE overlap with ground truth (0 to 1); word "
     "overlap, not meaning.", size=13, color=MUTED, after=0, spacing=1.05, kind="label")
text(s, rx, end3 + 0.8, SW - MARGIN - rx, 1.2, "**NLP lesson:** with a keyword list or parser it matched the "
     "ground truth; unaided, it chose its own keywords.", size=16, color=INK, after=0, spacing=1.08)
footer(s, "Sources: Quintero et al. (2025); Studiawan et al. (2025, pp. 8–9, Table 1).", 3)
notes(s, """Malware analysis first. On October 18, 2025, VirusTotal ran its Code Insight pipeline on 9,981 Mac and iOS
binaries seen for the first time that day, using only the raw file: no metadata, no crowdsourced intelligence and no
earlier antivirus verdicts. Binary Ninja's intermediate language is used to pull out entry points, imports, exports,
strings and selected functions, so one Gemini call can summarize each file. Code Insight judged 164 files malicious; more
than 70 traditional engines together flagged 67. Manual review confirmed that 30 of the engine detections were
Microsoft false positives, which Microsoft fixed on October 31, and the model surfaced nearly 100 suspicious files the
engines had missed, from keygens to adware. The authors are candid about limits: because each binary is analyzed in
isolation, a component of the Hopper decompiler was described accurately but flagged even though it was benign in
context. On attribution, the source describes intent and behavior, not threat-actor attribution, and I found no measured
AI attribution result I could verify, so I treat attribution as analyst work that AI summaries feed. Now language models
on logs. Studiawan and colleagues scored ChatGPT-4o against ground truth with BLEU and ROUGE. For rule-based anomaly
detection, the mean score was 0.127 without help and 0.984 when given the keyword list. For summarizing a single
high-level event it was 0.134 without help and 1.000 when given the dftpl parser library. Unaided, the model chose its
own keywords, such as delete and wipe. The authors note these metrics count matching words, so a differently worded
answer may still be forensically right.""")

# ---- slide 4: speed, accuracy, challenges -------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Faster first passes, but accuracy depends on context", "Step 1 · Speed, accuracy and implementation challenges")
cw4 = (SW - 2 * MARGIN - 0.3) / 2
COLS4 = [
    (TEAL, "How AI improves speed and accuracy", [
        "**Speed:** FiFTy needs about 38 s/GB; the prior tool needed 9 min/GB.",
        "**Coverage:** under 1% of new files got manual reversing; Code Insight targets all.",
        "**Accuracy:** a keyword list lifted the anomaly score from 0.127 to 0.984.",
    ]),
    (RED, "Challenges forensic teams face", [
        "**Context limits:** only about 2,000 timeline lines fit.",
        "**Inconsistency:** repeated prompts sometimes dropped columns.",
        "**Data fit:** NIST warns AI output may not suit the case data.",
        "**Error rates:** errors are mostly systematic, so one rate misleads.",
    ]),
]
for k, (c_, ttl, items) in enumerate(COLS4):
    x = MARGIN + k * (cw4 + 0.3)
    rect(s, x, 1.75, cw4, 3.75, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(s, x, 1.75, cw4, 0.08, c_)
    text(s, x + 0.25, 1.98, cw4 - 0.5, 0.3, ttl.upper(), size=12, color=c_, bold=True, after=0)
    bullets(s, x + 0.25, 2.4, cw4 - 0.45, 3.0, items, size=16, after=9, marker_color=c_)
strip(s, 5.7, 1.0, "**Own lab (M5):** PR-AUC 1.000 on synthetic mail, yet 0.0% of 1,000 real phishing emails caught. "
      "Test on case-like data.", color=ACCENT, size=16)
footer(s, "Sources: Mittal et al. (2021, abstract); Quintero et al. (2025); Studiawan et al. (2025, pp. 7–9); Lyle et "
          "al. (2022, pp. 4, 39); author's Module 5 lab (own result).", 4)
notes(s, """How is AI improving the speed and accuracy of investigations? Speed comes from automating first passes that
people cannot do at volume. FiFTy processed data at about 38 seconds per gigabyte where the previous best tool needed 9
minutes. VirusTotal says that even in large operations fewer than 1 percent of new files ever got in-depth reverse
engineering, because manual reversing does not scale; Code Insight's goal is a junior-analyst-level reading of every
file. Accuracy improves when the model is given context: the timeline anomaly score went from 0.127 to 0.984 once the
keyword list was supplied. What challenges do forensic teams face? First, context limits: the full Plaso timeline was
too large for ChatGPT, so the researchers gave it about 2,000 lines. Second, inconsistency: without extra knowledge the
model sometimes returned only the message column, and pressing refresh produced the correct output. Third, data fit:
NIST's scientific foundation review says AI tools are powerful but not perfect, that outputs depend on the training data
and may not be relevant to the data at hand, and that results should be verified. Fourth, error rates: the same review
says digital processes tend to have systematic rather than random errors, so error mitigation analysis is more useful
than a single error rate, and error rates must be read in context. My own Module 5 lab is a small version of the data
fit problem: on held-out synthetic phishing all my classifiers were perfect by PR-AUC, yet when I scored 1,000 real
phishing emails the ensemble flagged none of them (0.0 percent), since real messages looked nothing like the training set.""")

# ---- slide 5: legal admissibility -----------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Courts ask whether the AI method is accepted and repeatable", "Step 2 · Legal admissibility of AI evidence")
cw5 = (SW - 2 * MARGIN - 0.3) / 2
rect(s, MARGIN, 1.75, cw5, 4.3, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
rect(s, MARGIN, 1.75, cw5, 0.08, RED)
text(s, MARGIN + 0.25, 1.98, cw5 - 0.5, 0.3, "STATE V. PULOKA · KING COUNTY, WASH. · MARCH 2024", size=12, color=RED,
     bold=True, after=0)
bullets(s, MARGIN + 0.25, 2.4, cw5 - 0.45, 3.6, [
    "**Offer:** the defense upscaled a 10-second iPhone video with Topaz Labs AI.",
    "**Finding:** about 16 times the original pixels, with false detail added.",
    "**Ruling:** excluded; not peer-reviewed, reproducible or accepted by forensic video analysts (Frye, ER 403).",
], size=16, after=9, marker_color=RED)
rx = MARGIN + cw5 + 0.3
rect(s, rx, 1.75, cw5, 4.3, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
rect(s, rx, 1.75, cw5, 0.08, ACCENT)
text(s, rx + 0.25, 1.98, cw5 - 0.5, 0.3, "PROPOSED FEDERAL RULE OF EVIDENCE 707", size=12, color=ACCENT, bold=True,
     after=0)
text(s, rx + 0.25, 2.4, cw5 - 0.45, 0.9, "Would apply Rule 702 reliability tests to AI output offered without an "
     "expert. Still under revision.", size=16, color=INK, after=0, spacing=1.08)
hbars(s, rx + 0.25, 3.4, cw5 - 0.45, "59 public comments by Feb 16, 2026", [
    ("Opposed", 27 / 30 * 100, "27", RED),
    ("Support, with revisions", 27 / 30 * 100, "27", GOLD),
    ("Unqualified support", 3 / 30 * 100, "3", TEAL),
], lab_w=2.35, bar_h=0.4, gap=0.06)
text(s, rx + 0.25, 5.32, cw5 - 0.45, 0.65, "May 2026: approval deferred; the revised draft adds a notice requirement.",
     size=14, color=MUTED, after=0, spacing=1.05, kind="label")
strip(s, 6.2, 0.6, "**Legal challenges:** opaque models, no general acceptance, unsettled federal rules. "
      "**NIST:** test or peer-review every technique.", color=ACCENT, size=15)
footer(s, "Sources: State v. Puloka (2024, pp. 2–6); Advisory Committee on Evidence Rules (2026, pp. 25–28); "
          "Lyle et al. (2022, p. 3).", 5)
notes(s, """What legal challenges arise? The clearest case is State v. Puloka, a criminal prosecution in King County,
Washington. The defense wanted to show an AI-enhanced version of a roughly 10-second iPhone video, processed with Topaz
Labs AI by a videographer who said candidly that he was not a forensic video technician. The State's certified forensic
video analyst testified that the tool added about sixteen times the original number of pixels, created false image
detail, and removed information that was in the original. The court held that AI video enhancement is a novel technique,
that the relevant community is forensic video analysts, and that the tool had not been peer-reviewed, was not
reproducible by that community and was not generally accepted, so it failed Frye. It also found the video did not show
with integrity what happened but used opaque methods to show what the model thinks should be shown, and that admitting
it risked a time-consuming trial within a trial, under ER 403. The findings were signed on March 29, 2024. At the
federal level, the Advisory Committee on Evidence Rules published proposed Rule 707, which would apply the Rule 702
reliability requirements to AI-generated evidence offered without an expert. The comment period closed on February 16,
2026, with 59 written comments: 3 in unqualified support, 27 supporting it with revisions and 27 opposed. Critics
called the term machine-generated evidence too broad and the rule premature. In May 2026 the committee chose not to give
final approval, favored a revised version that adds a notice requirement, and moved the discussion to its fall 2026
meeting alongside a draft deepfake rule. NIST's review gives the scientific baseline: every digital forensic technique
should undergo peer review, formal testing or error rate analysis.""")

# ---- slide 6: scalability and EncroChat ----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "At this volume, AI makes the first pass and people decide", "Step 2 · Scalability and a major investigation")
text(s, MARGIN, 1.75, 6.0, 0.3, "ENCROCHAT · FRANCE AND THE NETHERLANDS, FIRST REVIEW JUNE 2023", size=12, color=ACCENT,
     bold=True, after=0, kind="label")
sw6 = (6.0 - 0.25) / 2
STATS6 = [("115M+", "conversations intercepted and analyzed", ACCENT),
          ("60,000+", "estimated users", GOLD),
          ("≈700", "Europol intelligence packages", TEAL),
          ("6,558", "arrests, 197 high-value targets", RED)]
for i, (v, lab_, c_) in enumerate(STATS6):
    stat(s, MARGIN + (i % 2) * (sw6 + 0.25), 2.15 + (i // 2) * 1.65, sw6, v, lab_, color=c_, h=1.5)
text(s, MARGIN, 5.5, 6.0, 0.7, "The release names no AI tools; the numbers show the load any method must handle.",
     size=14, color=MUTED, after=0, spacing=1.05, kind="label")
rx = 7.0
text(s, rx, 1.75, SW - MARGIN - rx, 0.3, "HOW ORGANIZATIONS SCALE", size=12, color=ACCENT, bold=True, after=0)
bullets(s, rx, 2.15, SW - MARGIN - rx, 4.2, [
    "**Shrink the input:** VirusTotal prunes each binary to fit one LLM call; 2M+ files arrive daily.",
    "**Chunk the evidence:** researchers fed ChatGPT 2,000-line timeline slices.",
    "**Validate once, share:** NIST: one validation per tool version can serve every lab.",
    "**Pool experts:** Europol's task force put many countries on one dataset.",
], size=16, after=10)
footer(s, "Sources: Eurojust (2023); Quintero et al. (2025); Studiawan et al. (2025, p. 7); Lyle et al. (2022, "
          "pp. 4, 42).", 6)
notes(s, """Scale is where AI earns its place. EncroChat was an encrypted phone network used by organized crime. Investigators
placed a technical device that got past the encryption, and in the three years after, investigators
intercepted, shared and analyzed more than 115 million criminal conversations from an estimated 60,000 users. A
dedicated Europol team analyzed over 115 million messages, cross-checked them against Europol's systems, and produced
close to 700 actionable intelligence packages. By June 2023 the results were 6,558 arrests, including 197 high-value
targets, and 7,134 years of prison sentences. I want to be precise here: the Eurojust release does not say which tools
or whether AI was used, so I use EncroChat to show the volume problem, not as proof of AI success. How are organizations
scaling AI forensics for large investigations? Four ways in my sources. Shrink the input: VirusTotal receives more than
two million samples a day, so it prunes each binary to the most informative parts and analyzes it in a single model
call. Chunk the evidence: the timeline study split its data into about 2,000-line slices because of token limits. Share
validation: NIST notes that validation of a given tool version can be done once and shared, and does not need to be
repeated in every lab, though it also says testing every combination of tools, environments and evidence is not
feasible. Pool expertise: Europol's operational task force, OTF EMMA, brought investigators from Europol, member states
and other countries together on the EncroChat data.""")

# ---- slide 7: skills and training ----------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Examiners must be able to check the AI, not just run it", "Step 2 · Skills and training requirements")
SK = [
    (NAVY, "Forensic core", "Spot tampering", "NIST: finding deliberate changes relies on examiner skill."),
    (ACCENT, "Model evaluation", "Distrust one score", "My labs: M5 failed on real mail; M9's 86.3% fell to 10.8% "
     "under PGD."),
    (TEAL, "Model control", "Constrain the AI", "Human checkpoints, token limits, a narrow decision space "
     "(SANS FOR508)."),
    (RED, "Court readiness", "Defend the method", "Puloka's enhancer had no forensic training; the court relied "
     "on a certified analyst."),
]
w7 = (SW - 2 * MARGIN - 3 * 0.22) / 4
for i, (c_, lab_, ttl, body) in enumerate(SK):
    card(s, MARGIN + i * (w7 + 0.22), 1.75, w7, 3.1, c_, lab_, ttl, body, size=16)
strip(s, 5.15, 1.05, "**Training path:** SANS FOR508 now covers AI for incident response with human review; analysts "
      "must also read LLM-written code.", color=TEAL, size=16)
footer(s, "Sources: Lyle et al. (2022, pp. 3–4); SANS Institute (n.d.); State v. Puloka (2024, pp. 2–3); Studiawan et al. "
          "(2025, p. 9); author's Module 5 and 9 labs (own results).", 7)
notes(s, """What skills and training do forensic professionals need? I group them in four. First, the forensic core does
not go away. NIST's review says that when someone has changed digital evidence to mislead an examiner, detecting it
relies on the examiner's skill, and that examiners must keep up with changes in technology or risk misreading artifacts.
Second, model evaluation. Investigators need to read accuracy figures critically. My Module 5 lab showed a perfect
synthetic score hiding total failure on real phishing, and in my Module 9 lab an adversarially trained model held 86.3
percent accuracy against the attack it was trained on, FGSM, but only 10.8 percent against the stronger PGD attack at the
same budget. Third, model control. SANS updated FOR508, its advanced incident response, threat hunting and digital
forensics course, to include AI-assisted processing. Its AI section covers data privacy, human-in-the-loop checkpoints,
constraining the AI's decision space to improve accuracy, context window and token limits, and the growing burden on
the human examiner, and the capstone covers more than thirty systems. The timeline study adds a practical skill: ChatGPT
answered by writing Python, so experienced investigators can validate the code and with it the answer. Fourth, court
readiness. In Puloka, the person who enhanced the video was a filmmaker with no forensic training, while the court found
the State's certified forensic video analyst credible. Whoever uses an AI tool must be able to explain and defend its
method.""")

# ---- slide 8: capability assessment matrix ------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "AI Forensics Capability Assessment Matrix", "Author's assessment · six capabilities, five criteria")
CRIT = ["Maturity", "Accuracy evidence", "Explainability / admissibility", "Scalability", "Skill demand",
        "Recommendation"]
GOOD, MIX, BAD, NA = R_LOW, R_MED, R_CRIT, LIGHT
CAPS = [
    ("File-fragment typing", "CNN (FiFTy)", [
        ("Moderate", "peer-reviewed, open source", MIX), ("Moderate", "77.5% over 75 types", MIX),
        ("Good", "type checkable on rebuilt file", GOOD), ("Strong", "≈38 s per GB", GOOD),
        ("Low", "standard carving workflow", GOOD), "Adopt for carving triage"]),
    ("Malware triage", "LLM (Code Insight)", [
        ("Strong", "in production", GOOD), ("Partial", "no precision or recall given", MIX),
        ("Partial", "readable summary, closed model", MIX), ("Strong", "one call per file", GOOD),
        ("High", "reverser confirms verdicts", BAD), "Triage only; confirm by hand"]),
    ("Timeline analysis, guided", "LLM + rules or parser", [
        ("Low", "research prototype", BAD), ("Mixed", "0.775 to 1.000; event order slipped", MIX),
        ("Partial", "generated code reviewable", MIX), ("Weak", "≈2,000 lines per run", BAD),
        ("High", "write rules, review code", BAD), "Pilot on closed cases"]),
    ("Timeline analysis, unaided", "LLM alone", [
        ("Low", "research prototype", BAD), ("Weak", "0.106 to 0.134", BAD),
        ("Weak", "inconsistent output", BAD), ("Weak", "token limits", BAD),
        ("High", "every claim rechecked", BAD), "Not for findings"]),
    ("Video enhancement", "Generative upscaling", [
        ("Moderate", "commercial, ~3 years", MIX), ("Weak", "adds false detail", BAD),
        ("Weak", "excluded in Puloka", BAD), ("Not rated", "no data in sources", NA),
        ("High", "must defend in court", BAD), "Keep out of evidence"]),
    ("Rule-based search", "non-AI baseline", [
        ("Strong", "long-standing practice", GOOD), ("Partial", "may miss formats (NIST)", MIX),
        ("Strong", "each match traceable", GOOD), ("Strong", "simple to parallelize", GOOD),
        ("Moderate", "rule writing", MIX), "Keep as the check on AI"]),
]
lw8, cg = 2.35, 0.05
cw8 = (SW - 2 * MARGIN - lw8 - 6 * cg) / 6
y0, hh, rh = 1.5, 0.55, 0.64
for j, name in enumerate(CRIT):
    x = MARGIN + lw8 + cg + j * (cw8 + cg)
    rect(s, x, y0, cw8, hh, TEAL if j == 5 else NAVY)
    text(s, x + 0.05, y0, cw8 - 0.1, hh, name, size=13, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, after=0, spacing=1.0, kind="label")
text(s, MARGIN, y0, lw8, hh, ["Green favorable, amber mixed,", "red unfavorable, grey not rated"], size=11,
     color=MUTED, after=0, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, kind="label")
for i, (lab_, sub, cells) in enumerate(CAPS):
    y = y0 + hh + cg + i * (rh + cg)
    rect(s, MARGIN, y, lw8, rh, ACCENT)
    text(s, MARGIN + 0.12, y, lw8 - 0.2, rh, [f"**{lab_}**", sub], size=13, color=WHITE, anchor=MSO_ANCHOR.MIDDLE,
         after=0, spacing=1.0, kind="label")
    for j, cell in enumerate(cells):
        x = MARGIN + lw8 + cg + j * (cw8 + cg)
        if j == 5:
            rect(s, x, y, cw8, rh, WHITE, outline=TEAL)
            text(s, x + 0.1, y, cw8 - 0.16, rh, f"**{cell}**", size=12, color=TEAL, anchor=MSO_ANCHOR.MIDDLE,
                 after=0, spacing=1.0, kind="matrix")
            continue
        rating, ev, fill = cell
        rect(s, x, y, cw8, rh, fill)
        text(s, x + 0.1, y, cw8 - 0.16, rh, [f"**{rating}**", ev], size=11, color=INK, anchor=MSO_ANCHOR.MIDDLE,
             after=0, spacing=1.0, kind="matrix")
yi = y0 + hh + cg + len(CAPS) * (rh + cg) + 0.08
strip(s, yi, 0.52, "**Practical insight:** scale with AI triage, but base every reported finding on a method a "
      "court can test.", color=TEAL, size=15)
footer(s, "Ratings: author's assessment of slides 2–7. Sources: Mittal et al. (2021); Quintero et al. (2025); Studiawan "
          "et al. (2025); State v. Puloka (2024); Lyle et al. (2022, p. 4).", 8)
notes(s, """This is my capability assessment matrix. It rates six capabilities, five using AI and one non-AI baseline,
against five criteria. Maturity is how far the capability is from research to routine use. Accuracy evidence is what
measured results exist. Explainability and admissibility asks whether an examiner could explain the result and defend it
under Frye or Rule 702 style tests. Scalability is how it copes with volume, and skill demand is how much expertise it
takes to use safely. File-fragment typing with FiFTy is peer-reviewed and open source with 77.5 percent accuracy, and its
output can be checked once a file is rebuilt, so I recommend it for carving triage. Malware triage with Code Insight is
in production and scales to every file, but the post reports no precision or recall, and the model is closed, so it is a
triage tool whose verdicts a reverse engineer confirms. Guided timeline analysis scored between 0.775 and 1.000 on one
research test set, the low end because multi-event summaries came out of order, and it handles only about 2,000 lines at a time and needs someone to write rules and review generated code, so I
would pilot it on closed cases. Unaided timeline analysis scored 0.106 to 0.134 and gave inconsistent output, so it
should not produce findings. AI video enhancement was excluded in Puloka because it added detail that was not in the
original; I did not rate its scalability because my sources give no data. Rule-based search is the baseline: every match
is traceable, though NIST notes search tools can miss data they are not built to read. My Module 13 lab, still in
progress, uses this kind of rule-based detection on Apache logs. The practical insight is to use AI to decide where to
look, and to report findings only from methods a court can test.""")

# ---- slide 9: reflection ---------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Reflection: evidence has to survive a skeptic", "Self-reflection")
MODS = [("M5", "Synthetic vs real phishing"), ("M9", "FGSM vs PGD"), ("M12", "Governance and bias"),
        ("M13", "AI forensics")]
mw = (SW - 2 * MARGIN - 3 * 0.18) / 4
for i, (m, d_) in enumerate(MODS):
    x = MARGIN + i * (mw + 0.18)
    c_ = TEAL if m == "M13" else ACCENT
    rect(s, x, 1.75, mw, 1.15, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, x, 1.75, mw, 0.08, c_)
    text(s, x + 0.2, 1.92, mw - 0.3, 0.4, m, size=19, color=c_, bold=True, after=0)
    text(s, x + 0.2, 2.38, mw - 0.3, 0.45, d_, size=15, color=INK, after=0, spacing=1.0)
bullets(s, MARGIN, 3.3, 12.1, 3.5, [
    "**New lens:** a forensic result must convince an opposing expert, not just me.",
    "**Course link:** my labs already showed scores collapsing under harder tests.",
    "**Changed view:** Puloka showed that a polished AI output can be worse evidence than the raw file.",
    "**Aspiration:** AI security and safety work: detectors whose outputs I can explain, test and defend.",
], size=22, after=20)
footer(s, "AAI6680 AI for Cybersecurity: course labs and decks, Modules 5–13; State v. Puloka (2024).", 9)
notes(s, """This module changed the question I ask of my own work. In earlier labs the audience was me and a grader;
in forensics the audience is an opposing expert and a judge. My Module 5 phishing model and my Module 9 robust model
both looked strong until I tested them on harder data or a stronger attack, which is exactly the kind of challenge a
defense expert would raise. Puloka made the point vivid: the enhanced video looked clearer, but the court found that
clarity was invented, and the plain source video was the better evidence. My Module 13 lab, which I am still finishing,
uses rule-based detection on Apache logs, and this module convinced me to keep that transparent baseline next to any
model I add. I want a career in AI security and AI safety, and this course has given me a working standard for
that: a detector should produce outputs I can explain, test against a ground truth and defend in front of a skeptic.""")

# ---- slide 10: references ---------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "References", "APA 7th edition")
REFS = [
    "Advisory Committee on Evidence Rules. (2026, October 15). *Advisory Committee on Evidence Rules agenda book*. Administrative Office of the U.S. Courts. https://www.uscourts.gov/sites/default/files/document/2026-10-evidence-rules-agenda-book.pdf",
    "Eurojust. (2023, June 27). *Dismantling encrypted criminal EncroChat communications leads to over 6 500 arrests and close to EUR 900 million seized* [Press release]. https://www.eurojust.europa.eu/news/dismantling-encrypted-criminal-encrochat-communications-6-500-arrests-900-eur-seized",
    "Lyle, J. R., Guttman, B., Butler, J. M., Sauerwein, K., Reed, C., & Lloyd, C. E. (2022). *Digital investigation techniques: A NIST scientific foundation review* (NIST IR 8354). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.IR.8354",
    "Mittal, G., Korus, P., & Memon, N. (2021). FiFTy: Large-scale file fragment type identification using convolutional neural networks. *IEEE Transactions on Information Forensics and Security, 16*, 28–41. https://doi.org/10.1109/TIFS.2020.3004266",
    "Quintero, B., Bennett, T., & Tarter, P. (2025, November 6). *Reversing at scale: AI-powered malware detection for Apple's binaries*. VirusTotal Blog. https://blog.virustotal.com/2025/11/reversing-at-scale-ai-powered-malware.html",
    "SANS Institute. (n.d.). *FOR508: Advanced incident response, threat hunting, and digital forensics*. Retrieved December 11, 2026, from https://www.sans.org/cyber-security-courses/advanced-incident-response-threat-hunting-training",
    "State v. Puloka, No. 21-1-04851-2 KNT (Wash. Super. Ct. King County Mar. 29, 2024) (findings of fact and conclusions of law re: Frye hearing). https://fingfx.thomsonreuters.com/gfx/legaldocs/zgvokxekavd/04192024ai_wash.pdf",
    "Studiawan, H., Breitinger, F., & Scanlon, M. (2025). *Towards a standardized methodology and dataset for evaluating LLM-based digital forensic timeline analysis* (arXiv:2505.03100). arXiv. https://doi.org/10.48550/arXiv.2505.03100",
]
box = text(s, MARGIN, 1.5, SW - 2 * MARGIN, 5.4, REFS, size=13, color=INK, after=6, spacing=1.0, kind="ref")
for p in box.text_frame.paragraphs:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.35))))
    pPr.set("indent", str(-Emu(Inches(0.35))))
footer(s, "Results labeled M5, M9 and M13 are the author's own course lab work, not external sources.", 10)
notes(s, """These are the eight sources behind the deck, in APA 7th edition: a NIST scientific foundation review, a
peer-reviewed journal article on file-fragment classification, a research paper on language models for timeline
analysis, VirusTotal's report on its production malware pipeline, the Washington court's findings in State v. Puloka, the
federal Advisory Committee on Evidence Rules agenda book that records the status of proposed Rule 707, Eurojust's
EncroChat results release, and the SANS FOR508 course description. Wherever a slide cites Module 5 or Module 9, the number
comes from my own lab report, and the slide says so.""")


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
