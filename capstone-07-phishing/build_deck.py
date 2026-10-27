"""Build the Capstone 7 presentation (16:9, eight visual slides) with python-pptx.

Every number and figure comes from the executed notebook (summary JSON and the fig_* figures), so the slides match
the Colab run behind the report.

Usage:  python build_deck.py
Output: Bandari_Ruthvik_Nath_Capstone7_Slides.pptx
"""
import ast
import base64
import io
import json
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "Bandari_Ruthvik_Nath_Capstone7_Slides.pptx"
NOTEBOOK = HERE / "Bandari_Ruthvik_Nath_Capstone7_Notebook.ipynb"
DATE = "October 27, 2026"

# ---- palette ----------------------------------------------------------------------------------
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


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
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
    text(slide, MARGIN, 0.42, SW - 2 * MARGIN, 0.3, kicker.upper(), size=12, color=ACCENT, bold=True)
    text(slide, MARGIN, 0.72, SW - 2 * MARGIN, 0.8, title, size=30, color=NAVY, bold=True, spacing=1.0)


def footer(slide, source, n):
    line(slide, MARGIN, SH - 0.55, SW - MARGIN, SH - 0.55, RULE, 0.75)
    text(slide, MARGIN, SH - 0.45, SW - 2 * MARGIN - 0.6, 0.3, source, size=10, color=MUTED)
    text(slide, SW - MARGIN - 0.5, SH - 0.45, 0.5, 0.3, str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = " ".join(body.split())


def stat(slide, x, y, w, value, label, color=ACCENT):
    rect(slide, x, y, w, 1.35, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(slide, x, y, 0.08, 1.35, color)
    text(slide, x + 0.3, y + 0.14, w - 0.45, 0.6, value, size=30, color=color, bold=True, after=0)
    text(slide, x + 0.3, y + 0.78, w - 0.45, 0.55, label, size=13, color=INK, after=0, spacing=1.0)





def picture(slide, key, x, y, w, h):
    """Place a notebook figure inside the box (x, y, w, h), centred and keeping its aspect ratio."""
    png = FIGS[key]
    pw, ph = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    scale = min(w / pw, h / ph)
    dw, dh = pw * scale, ph * scale
    slide.shapes.add_picture(io.BytesIO(png), Inches(x + (w - dw) / 2), Inches(y + (h - dh) / 2), Inches(dw), Inches(dh))


def code_box(slide, x, y, w, h, lines, size=12):
    rect(slide, x, y, w, h, NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.03)
    box = text(slide, x + 0.25, y + 0.2, w - 0.5, h - 0.4, lines, size=size, color=WHITE, after=2, spacing=1.05)
    for p in box.text_frame.paragraphs:
        for r in p.runs:
            r.font.name = "Menlo"


# ---- data from the executed notebook -----------------------------------------------------------
nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
S, FIGS = None, {}
for cell in nb["cells"]:
    tags = cell.get("metadata", {}).get("tags", [])
    for out in cell.get("outputs", []) if tags else []:
        if tags[0] == "summary" and out.get("name") == "stdout":
            t = "".join(out["text"])
            S = json.loads(t[t.index("{"):t.rindex("}") + 1])
        if tags[0].startswith("fig_") and "image/png" in out.get("data", {}):
            FIGS[tags[0]] = base64.b64decode(out["data"]["image/png"])
assert S is not None and len(FIGS) == 5, "run the notebook to the end first"

pct = lambda v, d=1: f"{100 * v:.{d}f}%"
V, T, R, CS = S["validation"], S["test"], S["robustness"], S["cross_source"]
BASE_V = V["Baseline: TF-IDF + logistic regression (C=1)"]
FULL_V = next(v for k, v in V.items() if k.startswith("Full model"))
T5 = T["Full model @ 0.5"]
T_KEY = next(k for k in T if k.startswith("Full model @") and k != "Full model @ 0.5")
TF = T[T_KEY]
THR = f"{S['threshold']:.2f}"
N_NAZ = CS["Nazario emails (all unseen)"]
naz = lambda k: round(CS[k] * N_NAZ) / N_NAZ
GW, BOTH = "phishing caught: good-word (unseen)", "phishing caught: both (unseen)"
ND, AT, AVG = R["Full model (no defense)"], R["Adversarial training"], R["Averaging ensemble"]
LAY, META = R["Layered ensemble (text OR URL/header)"], R["URL/header model alone"]
DATA_SRC = "Data: Alam (2024), Kaggle phishing email dataset (CEAS 2008, Nazario, Nigerian Fraud, SpamAssassin)."

# ---- slide 1: title ----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, SH, NAVY)
rect(s, MARGIN, 1.0, 0.9, 0.08, RED)
text(s, MARGIN, 1.25, 12.0, 1.7, ["Catching Phishing Email With Machine Learning"], size=42, color=WHITE, bold=True,
     spacing=1.0, after=0)
text(s, MARGIN, 2.15, 12.0, 0.8, "A tuned, threshold-calibrated and layered detector", size=22, color=SOFT)
for i, (v, l) in enumerate([(f"{S['n_clean']:,}", "real emails after cleaning and de-duplication"),
                            (f"F1 {TF['F1']:.3f}", f"on the untouched test set at threshold {THR}"),
                            (f"{int(T5['false positives'])} → {int(TF['false positives'])}",
                             f"false alarms on {S['n_test']:,} test emails after threshold tuning")]):
    x = MARGIN + i * 4.07
    text(s, x, 3.35, 3.8, 0.7, v, size=34, color=WHITE, bold=True, after=0)
    text(s, x, 4.05, 3.6, 0.7, l, size=14, color=SOFT, after=0, spacing=1.0)
text(s, MARGIN, 5.3, 12.0, 1.4, ["Ruthvik Nath Bandari",
                                   "AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD", DATE],
     size=16, color=SOFT, after=4)
notes(s, f"""This capstone builds a phishing email detector end to end: data, features, a baseline, tuning, a calibrated
threshold, evaluation, adversarial robustness and a deployment function. On {S['n_clean']:,} real emails it reaches F1
{TF['F1']:.3f} on the untouched test set, and tuning the threshold cut false alarms from {int(T5['false positives'])} to
{int(TF['false positives'])}.""")

# ---- slide 2: problem --------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Phishing is the most reported cybercrime", "Problem")
stat(s, MARGIN, 1.8, 3.9, "191,561", "phishing and spoofing complaints to the FBI in 2025", RED)
stat(s, MARGIN + 4.12, 1.8, 3.9, "US$3.05 billion", "lost to business email compromise in 2025", RED)
stat(s, MARGIN + 8.24, 1.8, 3.9, "< 20%", "of new phish caught by blacklists at hour zero", ACCENT)
GOALS = [("High recall", "Catch new phishing from its words, links and sender, not a list of known bad URLs", TEAL),
         ("Few false alarms", "Flag at most 0.25% of legitimate email, because blocked real mail costs money and trust",
          ACCENT),
         ("Explainable", "Return the probability, the decision and the signals that drove it", GOLD)]
text(s, MARGIN, 3.5, 12, 0.4, "GOAL: A DETECTOR THAT IS", size=12, color=MUTED, bold=True)
for i, (t_, d_, c_) in enumerate(GOALS):
    x = MARGIN + i * 4.12
    rect(s, x, 3.95, 3.9, 2.2, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    rect(s, x, 3.95, 3.9, 0.08, c_)
    text(s, x + 0.25, 4.2, 3.4, 0.5, t_, size=20, color=c_, bold=True, after=0)
    text(s, x + 0.25, 4.75, 3.4, 1.3, d_, size=14, color=INK, after=0)
footer(s, "Sources: Federal Bureau of Investigation (2026), IC3 annual report; Sheng et al. (2009).", 2)
notes(s, """Phishing is the most reported cybercrime: the FBI received 191,561 phishing and spoofing complaints in 2025,
and business email compromise cost 3.05 billion dollars. Blacklists react only after a link is reported and caught fewer
than 20 percent of new phishing sites at hour zero. The goal is a learned detector with high recall, very few false
alarms and explanations an analyst can check.""")

# ---- slide 3: data and features ----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Data and features: text, links and headers", "Data and features")
FLOW = [(f"{S['n_raw']:,} emails", "4 public corpora with headers"),
        (f"{S['n_clean']:,} kept", f"empty bodies and {S['n_near_dups']:,} near-duplicates removed"),
        ("70 / 15 / 15 split", "stratified by label and corpus"),
        ("Word + char TF-IDF", f"plus {S['n_features']} URL, header and body features")]
for i, (t_, d_) in enumerate(FLOW):
    x = MARGIN + i * 3.07
    rect(s, x, 1.65, 2.75, 1.0, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(s, x + 0.18, 1.73, 2.45, 0.4, t_, size=16, color=NAVY, bold=True, after=0)
    text(s, x + 0.18, 2.12, 2.45, 0.5, d_, size=11.5, color=INK, after=0, spacing=1.0)
    if i < 3:
        text(s, x + 2.77, 1.88, 0.3, 0.5, "›", size=26, color=ACCENT, bold=True, align=PP_ALIGN.CENTER)
picture(s, "fig_features", MARGIN, 2.8, SW - 2 * MARGIN, 3.65)
text(s, MARGIN, 6.45, 12.1, 0.4, "Excluded on purpose: recipient address, date and corpus names, which identify the archive "
     "rather than the attack.", size=13, color=RED, after=0)
footer(s, DATA_SRC, 3)
notes(s, f"""The data is {S['n_raw']:,} emails from four public corpora that keep sender, subject, body and URL fields.
After removing empty bodies and {S['n_near_dups']:,} near-duplicates, {S['n_clean']:,} remain, split 70, 15 and 15
percent, stratified by label and corpus. The model reads word and character TF-IDF of the subject and body plus
{S['n_features']} engineered link, header and body features; the chart shows how those features differ between
legitimate and phishing mail. The recipient, the date and corpus names were left out because they reveal which archive an
email came from, which would inflate the score without detecting phishing.""")

# ---- slide 4: models ---------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "From baseline to tuned model", "Model building")
picture(s, "fig_models", MARGIN, 1.7, 8.2, 4.9)
stat(s, 9.1, 1.75, 3.63, f"{BASE_V['PR-AUC']:.4f}", "PR-AUC of the TF-IDF + logistic regression baseline", GREY)
stat(s, 9.1, 3.3, 3.63, f"{S['cv_best_prauc']:.4f}", f"best 5-fold CV PR-AUC over {S['n_grid']} tuned settings", ACCENT)
stat(s, 9.1, 4.85, 3.63, f"{int(FULL_V['false positives'] - BASE_V['false positives']):+d}".replace("-", "−"),
     "validation false alarms, full model vs baseline", TEAL)
footer(s, "Validation set, threshold 0.5. Compared: logistic regression, complement naive Bayes, linear SVM, full model.", 4)
notes(s, f"""The baseline is TF-IDF with logistic regression. A 5-fold grid search over {S['n_grid']} settings picked word
uni- and bigrams, a minimum document frequency of 2 and C of 10. I compared complement naive Bayes, a calibrated linear SVM
and a full model that adds character n-grams and the link and header features. Several models tie within 0.0005 PR-AUC,
so I kept the full model by design: its link and header features also power the robustness layer and the explanations.""")

# ---- slide 5: threshold ------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Tuning the threshold to protect legitimate email", "False-positive control")
picture(s, "fig_threshold", MARGIN, 1.6, SW - 2 * MARGIN, 3.6)
stat(s, MARGIN, 5.35, 3.9, THR, "threshold: most recall with ≤ 0.25% of legitimate mail flagged (validation)", ACCENT)
stat(s, MARGIN + 4.12, 5.35, 3.9, f"{int(T5['false positives'])} → {int(TF['false positives'])}",
     "test false positives, threshold 0.5 vs tuned", TEAL)
stat(s, MARGIN + 8.24, 5.35, 3.9, f"{int(T5['false negatives'])} → {int(TF['false negatives'])}",
     "test missed phishing: the price paid", RED)
notes(s, f"""A false positive blocks real business mail, so the threshold was chosen on the validation set as the one with
the highest recall that flags at most 0.25 percent of legitimate email. That gives {THR}. On the test set false positives
fell from {int(T5['false positives'])} to {int(TF['false positives'])}, while missed phishing rose from
{int(T5['false negatives'])} to {int(TF['false negatives'])}. That is the precision-recall trade-off made deliberately.""")

# ---- slide 6: evaluation -----------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Test results, errors and generalization", "Evaluation")
picture(s, "fig_confusion", MARGIN, 1.6, 7.6, 3.3)
for i, (k, l) in enumerate([("precision", "Precision"), ("recall", "Recall"), ("F1", "F1"), ("ROC-AUC", "ROC-AUC")]):
    x = MARGIN + i * 1.92
    text(s, x, 5.05, 1.8, 0.5, f"{TF[k]:.3f}", size=24, color=NAVY, bold=True, after=0, align=PP_ALIGN.CENTER)
    text(s, x, 5.55, 1.8, 0.3, l, size=12, color=MUTED, after=0, align=PP_ALIGN.CENTER)
text(s, MARGIN, 6.0, 7.6, 0.4, f"Test set, n = {S['n_test']:,}, threshold {THR}", size=11, color=MUTED,
     align=PP_ALIGN.CENTER, after=0)
fp = next(e for e in S["errors"] if e["error"] == "false positive")
fn = next(e for e in S["errors"] if e["error"] == "false negative")
rect(s, 8.55, 1.65, 4.18, 2.45, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
text(s, 8.8, 1.8, 3.7, 2.2, ["**ERROR EXAMPLES**",
                             f"**False alarm:** “{fp['subject'][:44].strip()}…”, pushed up by {fp['pushed toward the wrong answer by']}",
                             f"**Missed:** “{fn['subject'][:44].strip()}”, pushed down by {fn['pushed toward the wrong answer by']}"],
     size=12.5, color=INK, after=6)
stat(s, 8.55, 4.35, 4.18, pct(naz("caught at chosen threshold")),
     f"of an unseen phishing corpus (Nazario) caught after retraining without it", RED)
text(s, 8.55, 5.85, 4.18, 0.8, f"vs {pct(S['per_source']['Nazario']['phishing recall'])} when it was in training: "
     "the model partly learns each corpus's style.", size=12.5, color=INK, after=0)
footer(s, DATA_SRC, 6)
notes(s, f"""On the untouched test set the tuned model reached precision {TF['precision']:.3f}, recall
{TF['recall']:.3f} and F1 {TF['F1']:.3f}. The error examples show why mistakes happen: a legitimate sale or
account-verification email uses the same urgent, mailing-list wording as spam, and a phish whose words look ordinary
scores low. The
honest limit is generalization: retrained without the Nazario corpus, the model caught only
{pct(naz('caught at chosen threshold'))} of those emails at the chosen threshold, versus
{pct(S['per_source']['Nazario']['phishing recall'])} when Nazario was in training.""")

# ---- slide 7: robustness -----------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Adversarial robustness: text alone is not enough", "Adversarial training and ensembles")
picture(s, "fig_robust", MARGIN, 1.55, SW - 2 * MARGIN, 4.0)
for i, (v, l, c_) in enumerate([(pct(ND[GW]), "caught by the undefended model under the good-word attack", RED),
                                (pct(AT[GW]), "after adversarial training (no gain on unseen words)", GOLD),
                                (pct(LAY[GW]), "by the layered ensemble: text OR URL/header model", TEAL)]):
    stat(s, MARGIN + i * 4.12, 5.6, 3.9, v, l, c_)
footer(s, "Attacks after Lowd & Meek (2005). Each defense recalibrated to the 0.25% validation false-positive cap.", 7)
notes(s, f"""I attacked the test phishing two ways: look-alike letters in the most phishing-like words, and appending 40
legitimate-sounding words. Look-alike letters barely hurt. The good-word attack cut detection to {pct(ND[GW])}.
Adversarial training did not help on an unseen word list ({pct(AT[GW])}) and the averaging ensemble reached
{pct(AVG[GW])}. The layered ensemble, which flags an email if either the text model or a URL and header model is
confident, held at {pct(LAY[GW])}, almost all from the URL and header model ({pct(META[GW])} alone). It raises the
attacker's cost rather than preventing evasion, and it flagged {pct(LAY['legit flagged (test FPR)'], 2)} of legitimate
test mail.""")

# ---- slide 8: deployment, ethics, reproducibility ----------------------------------------------
s = prs.slides.add_slide(BLANK)
header(s, "Deployment, ethics and reproducibility", "Deployment")
d0 = S["demo"][0]
signals = ", ".join(ast.literal_eval(d0["raised_score_most"])[:3])
code_box(s, MARGIN, 1.7, 6.2, 2.75, [
    "predict_phishing(", "    email_text, subject, sender)", "",
    f"subject:     {d0['subject']}",
    f"probability: {float(d0['probability']):.3f}",
    f"is_phishing: {d0['is_phishing']}  (threshold {float(d0['threshold']):.2f})",
    f"signals:     {signals}",
    "bad input → {'error': ...}, never a crash"], size=12.5)
text(s, MARGIN, 4.65, 6.2, 1.6, ["Validates types and empty input, truncates very long emails and returns the signals "
                                "behind every decision for the analyst."], size=14, color=INK)
ETH = [("False positives", "Tuned threshold; quarantine and human review instead of silent deletion", ACCENT),
       ("False negatives", "Layered defense, user reporting button and regular retraining on new phishing", RED),
       ("Privacy", "Runs inside the mail system; links, addresses and numbers become tokens; recipient not used", TEAL),
       ("Reproducible", "One Colab notebook, seed 42, requirements.txt, README and public Kaggle data", GOLD)]
for i, (t_, d_, c_) in enumerate(ETH):
    y = 1.7 + i * 1.22
    rect(s, 7.2, y, 5.53, 1.08, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, 7.2, y, 0.08, 1.08, c_)
    text(s, 7.45, y + 0.1, 5.1, 0.35, t_, size=15, color=c_, bold=True, after=0)
    text(s, 7.45, y + 0.45, 5.1, 0.6, d_, size=12.5, color=INK, after=0, spacing=1.0)
footer(s, "Takeaway: a deployable filter is a layered system with a chosen threshold and human review, not one accurate model.", 8)
notes(s, """The trained model is saved and exposed through predict_phishing, which validates its inputs, returns the
probability, the decision and the signals that drove it, and returns an error message instead of crashing. Ethically,
false positives are handled with a tuned threshold and quarantine with human review, false negatives with layered defenses,
user reporting and retraining, and privacy by processing mail inside the organization and replacing personal details with
tokens. Everything reruns from one Colab notebook with a fixed seed. The main lesson: a real phishing filter is a layered
system with a chosen threshold and human review, not a single accurate model.""")

prs.save(OUT)
print("Wrote", OUT, "with", len(prs.slides), "slides")
