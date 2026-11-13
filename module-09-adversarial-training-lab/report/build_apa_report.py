"""Build the Module 9 lab report as an APA 7 student paper (HTML -> PDF via headless Chrome).

Every number and figure is read from an executed notebook: the cell tagged "summary" prints a JSON summary,
and cells tagged "fig_*" hold the figures. Pointing the script at the Colab-executed notebook therefore produces
a report that matches that run exactly.

Usage:  python report/build_apa_report.py [path/to/executed_notebook.ipynb]
Output: Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf (module folder)
"""
import base64
import html
import json
import re
import subprocess
import sys
from pathlib import Path

# ---- TITLE PAGE (APA 7 student paper) ---------------------------------------------------------
TITLE = "Adversarial Training as a Defense Against FGSM Attacks on a Fashion-MNIST Classifier"
AUTHOR = "Ruthvik Nath Bandari"
AFFILIATION = "Northeastern University"
COURSE = "AAI6680: AI for Cybersecurity"
INSTRUCTOR = "Mimoza Dimodugno, PhD"
DUE_DATE = "November 12, 2026"
# -----------------------------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent
NOTEBOOK = Path(sys.argv[1]) if len(sys.argv) > 1 else MODULE / "Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb"
OUT_PDF = MODULE / "Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def load_notebook(path: Path):
    """Return the JSON summary and write each tagged figure to report/<tag>.png."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    summary, figs = None, {}
    for cell in nb["cells"]:
        tags = cell.get("metadata", {}).get("tags", [])
        if cell["cell_type"] != "code" or not tags:
            continue
        for out in cell.get("outputs", []):
            if tags[0] == "summary" and out.get("output_type") == "stream" and out.get("name") == "stdout":
                text = "".join(out["text"])
                if "{" in text:
                    summary = json.loads(text[text.index("{"):text.rindex("}") + 1])
            png = out.get("data", {}).get("image/png")
            if tags[0].startswith("fig_") and png:
                dst = HERE / f"{tags[0]}.png"
                dst.write_bytes(base64.b64decode(png))
                figs[tags[0]] = dst
    if summary is None:
        sys.exit("No summary output found: run the notebook to the end first.")
    return summary, figs


S, FIGS = load_notebook(NOTEBOOK)
CFG = S["config"]
EG = CFG["eps_grid"]
E0 = CFG["eps_train"]
pct = lambda v, d=1: f"{100 * v:.{d}f}%"
SW = {(r["model"], r["attack"], round(r["eps"], 3)): r for r in S["sweep"]}
B, R = "Baseline", "Adversarially trained"
g = lambda m, a, e, k="accuracy": SW[(m, a, round(e, 3))][k]
EV = S["eval"]
BC, BA = EV[f"{B} / clean"], EV[f"{B} / FGSM ε = {E0}"]
RC, RA = EV[f"{R} / clean"], EV[f"{R} / FGSM ε = {E0}"]
H = S["history"]
NON_MONO = S.get("non_monotonic_fgsm", [])
MASK = S["gradient_masking_warning"]
T = S["time_s"]
COST = T["adversarial"] / T["baseline"]
PC = S["per_class"]
WORST = min(PC, key=lambda c: PC[c]["robust FGSM"])
ALL_PGD_BETTER = all(g(R, "PGD", e) >= g(B, "PGD", e) for e in EG)
LEAK = S.get("label_leak_classes", [])
SAVED = S["examples_saved"]
TRADE = BC["accuracy"] - RC["accuracy"]
VAL_GAP = H[R]["val clean acc"][-1] - H[B]["val clean acc"][-1]
CARRY = g(R, "FGSM", EG[-1]) - g(B, "FGSM", EG[-1]) > 0.2


def md_inline(text: str) -> str:
    """Tiny inline formatter: *italic*, **bold**; everything else escaped."""
    t = re.sub(r'"(.+?)"', "“\\1”", text)
    t = t.replace("'", "’")
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    return t


def paras(block: str) -> str:
    return "\n".join(f"<p>{md_inline(p.strip())}</p>" for p in block.strip().split("\n\n"))


def figure(num: int, title: str, img: Path, note: str) -> str:
    return f"""
<div class="figure">
  <p class="label"><b>Figure {num}</b></p>
  <p class="ftitle"><i>{md_inline(title)}</i></p>
  <img src="{img.as_uri()}" alt="{html.escape(title)}">
  <p class="note"><i>Note.</i> {md_inline(note)}</p>
</div>"""


def table(num, title, head, rows, note):
    body = "\n".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"""
<div class="table">
  <p class="label"><b>Table {num}</b></p>
  <p class="ftitle"><i>{md_inline(title)}</i></p>
  <table><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead><tbody>{body}</tbody></table>
  <p class="note"><i>Note.</i> {md_inline(note)}</p>
</div>"""


# ---- BODY ---------------------------------------------------------------------------------------
INTRO = """
Small, deliberate changes to inputs can defeat an accurate classifier. Adversarial training defends against this by showing the model attacked examples while it learns. This lab measured how much that helps, and what it costs, on a Fashion-MNIST classifier.
"""

METHOD = f"""
Fashion-MNIST (Xiao et al., 2017) holds 70,000 grey-scale 28 × 28 images of clothing in 10 classes. It was loaded through *tf.keras*, scaled to [0, 1], and split into {S['n_train']:,} training, {S['n_val']:,} validation and {S['n_test']:,} test images. The baseline was the convolutional neural network (CNN) specified in the brief, Conv2D(32), MaxPool, Conv2D(64), MaxPool, Dense(128) and Dense(10), with {S['params']:,} parameters, trained for {CFG['epochs']} epochs with Adam.

The attack was the fast gradient sign method (FGSM; Goodfellow et al., 2015), which moves every pixel by ε in the direction that raises the model's loss. For the defense, an identically initialized copy of the CNN was trained for {CFG['epochs']} epochs on mixed batches: each batch of {CFG['batch_size']} clean images was joined by its {CFG['batch_size']} FGSM versions (ε = {E0}), generated on the fly against the current weights, so every update paired 128 clean and 128 adversarial images, my reading of the brief's 50/50 mix. Clean and FGSM validation accuracy were recorded after every epoch for both models. Both models were then attacked on the full test set with FGSM at ε = {", ".join(str(e) for e in EG)}, each with its own gradients. They were also attacked with {CFG['pgd_steps']}-step projected gradient descent (PGD; Madry et al., 2018).
"""

RESULTS = f"""
The baseline reached {pct(BC['accuracy'])} clean test accuracy (macro-F1 {BC['F1']:.3f}). FGSM at ε = {E0} reduced it to {pct(BA['accuracy'])} and fooled {pct(BA['attack success rate'])} of the images it had classified correctly, while its mean confidence stayed at {pct(BA['mean confidence'])} (Table 1). The same attack on the training images cut its accuracy from {pct(S['train_acc_baseline']['clean'])} to {pct(S['train_acc_baseline']['FGSM'])}. The most common errors were {S['flips'][0]} and {S['flips'][1]}.

During training, the baseline's FGSM validation accuracy fell from {pct(H[B]['val FGSM acc'][0])} after the first epoch to {pct(H[B]['val FGSM acc'][-1])}, while the robust model's rose from {pct(H[R]['val FGSM acc'][0])} to {pct(H[R]['val FGSM acc'][-1])}. {"Both reached similar clean validation accuracy" if abs(VAL_GAP) < 0.01 else f"Final clean validation accuracy was {pct(H[B]['val clean acc'][-1])} for the baseline and {pct(H[R]['val clean acc'][-1])} for the robust model"} (Figure 1).

On the test set, adversarial training raised FGSM accuracy at ε = {E0} from {pct(g(B, 'FGSM', E0))} to {pct(g(R, 'FGSM', E0))}, and at ε = {EG[-1]}, twice the training budget, from {pct(g(B, 'FGSM', EG[-1]))} to {pct(g(R, 'FGSM', EG[-1]))} (Table 2; Figure 2). Of the {SAVED['fooled_baseline']:,} test images that fooled the baseline, the robust model still classified {pct(SAVED['robust_still_correct'] / SAVED['fooled_baseline'])} correctly under its own attack (examples in Figure 3).
"""

PGD_SENT = (
    f"PGD shows that FGSM overstates this protection. "
    + (f"The robust model was more accurate against FGSM at ε = {NON_MONO[0][1]} ({pct(g(R, 'FGSM', NON_MONO[0][1]))}) than at the weaker ε = {NON_MONO[0][0]} ({pct(g(R, 'FGSM', NON_MONO[0][0]))}), and " if NON_MONO else "")
    + f"PGD at ε = {E0} cut it to {pct(g(R, 'PGD', E0))}. "
    + (("Both are signs" if NON_MONO else "This is a sign") + " of gradient masking: training on single-step attacks teaches the model to bend its loss surface near the data so that one linear step fails, while iterative attacks still succeed (Tramèr et al., 2018). FGSM training without a random start is prone to this (catastrophic overfitting; Wong et al., 2020). "
       if MASK else "")
    + (f"For {len(LEAK)} classes the robust model was more accurate on FGSM images than on clean ones, a sign of label leaking (Kurakin et al., 2017). " if LEAK else "")
    + (f"Some robustness is real, because the robust model still beat the baseline under PGD at every ε ({pct(g(R, 'PGD', EG[0]))} versus {pct(g(B, 'PGD', EG[0]))} at ε = {EG[0]})."
       if ALL_PGD_BETTER else "Under PGD the robust model was not consistently better than the baseline.")
)

ANALYSIS = f"""
FGSM adversarial training worked against the attack it was trained on. It turned an attack that defeated {pct(BA['attack success rate'], 0)} of correct predictions into one that defeated {pct(RA['attack success rate'], 0)}, {"and the protection carried over to larger budgets" if CARRY else "but the protection faded at larger budgets"}. {PGD_SENT}

{"The trade-offs were modest. Clean accuracy fell by only " + f"{100 * TRADE:.1f}" + " points, less than adversarial training often costs (Tsipras et al., 2019)." if 0 <= TRADE < 0.02 else ("Clean accuracy fell by " + f"{100 * TRADE:.1f}" + " points, the usual cost of adversarial training (Tsipras et al., 2019)." if TRADE >= 0.02 else "Clean accuracy rose by " + f"{-100 * TRADE:.1f}" + " points, so robustness cost no clean accuracy here.")} {f"Training took {COST:.1f} times as long, because each step adds an attack gradient and a double-size batch." if COST >= 1.1 else "Total training time was about the same as the baseline's, because one-off compilation in the first epoch inflated both totals, hiding the extra attack gradient and double-size batch."} Protection was uneven across classes: under FGSM the robust model was weakest on {WORST} ({pct(PC[WORST]['robust FGSM'])}).

For a security team, FGSM adversarial training is a cheap first defense against unsophisticated attackers, but it is not enough on its own. If the threat model includes iterative attacks, train with PGD or random-start FGSM, evaluate with attacks stronger than the training attack, report robust accuracy beside clean accuracy, and never treat a confident prediction as a safe one.
"""

REFERENCES = [
    "Goodfellow, I. J., Shlens, J., &amp; Szegedy, C. (2015, May 7–9). <i>Explaining and harnessing adversarial examples</i> "
    "[Conference paper]. 3rd International Conference on Learning Representations, San Diego, CA, United States. "
    "https://arxiv.org/abs/1412.6572",
    "Kurakin, A., Goodfellow, I., &amp; Bengio, S. (2017, April 24–26). <i>Adversarial machine learning at scale</i> "
    "[Conference paper]. 5th International Conference on Learning Representations, Toulon, France. "
    "https://arxiv.org/abs/1611.01236",
    "Madry, A., Makelov, A., Schmidt, L., Tsipras, D., &amp; Vladu, A. (2018, April 30–May 3). <i>Towards deep learning models "
    "resistant to adversarial attacks</i> [Conference paper]. 6th International Conference on Learning Representations, "
    "Vancouver, BC, Canada. https://arxiv.org/abs/1706.06083",
    "Tramèr, F., Kurakin, A., Papernot, N., Goodfellow, I., Boneh, D., &amp; McDaniel, P. (2018, April 30–May 3). <i>Ensemble "
    "adversarial training: Attacks and defenses</i> [Conference paper]. 6th International Conference on Learning "
    "Representations, Vancouver, BC, Canada. https://arxiv.org/abs/1705.07204",
    "Tsipras, D., Santurkar, S., Engstrom, L., Turner, A., &amp; Madry, A. (2019, May 6–9). <i>Robustness may be at odds with "
    "accuracy</i> [Conference paper]. 7th International Conference on Learning Representations, New Orleans, LA, United "
    "States. https://arxiv.org/abs/1805.12152",
    "Wong, E., Rice, L., &amp; Kolter, J. Z. (2020, April 26–May 1). <i>Fast is better than free: Revisiting adversarial "
    "training</i> [Conference paper]. 8th International Conference on Learning Representations, Addis Ababa, Ethiopia "
    "[Virtual conference]. https://arxiv.org/abs/2001.03994",
    "Xiao, H., Rasul, K., &amp; Vollgraf, R. (2017). <i>Fashion-MNIST: A novel image dataset for benchmarking machine learning "
    "algorithms</i> (arXiv:1708.07747). arXiv. https://doi.org/10.48550/arXiv.1708.07747",
]


def body_word_count() -> int:
    text = " ".join([INTRO, METHOD, RESULTS, ANALYSIS])
    return len(re.findall(r"\S+", re.sub(r"[*]", "", text)))


def row1(name, r, a):
    return [name, pct(r["accuracy"]), pct(a["accuracy"]), f"{a['precision']:.3f}", f"{a['recall']:.3f}", f"{a['F1']:.3f}",
            pct(a["mean confidence"]), pct(a["attack success rate"])]


TABLE1 = [row1(B, BC, BA), row1(R, RC, RA)]
TABLE2 = []
for att in ("FGSM", "PGD"):
    for m in (B, R):
        TABLE2.append([att, m, pct(g(m, "Clean", 0.0))] + [pct(g(m, att, e)) for e in EG])


def build_html() -> str:
    refs_html = "\n".join(f'<p class="ref">{r}</p>' for r in REFERENCES)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title>
<style>
  @page {{ size: letter; margin: 1in;
          @top-right {{ content: counter(page); font: 12pt "Times New Roman", serif; }} }}
  html {{ font: 12pt/2 "Times New Roman", Times, serif; color: #000; }}
  body {{ margin: 0; }}
  p {{ margin: 0; text-indent: 0.5in; text-align: left; }}
  h1 {{ font-size: 12pt; font-weight: bold; margin: 0; line-height: 2; break-after: avoid; text-align: center; }}
  .label, .ftitle {{ break-after: avoid; }}
  .title-page {{ text-align: center; page-break-after: always; padding-top: 2in; }}
  .title-page p {{ text-indent: 0; text-align: center; }}
  .title-page .t {{ font-weight: bold; margin-bottom: 2em; }}
  .paper-title {{ text-align: center; font-weight: bold; }}
  .figure, .table {{ break-inside: avoid; margin: 0 0 1em; }}
  .figure p, .table p {{ text-indent: 0; }}
  .figure img {{ max-width: 100%; max-height: 6.6in; display: block; margin: 0.15in auto; }}
  table {{ width: 100%; border-collapse: collapse; line-height: 1.4; margin: 0.1in 0; font-size: 10pt; }}
  th, td {{ text-align: left; vertical-align: top; padding: 3pt 5pt; }}
  thead th {{ border-top: 1px solid #000; border-bottom: 1px solid #000; font-weight: normal; }}
  tbody tr:last-child td {{ border-bottom: 1px solid #000; }}
  .refs, .float-page {{ page-break-before: always; }}
  .ref {{ text-indent: -0.5in; padding-left: 0.5in; }}
</style></head><body>

<section class="title-page">
  <p class="t">{html.escape(TITLE)}</p>
  <p>{html.escape(AUTHOR)}</p>
  <p>{html.escape(AFFILIATION)}</p>
  <p>{html.escape(COURSE)}</p>
  <p>{html.escape(INSTRUCTOR)}</p>
  <p>{html.escape(DUE_DATE)}</p>
</section>

<p class="paper-title" style="text-indent:0">{html.escape(TITLE)}</p>
{paras(INTRO)}

<h1>Method</h1>
{paras(METHOD)}

<h1>Results</h1>
{paras(RESULTS)}

<h1>Defense Analysis</h1>
{paras(ANALYSIS)}

<section class="refs">
  <h1>References</h1>
  {refs_html}
</section>

<section class="float-page">
{table(1, f"Clean and FGSM (ε = {E0}) Test Performance of the Baseline and Adversarially Trained Models",
       ["Model", "Clean accuracy", "FGSM accuracy", "FGSM precision", "FGSM recall", "FGSM F1", "FGSM mean confidence", "Attack success rate"],
       TABLE1,
       f"All {S['n_test']:,} test images. Each model is attacked with its own gradients. Precision, recall and F1 are "
       "macro-averaged over the 10 classes and shown as proportions. Attack success rate is the share of correctly classified images that the attack "
       "made wrong. FGSM = fast gradient sign method.")}
{table(2, "Test Accuracy as Attack Strength Grows",
       ["Attack", "Model", "Clean"] + [f"ε = {e}" for e in EG], TABLE2,
       f"ε is the largest change allowed per pixel on a 0–1 scale. The robust model was trained at ε = {E0}. PGD (projected "
       f"gradient descent) used {CFG['pgd_steps']} steps from a random start and is reported as a check on the FGSM results.")}
</section>
<section class="float-page">
{figure(1, "Validation Accuracy and Training Loss per Epoch", FIGS["fig_curves"],
        f"Top: clean validation accuracy. Middle: validation accuracy under FGSM at ε = {E0}, crafted against each model's "
        "weights at that epoch. Bottom: training loss (the robust model's loss is over mixed clean and adversarial batches).")}
</section>
<section class="float-page">
{figure(2, "Baseline Versus Adversarially Trained Model Across Attack Strengths", FIGS["fig_robustness"],
        "Top: test accuracy against ε (solid lines FGSM, dotted lines PGD). Bottom: clean and FGSM accuracy side by side; "
        "bar labels are percentages.")}
</section>
<section class="float-page">
{figure(3, "Original and FGSM Images With Both Models' Predictions", FIGS["fig_examples"],
        f"Each row is one test image. Left: original with the baseline (B) and robust (R) predictions. Middle: FGSM image "
        f"(ε = {E0}) crafted against the baseline. Right: FGSM image crafted against the robust model. Green titles are "
        "correct, red wrong. Images were chosen from cases that fooled the baseline but not the robust model.")}
</section>
</body></html>"""


def main() -> None:
    html_path = HERE / "Module9_Lab_Report_APA.html"
    html_path.write_text(build_html(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={OUT_PDF}", html_path.as_uri()],
                   check=True, capture_output=True)
    print(f"Source notebook: {NOTEBOOK.name}")
    print(f"Body word count: {body_word_count()}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
