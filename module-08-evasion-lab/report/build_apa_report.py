"""Build the Module 8 lab report as an APA 7 student paper (HTML -> PDF via headless Chrome).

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
TITLE = "Fooling Image Classifiers: FGSM, PGD and Carlini-Wagner Evasion Attacks and Adversarial Training on MNIST and CIFAR-10"
AUTHOR = "Ruthvik Nath Bandari"
AFFILIATION = "Northeastern University"
COURSE = "AAI6680: AI for Cybersecurity"
INSTRUCTOR = "Mimoza Dimodugno, PhD"
DUE_DATE = "November 8, 2026"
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
    if summary.get("quick"):
        sys.exit("This notebook was run in QUICK smoke-test mode; run it with full settings first.")
    return summary, figs


S, FIGS = load_notebook(NOTEBOOK)
CFG = S["config"]
pct = lambda v, d=1: f"{100 * v:.{d}f}%"
BL = S["baseline"]
A = {(r["dataset"], r["attack"], r["eps"]): r for r in S["attacks"]}
acc = lambda ds, a, e: A[ds, a, e]["accuracy"]
CWR = {ds: next(r for r in S["attacks"] if r["dataset"] == ds and r["attack"] == "C&W L2") for ds in ("MNIST", "CIFAR-10")}
C = S["compare"]
std = lambda ds: C[f"{ds} / Standard"]
rob = lambda ds: C[f"{ds} / Adversarially trained"]
K8 = f"PGD ε={CFG['at_eps_cifar']:.3g}"
TR = S["transfer"]
tr = lambda ds, src, tgt: TR[ds][src][tgt]
M_CNN, M_MLP, C_RN, C_SM = (BL["MNIST / Simple CNN"], BL["MNIST / MLP"], BL["CIFAR-10 / ResNet-18"],
                            BL["CIFAR-10 / Small CNN"])
GM = all(S["gradient_masking_check_passed"].values())
EPS = CFG["eps_grid"]
PGD_GE = all(acc(ds, "PGD", e) <= acc(ds, "FGSM", e) + 0.005 for ds in ("MNIST", "CIFAR-10") for e in EPS)
MNIST_HARDER = acc("MNIST", "PGD", 0.01) > acc("CIFAR-10", "PGD", 0.01) + 0.2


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
Image classifiers can be fooled by changes to pixels that a person cannot see. This lab trained two classifiers, attacked them with three evasion methods, and tested adversarial training as a defense.
"""

METHOD = f"""
MNIST (LeCun et al., 1998) and CIFAR-10 (Krizhevsky, 2009) were loaded through *tf.keras*, scaled to [0, 1], and split into training, 5,000-image validation and 10,000-image test sets. A simple convolutional neural network (CNN) classified MNIST. An ImageNet-pretrained ResNet-18 (He et al., 2016), fine-tuned on CIFAR-10 images resized inside the model to {CFG['cifar_res']} × {CFG['cifar_res']} pixels, classified CIFAR-10. A multilayer perceptron (MLP) and a small CNN served as second architectures for transfer tests.

On 1,000 test images per dataset I ran the Fast Gradient Sign Method (FGSM; Goodfellow et al., 2015) at ε = 0.01, 0.05, 0.1, 0.2 and 0.3, and projected gradient descent (PGD; Madry et al., 2018) with {CFG['pgd_steps']} steps and {CFG['pgd_restarts']} random restarts at the same budgets. The Carlini and Wagner L2 attack (C&W; Carlini & Wagner, 2017), which searches for the smallest perturbation that works, ran on {CFG['n_cw']} of them. As the defense, each model was fine-tuned on adversarial examples generated during training with the Step 2 PGD attack: half of every MNIST batch at ε = 0.3, and every CIFAR-10 image at 8/255. Each robust model was then attacked again from scratch.
"""

RESULTS = f"""
On clean test data, the CNN reached {pct(M_CNN['accuracy'], 2)} accuracy (macro-F1 {M_CNN['F1']:.3f}) and ResNet-18 {pct(C_RN['accuracy'], 2)} (macro-F1 {C_RN['F1']:.3f}; Table 1).

Both collapsed under attack (Table 2; Figures 1 and 2). On the 1,000 CIFAR-10 evaluation images, FGSM at ε = 0.01, about 2.5 grey levels per pixel, cut accuracy from {pct(acc('CIFAR-10', 'Clean', 0.0))} to {pct(acc('CIFAR-10', 'FGSM', 0.01))}, and PGD at the same budget cut it to {pct(acc('CIFAR-10', 'PGD', 0.01))}. {"MNIST resisted small budgets" if MNIST_HARDER else "MNIST was also vulnerable"} ({pct(acc('MNIST', 'PGD', 0.1))} under PGD at ε = 0.1), but PGD at ε = 0.3 left {pct(acc('MNIST', 'PGD', 0.3))}. {"PGD was at least as strong as FGSM at every budget" if PGD_GE else "PGD was usually, but not always, stronger than FGSM"}, and the wrong predictions were confident: at PGD ε = 0.1 the CIFAR-10 model's average confidence in its wrong answer was {pct(A['CIFAR-10', 'PGD', 0.1]['mean confidence (predicted class)'])}. C&W fooled {pct(CWR['MNIST']['attack success rate'], 0)} of correctly classified MNIST images and {pct(CWR['CIFAR-10']['attack success rate'], 0)} of CIFAR-10 images with median L2 changes of {CWR['MNIST']['median L2 of successful C&W']:.2f} and {CWR['CIFAR-10']['median L2 of successful C&W']:.2f}; FGSM at ε = 0.01 alone changes a CIFAR-10 image by L2 {A['CIFAR-10', 'FGSM', 0.01]['mean L2 distance']:.2f}. Its most frequent flips were {S['patterns']['MNIST'][0]} on MNIST and {S['patterns']['CIFAR-10'][0]} on CIFAR-10.

Attacks transferred (Figure 3). PGD examples crafted on the main models (ε = 0.2 for MNIST, 8/255 for CIFAR-10) fooled the MLP on {pct(tr('MNIST', 'Simple CNN', 'MLP'), 0)} of MNIST images and the small CNN on {pct(tr('CIFAR-10', 'ResNet-18', 'Small CNN'), 0)} of CIFAR-10 images; in the reverse direction they fooled the main models on {pct(tr('MNIST', 'MLP', 'Simple CNN'), 0)} and {pct(tr('CIFAR-10', 'Small CNN', 'ResNet-18'), 0)}. Transfer was partial, but an attacker can succeed without access to the deployed model.

Adversarial training raised MNIST accuracy under PGD at ε = 0.3 from {pct(std('MNIST')['PGD ε=0.3'])} to {pct(rob('MNIST')['PGD ε=0.3'])} and CIFAR-10 accuracy under PGD at 8/255 from {pct(std('CIFAR-10')[K8])} to {pct(rob('CIFAR-10')[K8])} and at ε = 0.01 from {pct(std('CIFAR-10')['PGD ε=0.01'])} to {pct(rob('CIFAR-10')['PGD ε=0.01'])} (Table 3; Figure 4). The cost was clean accuracy on CIFAR-10, {pct(std('CIFAR-10')['clean accuracy'])} to {pct(rob('CIFAR-10')['clean accuracy'])}, and protection faded beyond the trained budget ({pct(rob('CIFAR-10')['PGD ε=0.1'])} at ε = 0.1). C&W still fooled the robust models but needed larger changes (median L2 {rob('MNIST')['C&W median L2']:.2f} vs {std('MNIST')['C&W median L2']:.2f} on MNIST, {rob('CIFAR-10')['C&W median L2']:.2f} vs {std('CIFAR-10')['C&W median L2']:.2f} on CIFAR-10). {"PGD stayed at least as strong as FGSM against the robust models, C&W still succeeded, and robust accuracy kept falling as the budget grew, so there was no sign of gradient masking." if GM else "Against the robust models PGD was sometimes weaker than FGSM, a warning sign of gradient masking."}
"""

ASSESSMENT = """
Standard image classifiers are highly vulnerable. Small, invisible, confidently misclassified perturbations defeat them, and the perturbations transfer to other architectures, so keeping the model secret does not reliably protect it. Iterative attacks are stronger than single-step ones, and the minimal-perturbation C&W attack shows how close every image sits to a wrong class. Adversarial training is an effective but bounded defense: it helps most at and below the budget it was trained for, costs clean accuracy on harder data, and does not stop an unbounded attacker. I recommend training against PGD at the threat model's budget, evaluating with several attacks including C&W and transfer attacks, reporting robust accuracy next to clean accuracy, and never using confidence as a signal of trust.
"""

ATTACK_COLS = [("FGSM", e) for e in CFG["eps_grid"]] + [("PGD", e) for e in CFG["eps_grid"]]


def attack_row(ds):
    cells = [ds, pct(acc(ds, "Clean", 0.0))]
    cells += [pct(acc(ds, "FGSM", e)) for e in CFG["eps_grid"]]
    cells += [pct(acc(ds, "PGD", e)) for e in CFG["eps_grid"]]
    return cells


TABLE1 = [(k.split(" / ")[0], k.split(" / ")[1], f"{S['params'][k]:,}", pct(v["accuracy"], 2), f"{v['precision']:.4f}",
           f"{v['recall']:.4f}", f"{v['F1']:.4f}") for k, v in BL.items()]
TABLE2 = []
for ds in ("MNIST", "CIFAR-10"):
    for att in ("FGSM", "PGD"):
        TABLE2.append([ds, att, pct(acc(ds, "Clean", 0.0))] + [pct(acc(ds, att, e)) for e in CFG["eps_grid"]])
TABLE3 = []
for ds in ("MNIST", "CIFAR-10"):
    for label, r in (("Standard", std(ds)), ("Adversarially trained", rob(ds))):
        pgd_cols = [f"PGD ε={e:.3g}" for e in (0.01, 0.05, 0.1, 0.2, 0.3)]
        extra = pct(r[K8]) if ds == "CIFAR-10" else "–"
        TABLE3.append([ds, label, pct(r["clean accuracy"], 2), extra] + [pct(r[c]) for c in pgd_cols]
                      + [pct(r["C&W success"], 0), f"{r['C&W median L2']:.2f}"])

REFERENCES = [
    "Carlini, N., &amp; Wagner, D. (2017). Towards evaluating the robustness of neural networks. In <i>2017 IEEE Symposium on "
    "Security and Privacy</i> (pp. 39–57). IEEE. https://doi.org/10.1109/SP.2017.49",
    "Goodfellow, I. J., Shlens, J., &amp; Szegedy, C. (2015, May 7–9). <i>Explaining and harnessing adversarial examples</i> "
    "[Conference paper]. 3rd International Conference on Learning Representations, San Diego, CA, United States. "
    "https://arxiv.org/abs/1412.6572",
    "He, K., Zhang, X., Ren, S., &amp; Sun, J. (2016). Deep residual learning for image recognition. In <i>2016 IEEE Conference "
    "on Computer Vision and Pattern Recognition</i> (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90",
    "Krizhevsky, A. (2009). <i>Learning multiple layers of features from tiny images</i> [Technical report]. University of "
    "Toronto. https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf",
    "LeCun, Y., Bottou, L., Bengio, Y., &amp; Haffner, P. (1998). Gradient-based learning applied to document recognition. "
    "<i>Proceedings of the IEEE, 86</i>(11), 2278–2324. https://doi.org/10.1109/5.726791",
    "Madry, A., Makelov, A., Schmidt, L., Tsipras, D., &amp; Vladu, A. (2018, April 30–May 3). <i>Towards deep learning models "
    "resistant to adversarial attacks</i> [Conference paper]. 6th International Conference on Learning Representations, "
    "Vancouver, BC, Canada. https://arxiv.org/abs/1706.06083",
]


def body_word_count() -> int:
    text = " ".join([INTRO, METHOD, RESULTS, ASSESSMENT])
    return len(re.findall(r"\S+", re.sub(r"[*]", "", text)))


def build_html() -> str:
    refs_html = "\n".join(f'<p class="ref">{r}</p>' for r in REFERENCES)
    eps_h = [f"ε = {e}" for e in CFG["eps_grid"]]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title>
<style>
  @page {{ size: letter; margin: 1in;
          @top-right {{ content: counter(page); font: 12pt "Times New Roman", serif; }} }}
  html {{ font: 12pt/2 "Times New Roman", Times, serif; color: #000; }}
  body {{ margin: 0; }}
  p {{ margin: 0; text-indent: 0.5in; text-align: left; }}
  h1, h2 {{ font-size: 12pt; font-weight: bold; margin: 0; line-height: 2; break-after: avoid; }}
  .label, .ftitle {{ break-after: avoid; }}
  h1 {{ text-align: center; }}
  .title-page {{ text-align: center; page-break-after: always; padding-top: 2in; }}
  .title-page p {{ text-indent: 0; text-align: center; }}
  .title-page .t {{ font-weight: bold; margin-bottom: 2em; }}
  .paper-title {{ text-align: center; font-weight: bold; }}
  .figure, .table {{ break-inside: avoid; margin: 0 0 1em; }}
  .figure p, .table p {{ text-indent: 0; }}
  .figure img {{ max-width: 100%; max-height: 6.6in; display: block; margin: 0.15in auto; }}
  .note {{ line-height: 2; }}
  table {{ width: 100%; border-collapse: collapse; line-height: 1.4; margin: 0.1in 0; font-size: 10pt; }}
  th, td {{ text-align: left; vertical-align: top; padding: 3pt 5pt; }}
  thead th {{ border-top: 1px solid #000; border-bottom: 1px solid #000; font-weight: normal; }}
  tbody tr:last-child td {{ border-bottom: 1px solid #000; }}
  .refs {{ page-break-before: always; }}
  .float-page {{ page-break-before: always; }}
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

<h1>Security Assessment</h1>
{paras(ASSESSMENT)}

<section class="refs">
  <h1>References</h1>
  {refs_html}
</section>

<section class="float-page">
{table(1, "Baseline Performance on the Clean Test Sets",
       ["Dataset", "Model", "Parameters", "Accuracy", "Precision", "Recall", "F1"], TABLE1,
       "Full 10,000-image test sets. Precision, recall and F1 are macro-averaged over the 10 classes. The MLP and small CNN "
       "are the second architectures used only for transfer tests.")}
{table(2, "Accuracy Under FGSM and PGD Attacks by Perturbation Budget",
       ["Dataset", "Attack", "Clean"] + eps_h, TABLE2,
       f"Same {CFG['n_eval']:,} test images per dataset for every attack. ε is the maximum change per pixel on a 0–1 scale. "
       f"PGD used {CFG['pgd_steps']} steps and {CFG['pgd_restarts']} random restarts. FGSM = fast gradient sign method; "
       "PGD = projected gradient descent.")}
</section>
<section class="float-page">
{table(3, "Standard Versus Adversarially Trained Models Under Fresh White-Box Attacks",
       ["Dataset", "Model", "Clean accuracy", "PGD ε = 8/255", "PGD ε = 0.01", "PGD ε = 0.05", "PGD ε = 0.1", "PGD ε = 0.2", "PGD ε = 0.3",
        "C&W success", "C&W median L2"], TABLE3,
       "The robust models were trained at ε = 0.3 (MNIST) and ε = 8/255 ≈ 0.031 (CIFAR-10); the 8/255 column is reported for CIFAR-10 only. Clean accuracy is on the full test set; attack "
       f"columns on the evaluation images (C&W on {CFG['n_cw']}). C&W success is the share of correctly classified images "
       "fooled; median L2 is over successful attacks. C&W = Carlini and Wagner.")}
</section>
<section class="float-page">
{figure(1, "Original, Magnified Perturbation and Adversarial Image for Each Attack", FIGS["fig_examples"],
        "Top three rows: MNIST (FGSM and PGD at ε = 0.2). Bottom three: CIFAR-10 (ε = 0.05). The same correctly classified "
        "image is attacked by each method. Perturbations are scaled to be visible; grey means no change. Titles give the predicted "
        "class and its confidence; red marks a successful attack.")}
</section>
<section class="float-page">
{figure(2, "Accuracy, Attack Success and Confidence as the Perturbation Budget Grows", FIGS["fig_degradation"],
        "Top to bottom: accuracy under attack, attack success rate and mean confidence in the predicted class. Solid lines "
        "MNIST, dashed lines CIFAR-10; blue FGSM, red PGD.")}
</section>
<section class="float-page">
{figure(3, "Transferability of PGD Adversarial Examples Between Models", FIGS["fig_transfer"],
        "Share of correctly classified images fooled when examples crafted on the row model are given to the column model. "
        "The diagonal is white-box.")}
</section>
<section class="float-page">
{figure(4, "Accuracy of Standard and Adversarially Trained Models Under Attack", FIGS["fig_defense"],
        "Dashed lines standard models, solid lines adversarially trained; blue FGSM, red PGD.")}
</section>
</body></html>"""


def main() -> None:
    html_path = HERE / "Module8_Lab_Report_APA.html"
    html_path.write_text(build_html(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={OUT_PDF}", html_path.as_uri()],
                   check=True, capture_output=True)
    print(f"Source notebook: {NOTEBOOK.name}")
    print(f"Body word count: {body_word_count()}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
