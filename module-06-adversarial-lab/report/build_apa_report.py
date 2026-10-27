"""Build the Module 6 lab report as an APA 7 student paper (HTML -> PDF via headless Chrome).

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
TITLE = "Fooling and Hardening a Neural-Network Intrusion Detector: FGSM Attacks and Defenses on CICIDS-2017"
AUTHOR = "Ruthvik Nath Bandari"
AFFILIATION = "Northeastern University"
COURSE = "AAI6680: AI for Cybersecurity"
INSTRUCTOR = "Mimoza Dimodugno, PhD"
DUE_DATE = "October 27, 2026"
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
B = S["base"]
FG = S["fgsm"]
D = S["defenses"]
TR = S["transfer"]
pct = lambda v, d=1: f"{100 * v:.{d}f}%"
tgt = lambda e: FG[f"{e}|targeted → BENIGN"]["evasion (→ BENIGN)"]
unt = lambda e: FG[f"{e}|untargeted"]["evasion (→ BENIGN)"]
NODEF, ADV = D["No defense (baseline MLP)"], D["Adversarial training"]
ENS, ENS_U = D["Ensemble vote (2 adv-MLPs + adv-RF)"], D["Ensemble vote, unhardened (adv-MLP + RF + deep MLP)"]
SQZ, GMN, GMB = D["Input preprocessing (squeezing)"], D["Gradient masking, naive FGSM"], D["Gradient masking, BPDA FGSM"]
RF = D["Random forest"]
cmp = lambda x, y, tol=0.02: "close to" if abs(x - y) <= tol else ("better than" if x < y else "weaker than")
MOST, LEAST = S["most_vulnerable"], S["least_vulnerable"]
MOST_VERB = "were the most fragile types" if " and " in MOST else "was the most fragile type"
LEAST_VERB = "were the most resistant" if " and " in LEAST else "the most resistant"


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
INTRO = f"""
An intrusion detection system (IDS) built on machine learning can be attacked through its own inputs. This lab trained a neural-network IDS on real network flows, attacked it with the Fast Gradient Sign Method (FGSM; Goodfellow et al., 2015), and compared defenses.
"""

METHOD = f"""
CICIDS-2017 (Sharafaldin et al., 2018) contains 2.8 million labelled flows covering benign traffic and 14 attack types. Because the official download now requires registration, the notebook loads a public mirror of the eight official CSV files (Chethan H N, 2023). The files have no protocol column, so protocol enters through the destination port, TCP flag counts and header lengths. After removing {S['removed_bad']:,} rows with infinite or missing values and {S['removed_dup']:,} duplicates, I drew a sample of {S['n_sample']:,} flows (all rare attacks, at most 6,000 per attack type, 60,000 benign) with {S['n_features']} flow features, log-scaled to [0, 1], and split it 70/30.

A two-layer multilayer perceptron (MLP) classified each flow. FGSM moved every feature by up to ε (0.01, 0.1 or 0.3 of its range) in the direction of the loss gradient, either untargeted or targeted toward the benign label. Attack success was the share of correctly detected attack flows that became benign. I then tested transfer to other architectures, searched for the minimum ε per flow, and built four defenses: adversarial training (Madry et al., 2018), a majority-vote ensemble, feature squeezing (Xu et al., 2018), and gradient masking, which I re-attacked with backward-pass differentiable approximation (BPDA; Athalye et al., 2018).
"""

RESULTS = f"""
The baseline was accurate on clean traffic ({pct(B['accuracy'])} accuracy, macro-F1 {B['macro_f1']:.2f}, {pct(B['detection'])} of attacks detected; {S['weakest_class']} was mostly labelled as another attack) but fragile. Targeted FGSM hid {pct(tgt(0.01))}, {pct(tgt(0.1))} and {pct(tgt(0.3))} of detected attacks at the three ε values (Table 1; Figure 1). Untargeted FGSM hid fewer, {pct(unt(0.1))} at ε = 0.1, because {pct(S['untargeted_to_other_attack'], 0)} of its errors only relabelled one attack as another. The median flow needed ε = {S['median_min_eps']:.3f}. {MOST} {MOST_VERB} (median ε = {S['most_median_eps_val']:.3f}) and {LEAST} {LEAST_VERB} ({S['least_median_eps_val']:.3f}; Figures 2 and 3). Baseline examples transferred; at ε = 0.1 they hid {pct(TR['Random forest']['evasion ε=0.1'])} of attacks from a random forest and {pct(TR['Deeper MLP']['evasion ε=0.1'])} from a deeper MLP.

Adversarial training cut white-box evasion at ε = 0.1 from {pct(NODEF['evasion ε=0.1'])} to {pct(ADV['evasion ε=0.1'])}, but clean accuracy fell to {pct(ADV['clean accuracy'])}, macro-F1 to {ADV['macro-F1']:.2f}, and false alarms rose to {pct(ADV['false-alarm rate'])} (Table 2; Figure 4). An ensemble of two adversarially trained MLPs and a forest trained on adversarial flows, counting a flow as hidden if any of three FGSM sources hid it, reached {pct(ENS['evasion ε=0.1'])} evasion at ε = 0.1 ({cmp(ENS['evasion ε=0.1'], ADV['evasion ε=0.1'])} adversarial training alone) and {pct(ENS['evasion ε=0.3'])} at ε = 0.3 ({cmp(ENS['evasion ε=0.3'], ADV['evasion ε=0.3'])} it), with {pct(ENS['clean accuracy'])} clean accuracy and {pct(ENS['false-alarm rate'])} false alarms. An ensemble whose majority was not hardened was not robust ({pct(ENS_U['evasion ε=0.1'])}). Feature squeezing {'did not help' if SQZ['evasion ε=0.1'] >= NODEF['evasion ε=0.1'] - 0.02 else 'helped only a little'} ({pct(SQZ['evasion ε=0.1'])}). Gradient masking looked perfect against naive FGSM ({pct(GMN['evasion ε=0.1'])}) until BPDA restored evasion to {pct(GMB['evasion ε=0.1'])}.
"""

ANALYSIS = f"""
Adversarial training gave the largest measurable gain; combining hardened models in an ensemble kept most of it while cutting false alarms. The ensemble numbers are optimistic: it faced transferred, single-step attacks, not adaptive ones. I recommend deploying adversarially trained models inside an ensemble whose every member is hardened, never trusting gradient masking or model secrecy, validating that flow statistics are physically consistent, and tracking evasion at fixed ε as a release metric alongside accuracy. Attackers already probe machine-learning detectors for blind spots (Parisi, 2019); because FGSM here could change any feature, including derived statistics, these results are an upper bound on how fragile the IDS is on the wire.
"""

REFLECTION = f"""
In Modules 3 to 5 I built an autoencoder intrusion detector, a fraud model and a phishing filter, and judged each one on clean accuracy. This lab showed that accuracy says nothing about an attacker who chooses the input. The best-looking result, gradient masking, gave the least real protection. I want to build security models that are tested the way attackers would test them, with robustness reported next to accuracy.
"""

E = ["0.01", "0.1", "0.3"]
TABLE1 = [(f"ε = {e}", pct(FG[f'{e}|untargeted']['any misclassification']), pct(unt(float(e))),
           pct(FG[f'{e}|targeted → BENIGN']['any misclassification']), pct(tgt(float(e)))) for e in E]
ORDER = ["No defense (baseline MLP)", "Adversarial training", "Ensemble vote (2 adv-MLPs + adv-RF)",
         "Ensemble vote, unhardened (adv-MLP + RF + deep MLP)", "Random forest", "Input preprocessing (squeezing)",
         "Gradient masking, naive FGSM", "Gradient masking, BPDA FGSM"]
LABEL = {"Ensemble vote (2 adv-MLPs + adv-RF)": "Hardened ensemble (2 adversarial MLPs + adversarial RF)",
         "Ensemble vote, unhardened (adv-MLP + RF + deep MLP)": "Unhardened ensemble",
         "Random forest": "Random forest (transfer attack)",
         "Input preprocessing (squeezing)": "Feature squeezing (transfer attack)"}
TABLE2 = [(LABEL.get(k, k), pct(D[k]["clean accuracy"]), pct(D[k]["false-alarm rate"]),
           *(pct(D[k][f"evasion ε={e}"]) for e in E)) for k in ORDER if k in D]

REFERENCES = [
    "Athalye, A., Carlini, N., &amp; Wagner, D. (2018). Obfuscated gradients give a false sense of security: Circumventing "
    "defenses to adversarial examples. <i>Proceedings of the 35th International Conference on Machine Learning, 80</i>, 274–283. "
    "https://proceedings.mlr.press/v80/athalye18a.html",
    "Chethan H N. (2023). <i>Network intrusion dataset (CIC-IDS-2017)</i> [Data set]. Kaggle. "
    "https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset",
    "Goodfellow, I. J., Shlens, J., &amp; Szegedy, C. (2015, May 7–9). <i>Explaining and harnessing adversarial examples</i> "
    "[Conference paper]. 3rd International Conference on Learning Representations, San Diego, CA, United States. "
    "https://arxiv.org/abs/1412.6572",
    "Madry, A., Makelov, A., Schmidt, L., Tsipras, D., &amp; Vladu, A. (2018, April 30–May 3). <i>Towards deep learning models "
    "resistant to adversarial attacks</i> [Conference paper]. 6th International Conference on Learning Representations, "
    "Vancouver, BC, Canada. https://arxiv.org/abs/1706.06083",
    "Parisi, A. (2019). <i>Hands-on artificial intelligence for cybersecurity: Implement smart AI systems for preventing cyber "
    "attacks and detecting threats and network anomalies</i>. Packt Publishing.",
    "Sharafaldin, I., Habibi Lashkari, A., &amp; Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and "
    "intrusion traffic characterization. In <i>Proceedings of the 4th International Conference on Information Systems Security "
    "and Privacy</i> (pp. 108–116). SciTePress. https://doi.org/10.5220/0006639801080116",
    "Xu, W., Evans, D., &amp; Qi, Y. (2018). Feature squeezing: Detecting adversarial examples in deep neural networks. In "
    "<i>Proceedings 2018 Network and Distributed System Security Symposium</i>. Internet Society. "
    "https://doi.org/10.14722/ndss.2018.23198",
]


def body_word_count() -> int:
    text = " ".join([INTRO, METHOD, RESULTS, ANALYSIS, REFLECTION])
    return len(re.findall(r"\S+", re.sub(r"[*]", "", text)))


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
  h1, h2 {{ font-size: 12pt; font-weight: bold; margin: 0; line-height: 2; break-after: avoid; }}
  .label, .ftitle {{ break-after: avoid; }}
  h1 {{ text-align: center; }}
  .title-page {{ text-align: center; page-break-after: always; padding-top: 2in; }}
  .title-page p {{ text-indent: 0; text-align: center; }}
  .title-page .t {{ font-weight: bold; margin-bottom: 2em; }}
  .paper-title {{ text-align: center; font-weight: bold; }}
  .figure, .table {{ break-inside: avoid; margin: 0 0 1em; }}
  .figure p, .table p {{ text-indent: 0; }}
  .figure img {{ width: 100%; display: block; margin: 0.15in 0; }}
  .note {{ line-height: 2; }}
  table {{ width: 100%; border-collapse: collapse; line-height: 1.5; margin: 0.1in 0; font-size: 11pt; }}
  th, td {{ text-align: left; vertical-align: top; padding: 4pt 6pt; }}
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

<h1>Security Evaluation and Deployment Recommendations</h1>
{paras(ANALYSIS)}

<h1>Reflection</h1>
{paras(REFLECTION)}

<section class="refs">
  <h1>References</h1>
  {refs_html}
</section>

<section class="float-page">
{table(1, "FGSM Attack Success Against the Baseline IDS",
       ["Perturbation", "Untargeted: any error", "Untargeted: hidden as benign", "Targeted: any error", "Targeted: hidden as benign"],
       TABLE1,
       f"Share of the {S['n_detected']:,} test attack flows the baseline detected before the attack. ε is the maximum change per "
       "feature as a share of its scaled range. IDS = intrusion detection system; FGSM = Fast Gradient Sign Method.")}
</section>
<section class="float-page">
{table(2, "Defense Comparison Under Fresh FGSM Attacks",
       ["Defense", "Clean accuracy", "False alarms", "Evasion ε = 0.01", "Evasion ε = 0.1", "Evasion ε = 0.3"], TABLE2,
       "Evasion is the share of attack flows each model detected that targeted FGSM hid as benign. Models with gradients were "
       "attacked white-box; the random forest and feature squeezing with transfer examples from the baseline; the ensembles "
       "counting a flow as hidden if FGSM from any of three source models hid it. MLP = multilayer perceptron; RF = random forest; BPDA = backward-pass "
       "differentiable approximation.")}
</section>
<section class="float-page">
{figure(1, "Attack Success by Perturbation Size", FIGS["fig_fgsm"],
        "Left: detected attack flows hidden as benign. Right: any wrong prediction. Grey bars are untargeted, red bars targeted FGSM.")}
</section>
<section class="float-page">
{figure(2, "Minimum Perturbation Needed to Hide a Detected Attack", FIGS["fig_mineps"],
        "Cumulative share of detected flows hidden as benign as ε grows, for the six attack types with the smallest median ε. "
        "The dashed line marks ε = 0.1.")}
</section>
<section class="float-page">
{figure(3, "Vulnerability by Attack Type", FIGS["fig_vuln"],
        "Share of detected flows of each attack type that targeted FGSM hid as benign at each ε. Heartbleed, SQL injection and "
        "infiltration have fewer than 11 detected test flows each.")}
</section>
<section class="float-page">
{figure(4, "Defense Effectiveness and Accuracy Trade-Off", FIGS["fig_defense"],
        "Left: evasion under fresh FGSM for each defense (lower is better). Right: clean accuracy against evasion at ε = 0.1; "
        "the naive gradient-masking point is omitted because it is defeated by BPDA.")}
</section>
</body></html>"""


def main() -> None:
    html_path = HERE / "Module6_Lab_Report_APA.html"
    html_path.write_text(build_html(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={OUT_PDF}", html_path.as_uri()],
                   check=True, capture_output=True)
    print(f"Source notebook: {NOTEBOOK.name}")
    print(f"Body word count: {body_word_count()}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
