"""Build the Module 11 lab report as an APA 7 student paper (HTML -> PDF via headless Chrome).

Every number and figure is read from an executed notebook: the cell tagged "summary" prints a JSON summary,
and cells tagged "fig_*" hold the figures. Pointing the script at the Colab-executed notebook therefore produces
a report that matches that run exactly.

Usage:  python report/build_apa_report.py [path/to/executed_notebook.ipynb]
Output: Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf (module folder)
"""
import base64
import html
import json
import math
import re
import subprocess
import sys
from pathlib import Path

# ---- TITLE PAGE (APA 7 student paper) ---------------------------------------------------------
TITLE = "Differential Privacy for Income Prediction: Laplace Noise, DP-SGD and Membership Inference"
AUTHOR = "Ruthvik Nath Bandari"
AFFILIATION = "Northeastern University"
COURSE = "AAI6680: AI for Cybersecurity"
INSTRUCTOR = "Mimoza Dimodugno, PhD"
DUE_DATE = "November 25, 2026"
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
EPS = CFG["epsilons"]
K = lambda e: f"{e:g}"
pct = lambda v, d=1: f"{100 * v:.{d}f}%"
nz = lambda v, d=3: f"{v:.{d}f}".replace("0.", ".", 1) if 0 <= v < 1 else f"{v:.{d}f}"   # APA: no leading zero
BASE, CAT, MAJ = S["baseline"], S["cat_only"], S["majority"]
IN = {e: S["input"][K(e)] for e in EPS + CFG["eps_context"]}
DP = {e: S["dpsgd"][K(e)] for e in EPS}
NP, CLIP = S["dpsgd"]["non-private"], S["dpsgd"]["clipping only"]
acc_in = {e: IN[e]["accuracy"]["mean"] for e in IN}
acc_dp = {e: DP[e]["accuracy"]["mean"] for e in EPS}
np_acc, clip_acc = NP["accuracy"]["mean"], CLIP["accuracy"]["mean"]
ST = {e: S["mia_stress"][K(e)] for e in EPS}
OV, SH = S["mia_stress"]["overfit, non-private"], S["mia_stress"]["short, non-private"]
mia_bound = lambda e: (math.exp(e) - 1 + 2 * CFG["delta"]) / (math.exp(e) + 1)
STAR, REC = S["eps_star"], S["recover_eps"]
REID, DIFF, COST = S["reid"], S["differencing"], S["cost"]
A, B = "attacker A: numeric only", "attacker B: numeric + categorical"
main_aucs = [v["AUC"] for v in S["mia_main"].values()]
main_in = S["mia_main_chance"]["AUC_lo"] <= min(main_aucs) and max(main_aucs) <= S["mia_main_chance"]["AUC_hi"]
gap = {e: np_acc - acc_dp[e] for e in EPS}
dp_adv = [ST[e]["advantage"] for e in EPS]
useful = [e for e in EPS if ST[e]["test accuracy"] > MAJ]
reidA_hits = max(round(REID[K(e)][A] * S["reid_targets"]) for e in EPS)
reidB = [REID[K(e)][B] for e in EPS]
in_lo, in_hi = min(acc_in[e] for e in EPS), max(acc_in[e] for e in EPS)
p_drop = NP["precision"]["mean"] - DP[0.5]["precision"]["mean"]
r_drop = NP["recall"]["mean"] - DP[0.5]["recall"]["mean"]
acct_ok = S["accountant_check_max_diff"] is not None and S["accountant_check_max_diff"] < 1e-4
if COST["small_gap"]:
    COST_TXT = "At ε ≥ 0.5 the gap was within run-to-run variation."
elif COST["noise_part"] <= 0.001:
    COST_TXT = f"A clipping-only network (no noise) gave {pct(clip_acc)}, so clipping caused this loss."
else:
    COST_TXT = (f"A clipping-only network gave {pct(clip_acc)}, so roughly {100 * COST['clip_part']:.1f} of the "
                f"{100 * COST['gap_upper']:.1f} points came from clipping.")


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
Census, payroll and customer records are valuable for training models and dangerous to leak. Differential privacy (DP) limits how much any model or release can reveal about one person. This lab applied it to income prediction and measured both the protection and its cost.
"""

METHOD = f"""
The Adult census data (Becker & Kohavi, 1996) were loaded with scikit-learn. After removing {S['data']['n_raw'] - S['data']['n_dedup']} duplicates, {S['data']['n_train']:,} records were used for training and {S['data']['n_test']:,} for testing. The five numeric attributes (age, education, weekly hours, capital gain and capital loss) were clipped to fixed bounds and scaled to [0, 1], so each has sensitivity 1 and a whole record has L1 sensitivity 5. A logistic regression on the original data set the utility benchmark.

Two DP pipelines were tested at the assigned budgets ε = 0.1, 0.5, 1 and 2, five runs each. In *input perturbation*, the Laplace mechanism (Dwork et al., 2006) added noise of scale 5/ε to every training record's numeric attributes before training a logistic regression; larger budgets (5–50) showed where it recovers. In *gradient perturbation*, DP-SGD (Abadi et al., 2016) trained a one-hidden-layer network on Poisson-sampled batches, clipping each record's gradient and adding Gaussian noise. A Rényi-DP accountant (Balle et al., 2020; Mironov et al., 2019) set the noise for each ε at δ = 10⁻⁵{", and matched Google's dp-accounting library" if acct_ok else ""}. Settings and the recommended ε were chosen on validation data. A loss-threshold membership inference attack (Shokri et al., 2017; Yeom et al., 2018), a linkage attack and a differencing attack then tested individual protection.
"""

RESULTS = f"""
The baseline reached {pct(BASE['accuracy'])} accuracy (F1 {nz(BASE['F1'])}), against {pct(MAJ)} for always predicting the majority class (Table 1; Figure 1). Input perturbation gave {pct(in_lo) if pct(in_lo) == pct(in_hi) else pct(in_lo) + "–" + pct(in_hi)} at every assigned budget, the same as dropping the numeric attributes ({pct(CAT['accuracy'])}): noise (SD {S['budget']['2']['age_sd']:.0f} years of age at ε = 2) erased them{f", and accuracy recovered only from ε = {REC:g} upward" if REC else ""}. DP-SGD reached {", ".join(f"{pct(acc_dp[e])} at ε = {e:g}" for e in EPS)}, against {pct(np_acc)} for the separately tuned non-private network. {COST_TXT} Recall for high earners fell from {nz(NP['recall']['mean'])} to {nz(DP[0.5]['recall']['mean'])} at ε = 0.5 and {nz(DP[0.1]['recall']['mean'])} at ε = 0.1{", more than precision did" if r_drop > p_drop else ", while precision fell more"}.

On the main models, membership-attack AUCs ({nz(min(main_aucs))}–{nz(max(main_aucs))}) stayed {"within" if main_in else "close to"} chance. On 1,000 records, an overfit network leaked clearly (advantage {nz(OV['advantage'])}), and a short non-private schedule still leaked {nz(SH['advantage'])} at {pct(SH['test accuracy'])} test accuracy. DP-SGD on that schedule cut the advantage to {nz(min(dp_adv))}–{nz(max(dp_adv))}, {"under every testable DP cap" if S['within_bound'] else "though not always under the DP cap"} (Table 2; Figure 2), but on so few records {("only ε = " + " and ".join(f"{e:g}" for e in useful) + " beat") if useful else "no budget beat"} the majority-class rate.

Without noise, an attacker who knew a target's numeric attributes found their row {pct(REID['no noise'][A])} of the time; in the noisy data, {"never" if reidA_hits == 0 else f"at most {reidA_hits} times in {S['reid_targets']}"}. But the categorical attributes stay in the clear: an attacker who also knew them still found {pct(min(reidB))}–{pct(max(reidB))} of targets, and their true income (Table 3; Figure 3). A differencing attack on a count of high earners succeeded {pct(DIFF['0.1']['success'])} of the time at ε = 0.1 and {pct(DIFF['2']['success'])} at ε = 2, against 100% without noise.
"""

ANALYSIS = f"""
The two pipelines protect different things. Input perturbation gives pure ε-DP for the numeric columns only; at the assigned budgets it destroys them while the categorical columns still re-identify people. DP-SGD protects whole records, including income{f", at a cost of {100 * gap[STAR]:.1f} points at ε = {STAR:g}" if STAR is not None and gap[STAR] > 0 else ""}. Measured attacks bound leakage from below; the guarantee bounds it from above: at ε = {(STAR or 1):g}, no membership attack can exceed an advantage of {nz(mia_bound(STAR or 1))} (Kairouz et al., 2015).

{f"I recommend DP-SGD at ε = {STAR:g}, the smallest assigned budget within one point of the non-private network on validation data, for a model shared outside the organization or used in credit decisions; larger budgets add little accuracy while weakening the guarantee." if STAR is not None else "No assigned budget kept DP-SGD within one point of the non-private network on validation data, so the budget must follow from how much accuracy the use case can lose."} Aggregate counts can be released with the Laplace mechanism at ε ≤ 0.5, which keeps a differencing attacker at {pct(DIFF['0.5']['success'])} or less with an error of about two people. Because ε adds up, one budget must cover every release about the same people (Dwork & Roth, 2014). The limits are a single dataset, one network architecture and settings tuned outside the privacy accounting.
"""

REFERENCES = [
    "Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., &amp; Zhang, L. (2016). Deep learning with "
    "differential privacy. In <i>Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security</i> "
    "(pp. 308–318). ACM. https://doi.org/10.1145/2976749.2978318",
    "Balle, B., Barthe, G., Gaboardi, M., Hsu, J., &amp; Sato, T. (2020). Hypothesis testing interpretations and Rényi "
    "differential privacy. In S. Chiappa &amp; R. Calandra (Eds.), <i>Proceedings of the Twenty Third International Conference "
    "on Artificial Intelligence and Statistics</i> (Vol. 108, pp. 2496–2506). PMLR. https://proceedings.mlr.press/v108/balle20a.html",
    "Becker, B., &amp; Kohavi, R. (1996). <i>Adult</i> [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20",
    "Dwork, C., McSherry, F., Nissim, K., &amp; Smith, A. (2006). Calibrating noise to sensitivity in private data analysis. "
    "In S. Halevi &amp; T. Rabin (Eds.), <i>Theory of cryptography</i> (pp. 265–284). Springer. https://doi.org/10.1007/11681878_14",
    "Dwork, C., &amp; Roth, A. (2014). The algorithmic foundations of differential privacy. <i>Foundations and Trends in "
    "Theoretical Computer Science, 9</i>(3–4), 211–407. https://doi.org/10.1561/0400000042",
    "Kairouz, P., Oh, S., &amp; Viswanath, P. (2015). The composition theorem for differential privacy. In F. Bach &amp; D. Blei "
    "(Eds.), <i>Proceedings of the 32nd International Conference on Machine Learning</i> (Vol. 37, pp. 1376–1385). PMLR. "
    "https://proceedings.mlr.press/v37/kairouz15.html",
    "Mironov, I., Talwar, K., &amp; Zhang, L. (2019). <i>Rényi differential privacy of the sampled Gaussian mechanism</i> "
    "(arXiv:1908.10530). arXiv. https://doi.org/10.48550/arXiv.1908.10530",
    "Shokri, R., Stronati, M., Song, C., &amp; Shmatikov, V. (2017). Membership inference attacks against machine learning "
    "models. In <i>2017 IEEE Symposium on Security and Privacy</i> (pp. 3–18). IEEE. https://doi.org/10.1109/SP.2017.41",
    "Yeom, S., Giacomelli, I., Fredrikson, M., &amp; Jha, S. (2018). Privacy risk in machine learning: Analyzing the connection "
    "to overfitting. In <i>2018 IEEE 31st Computer Security Foundations Symposium</i> (pp. 268–282). IEEE. "
    "https://doi.org/10.1109/CSF.2018.00027",
]


def body_word_count() -> int:
    text = " ".join([INTRO, METHOD, RESULTS, ANALYSIS])
    return len(re.findall(r"\S+", re.sub(r"[*]", "", text)))


def row(label, m, repeated=True):
    a = m["accuracy"]
    acc = f"{100 * a['mean']:.1f}% ± {100 * a['std']:.1f}" if isinstance(a, dict) else f"{100 * a:.1f}%"
    return [label, acc] + [nz(m[k]["mean"] if isinstance(m[k], dict) else m[k]) for k in ["precision", "recall", "F1", "ROC-AUC"]]


TABLE1 = [row("Baseline logistic regression", BASE), row("Non-private network", NP),
          row("Network, clipping only (no guarantee)", CLIP)]
TABLE1 += [row(f"Input perturbation, ε = {e:g}", IN[e]) for e in EPS]
TABLE1 += [row(f"DP-SGD, ε = {e:g}", DP[e]) for e in EPS]

TABLE2 = [["Overfit (400 epochs), non-private", "–", "–", pct(OV["test accuracy"]), nz(OV["AUC"]), nz(OV["advantage"])],
          ["Short schedule, non-private", "–", "–", pct(SH["test accuracy"]), nz(SH["AUC"]), nz(SH["advantage"])]]
TABLE2 += [[f"Short schedule, DP-SGD ε = {e:g}", f"{ST[e]['noise multiplier σ']:.1f}", nz(mia_bound(e)),
            pct(ST[e]["test accuracy"]), nz(ST[e]["AUC"]), nz(ST[e]["advantage"])] for e in EPS]

TABLE3 = [["No noise", "–", pct(REID["no noise"][A]), pct(REID["no noise"][B]), "100.0%", "–"]]
TABLE3 += [[f"{e:g}", f"{math.exp(e):.2f}", pct(REID[K(e)][A]), pct(REID[K(e)][B]), pct(DIFF[K(e)]["success"]),
            pct(DIFF[K(e)]["cap"])] for e in EPS]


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
  .figure img {{ max-width: 100%; max-height: 6.85in; display: block; margin: 0.15in auto; }}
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

<h1>Privacy Analysis and Recommendation</h1>
{paras(ANALYSIS)}

<section class="refs">
  <h1>References</h1>
  {refs_html}
</section>

<section class="float-page">
{table(1, "Income-Prediction Performance on the Test Set Across Privacy Budgets",
       ["Model", "Accuracy (mean ± SD)", "Precision", "Recall", "F1", "ROC-AUC"], TABLE1,
       f"{S['data']['n_test']:,} test records. Networks and private models are the mean of {CFG['repeats']} runs (accuracy "
       f"± one standard deviation). Precision, recall and F1 refer to the > $50K class; always predicting ≤ $50K gives "
       f"{pct(MAJ)} accuracy. Input perturbation adds Laplace noise to the five numeric attributes of the training data; "
       "DP-SGD adds noise to clipped gradients.")}
</section>
<section class="float-page">
{table(2, "DP-SGD Guarantee and Membership Inference on a Worst-Case Network",
       ["Model (1,000 training records)", "Noise σ", "DP cap on advantage", "Test accuracy", "Attack AUC", "Attack advantage"],
       TABLE2,
       f"Means of 3 runs with different records. The cap, (exp(ε) − 1 + 2δ)/(exp(ε) + 1) with δ = 10⁻⁵, is the largest "
       f"advantage any membership attack can have. Chance level: advantage about {nz(S['mia_stress_chance']['advantage'])}. "
       f"Always predicting ≤ $50K gives {pct(MAJ)} test accuracy.")}
{table(3, "Protection of Individual Records",
       ["ε", "exp(ε)", "Re-identified: numeric attributes known", "Re-identified: numeric and categorical known",
        "Differencing attack success", "DP cap on differencing"], TABLE3,
       f"Re-identification: share of {S['reid_targets']} known people whose row an attacker finds in the training data "
       "released with Laplace noise on the numeric attributes (ties split evenly). Differencing: share of correct income "
       "guesses from a noisy count of high earners (50% is a coin flip).")}
</section>
<section class="float-page">
{figure(1, "Accuracy and F1 Against the Privacy Budget for Both Pipelines", FIGS["fig_tradeoff"],
        f"Mean ± one standard deviation over {CFG['repeats']} runs. The shaded band marks the assigned budgets; larger "
        "ε values are shown for input perturbation only.")}
</section>
<section class="float-page">
{figure(2, "Membership Inference Against a Worst-Case Network With and Without DP-SGD", FIGS["fig_mia"],
        "Top: attack ROC curves (one run). Bottom: measured advantage and test accuracy (means of 3 runs) against the "
        "largest advantage the DP guarantee allows; the grey band is the 95% chance level.")}
</section>
<section class="float-page">
{figure(3, "Protection of Individual Records", FIGS["fig_individual"],
        "Top: share of 500 known people whose row an attacker finds in the released training data. Bottom: share of "
        "correct income guesses in a differencing attack on a noisy count, with the cap that ε-DP guarantees.")}
</section>
</body></html>"""


def main() -> None:
    html_path = HERE / "Module11_Lab_Report_APA.html"
    html_path.write_text(build_html(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={OUT_PDF}", html_path.as_uri()],
                   check=True, capture_output=True)
    print(f"Source notebook: {NOTEBOOK.name}")
    print(f"Body word count: {body_word_count()}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
