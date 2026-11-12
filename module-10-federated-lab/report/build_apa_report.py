"""Build the Module 10 lab report as an APA 7 student paper (HTML -> PDF via headless Chrome).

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
TITLE = "Federated Learning Without Sharing Data: FedAvg Across Five Non-IID MNIST Clients"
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
pct = lambda v, d=1: f"{100 * v:.{d}f}%"
FED = {int(k): v for k, v in S["federated"].items()}
CEN = {int(k): v for k, v in S["centralized"].items()}
IID = S["federated_iid"]
P = S["perf"]
CLIENTS = list(S["client_samples"])
R = CFG["rounds"]
fed_acc, cen_acc, iid_acc = P["Global test set"]["federated"], P["Global test set"]["centralized"], IID[-1]
loc_acc = P["Global test set"]["local-only on global test"]
cl = {c: P[c]["federated"] for c in CLIENTS}
lo_c, hi_c = min(cl, key=cl.get), max(cl, key=cl.get)
PD = {int(k): v for k, v in S["per_digit"].items()}
worst_d = min(PD, key=lambda d: PD[d]["federated"])
best_round = max(range(1, R + 1), key=lambda r: FED[r]["global accuracy"])
monotone = all(FED[r]["global accuracy"] > FED[r - 1]["global accuracy"] for r in range(1, R + 1))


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
Hospitals, banks and device makers often want a shared model but cannot pool their data. Federated learning lets each party train locally and share only model parameters. This lab simulated that setting on MNIST and measured what privacy costs in accuracy.
"""

METHOD = f"""
MNIST (LeCun et al., 1998) was loaded through *tf.keras* and scaled to [0, 1]. The 60,000 training images were split across {CFG['n_clients']} simulated clients in the non-IID way the brief specifies: Client 1 held digits 0 and 1, Client 2 digits 2 and 3, and so on, between {min(S['client_samples'].values()):,} and {max(S['client_samples'].values()):,} images each. Each client kept its data inside its own object and exposed only operations that return weights, a sample count or a score. Every model used the brief's architecture, Dense(128, ReLU), Dropout(0.2) and Dense(10, softmax), with {S['n_params']:,} parameters.

The server initialized one set of global weights and sent identical copies to all clients. In each of {R} rounds, every client trained for {CFG['local_epochs']} epochs on its own data with stochastic gradient descent (learning rate {CFG['learning_rate']}), returned its weights, and the server combined them with Federated Averaging (FedAvg; McMahan et al., 2017), weighting each client by its number of training images. A logging function checked every message for anything other than weight tensors. All models used stochastic gradient descent with the same settings, from a single seed. For comparison, a centralized model with the same architecture and initial weights trained on all data pooled for {R * CFG['local_epochs']} epochs, the same number of passes, and one local-only model per client trained on its own data alone. A reference FedAvg run with an even IID split separated the cost of federation from the cost of the non-IID data.
"""

RESULTS = f"""
After {R} rounds, the federated model reached {pct(fed_acc)} accuracy on the 10,000-image test set (macro-F1 {S['cls']['federated']['F1']:.3f}), against {pct(cen_acc)} for the centralized model (Table 1; Figure 1). Its accuracy rose from {pct(FED[1]['global accuracy'])} after round 1{" and was still climbing at round " + str(R) if monotone else f", peaking at {pct(FED[best_round]['global accuracy'])} in round {best_round}"}. The IID reference reached {pct(iid_acc)}, so most of the {100 * (cen_acc - fed_acc):.1f}-point gap came from the non-IID split, not from federation itself. With two digits per client, each client's local epochs pull the model towards its own classes and the client updates diverge, so their average is a weaker model (Zhao et al., 2018).

On each client's own test digits, the federated model ranged from {pct(cl[lo_c])} ({lo_c}) to {pct(cl[hi_c])} ({hi_c}), and its weakest digit overall was {worst_d} ({pct(PD[worst_d]['federated'])}; Table 2; Figure 2). The local-only models were better than the federated model on their own two digits (at least {pct(min(P[c]['local-only (own model)'] for c in CLIENTS), 2)}) but averaged {pct(loc_acc)} on the full test set, since each knows only two classes.
"""

ANALYSIS = f"""
Privacy held throughout the protocol. The server received {S['messages']} messages, each containing exactly {S['n_params']:,} parameters and a sample count, and none containing an image or label. The client interface returned only weights, counts and scores, no client held a reference to another client's data, and no image belonged to two clients. Over all rounds the clients sent {S['mb_weights_sent']:.0f} MB of weights and none of their raw data ({S['mb_raw']:.0f} MB). The isolation was simulated in one process; a real federation gets it from separate machines.

The trade-off is clear in Figure 3 and Table 3. Pooling data gives the best model but creates a single store whose breach exposes every organization. Keeping data entirely local is the most private option but gives a model that cannot recognize most inputs. Federated learning sits between them. With similar clients it matched centralized training within {100 * (cen_acc - iid_acc):.1f} points. With the brief's extreme non-IID split it lost {100 * (cen_acc - fed_acc):.1f} points, and each organization gained only on other organizations' digits: on its own digits, its local model was better.

The privacy protection is real but partial. Shared weights can still reveal training data through gradient inversion (Zhu et al., 2019), and a malicious client could poison the global model. A production federation should add secure aggregation, differential privacy and update screening, accepting some further accuracy loss, and should expect to need more rounds or drift-correcting methods when clients' data differ.
"""

REFERENCES = [
    "LeCun, Y., Bottou, L., Bengio, Y., &amp; Haffner, P. (1998). Gradient-based learning applied to document recognition. "
    "<i>Proceedings of the IEEE, 86</i>(11), 2278–2324. https://doi.org/10.1109/5.726791",
    "McMahan, H. B., Moore, E., Ramage, D., Hampson, S., &amp; Agüera y Arcas, B. (2017). Communication-efficient learning of "
    "deep networks from decentralized data. In A. Singh &amp; J. Zhu (Eds.), <i>Proceedings of the 20th International Conference "
    "on Artificial Intelligence and Statistics</i> (Vol. 54, pp. 1273–1282). PMLR. https://proceedings.mlr.press/v54/mcmahan17a.html",
    "Zhao, Y., Li, M., Lai, L., Suda, N., Civin, D., &amp; Chandra, V. (2018). <i>Federated learning with non-IID data</i> "
    "(arXiv:1806.00582). arXiv. https://doi.org/10.48550/arXiv.1806.00582",
    "Zhu, L., Liu, Z., &amp; Han, S. (2019). Deep leakage from gradients. In H. Wallach, H. Larochelle, A. Beygelzimer, "
    "F. d’Alché-Buc, E. Fox, &amp; R. Garnett (Eds.), <i>Advances in Neural Information Processing Systems 32</i> "
    "(pp. 14774–14784). Curran Associates. https://arxiv.org/abs/1906.08935",
]


def body_word_count() -> int:
    text = " ".join([INTRO, METHOD, RESULTS, ANALYSIS])
    return len(re.findall(r"\S+", re.sub(r"[*]", "", text)))


TABLE1 = [[str(r), pct(FED[r]["global accuracy"]), pct(IID[r]), pct(CEN[r])] for r in range(0, R + 1)]
TABLE2 = [[c, ", ".join(str(2 * k + d) for d in (0, 1)), f"{S['client_samples'][c]:,}", pct(P[c]["federated"]),
           pct(P[c]["centralized"]), pct(P[c]["local-only (own model)"], 2), pct(P[c]["local-only on global test"])]
          for k, c in enumerate(CLIENTS)]
TABLE2.append(["Global test set", "0–9", "–", pct(fed_acc), pct(cen_acc), "–", pct(loc_acc)])
TABLE3 = [
    ["Centralized", "All raw data pooled", "Images and labels", pct(cen_acc), "Breach of the central store exposes all data"],
    ["Federated, IID reference", "None", f"Weights only ({S['mb_weights_sent']:.0f} MB)", pct(iid_acc), "Inference from shared weights"],
    ["Federated, non-IID (brief)", "None", f"Weights only ({S['mb_weights_sent']:.0f} MB)", pct(fed_acc), "Inference from shared weights"],
    ["Local-only (mean of 5)", "None", "Nothing", pct(loc_acc), "None from sharing"],
]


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
  .figure img {{ max-width: 100%; max-height: 6.4in; display: block; margin: 0.15in auto; }}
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

<h1>Privacy and Trade-Off Analysis</h1>
{paras(ANALYSIS)}

<section class="refs">
  <h1>References</h1>
  {refs_html}
</section>

<section class="float-page">
{table(1, "Global Test Accuracy After Each Communication Round",
       ["Round", "Federated, non-IID (brief)", "Federated, IID reference", "Centralized"], TABLE1,
       f"All 10,000 test images. Round 0 is the shared initial model. One round equals {CFG['local_epochs']} epochs of training, "
       f"so the centralized column is measured every {CFG['local_epochs']} epochs.")}
{table(2, "Accuracy on Each Client's Test Digits and on the Global Test Set",
       ["Client", "Digits", "Training images", "Federated", "Centralized", "Local-only (own digits)", "Local-only (global test)"],
       TABLE2,
       "Each client's test set is the MNIST test images of its two digits. Local-only models were trained for "
       f"{R * CFG['local_epochs']} epochs on one client's data alone.")}
</section>
<section class="float-page">
{table(3, "Privacy-Utility Trade-Off",
       ["Approach", "Raw data leaving clients", "What is shared", "Global test accuracy", "Main privacy risk"], TABLE3,
       f"Weight volume is the total sent by all five clients over all rounds (float32). The raw data kept by the clients total {S['mb_raw']:.0f} MB as uint8.")}
{figure(1, "Global Test Accuracy per Round and Accuracy on Each Client's Digits", FIGS["fig_convergence"],
        "Top: federated (non-IID and IID reference) versus centralized training. Bottom: the federated global model on each "
        "client's own test digits.")}
</section>
<section class="float-page">
{figure(2, "Per-Client and Global Accuracy of the Federated, Centralized and Local-Only Models", FIGS["fig_clients"],
        "Bar labels are percentages rounded to whole numbers. For the global test set, the local-only bar is the mean of the five local models.")}
</section>
<section class="float-page">
{figure(3, "Accuracy Against Privacy Protection", FIGS["fig_tradeoff"],
        "Approaches ordered by how much data leaves the clients. Both federated runs share only weights.")}
</section>
</body></html>"""


def main() -> None:
    html_path = HERE / "Module10_Lab_Report_APA.html"
    html_path.write_text(build_html(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={OUT_PDF}", html_path.as_uri()],
                   check=True, capture_output=True)
    print(f"Source notebook: {NOTEBOOK.name}")
    print(f"Body word count: {body_word_count()}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
