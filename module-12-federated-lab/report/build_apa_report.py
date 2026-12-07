"""Build the Module 12 lab report as an APA 7 student paper (HTML -> PDF via headless Chrome).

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
TITLE = "Training a Shared Model Without Sharing Data: FedAvg With Secure Aggregation Across Five Organizations"
AUTHOR = "Ruthvik Nath Bandari"
AFFILIATION = "Northeastern University"
COURSE = "AAI6680: AI for Cybersecurity"
INSTRUCTOR = "Mimoza Dimodugno, PhD"
DUE_DATE = "December 6, 2026"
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
pct = lambda v, d=1: f"{100 * v:.1f}%"
nz = lambda v: f"{v:.3f}".replace("0.", ".", 1)
FED, IID, CEN = S["fed"], S["iid"], S["central"]
P, PV = S["perf"], S["privacy"]
R = CFG["rounds"]
fed, iid, cen = FED[-1], IID[-1], CEN[-1]
loc = P["Full test set"]["local-only on full test set"]
CL = [c for c in P if c != "Full test set"]
cl = {c: P[c]["federated"] for c in CL}
lo, hi = min(cl, key=cl.get), max(cl, key=cl.get)
PD = {int(k): v for k, v in S["per_digit"].items()}
wd = min(PD, key=PD.get)
rising = FED[-1] > FED[-2]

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
Banks, hospitals and device makers each hold data that would make a better shared model, yet privacy law and competition stop them from pooling it. Federated learning sends the model to the data instead. This lab tested how much accuracy that costs and how well the data stay private.
"""

METHOD = f"""
MNIST (LeCun et al., 1998) was loaded with *tf.keras* and split across five simulated organizations in the brief's non-IID pattern: Client 1 held only digits 0 and 1, Client 2 digits 2 and 3, and so on ({min(v['train'] for v in S['split'].values()):,}–{max(v['train'] for v in S['split'].values()):,} images each). Each client kept its images in private attributes and exposed one operation, a local update returning model weights and a sample count. All models shared one architecture, Dense(128, ReLU), Dropout(0.2) and Dense(10, softmax), with {S['n_params']:,} parameters, and plain SGD (learning rate {CFG['lr']}).

The server initialized the weights once and sent every client the same copy. In each of {R} rounds the clients trained {CFG['local_epochs']} epochs locally and the server combined their weights by sample-weighted Federated Averaging (FedAvg; McMahan et al., 2017). Messages passed through a simplified secure-aggregation step (Bonawitz et al., 2017): pairwise random masks hid each client's update but cancelled in the sum. For comparison, a centralized model trained {R * CFG['local_epochs']} epochs on pooled data, each client trained a local-only model, and the federated run was repeated with IID clients.
"""

RESULTS = f"""
FedAvg reached {pct(fed)} test accuracy after {R} rounds (macro-F1 {nz(S['macro_f1'])}), against {pct(cen)} for centralized training (Figure 1){"; it was still improving at the last round" if rising else ""}. With IID clients it reached {pct(iid)}, {100 * (cen - iid):.1f} points below centralized, so the non-IID split, not federation, caused {'most' if (cen - iid) < (cen - fed) / 2 else 'part'} of the {100 * (cen - fed):.1f}-point gap: three local epochs on two digits pull each client's weights apart, and their average is weaker. On each client's own digits the federated model scored {pct(cl[lo])} ({lo}) to {pct(cl[hi])} ({hi}; Table 1); digit {wd} was hardest ({pct(PD[wd])}). Local-only models scored at least {pct(S['local_own_min'])} on their own digits but {pct(loc)} on the full test set.

The server received {PV['messages']} messages (five clients × {R} rounds), all masked parameter arrays with a sample count{", none shaped like images" if PV['image_like'] == 0 else ""}. One masked message correlated r = {f"{PV['corr']:+.3f}".replace("0.", ".").replace("-", "−")} with the client's real update, yet the masked sum matched plain FedAvg up to floating-point rounding (Figure 2). No client's public interface returns images or labels, though Python privacy is a convention, so this isolation is simulated; each of the {PV['disjoint']:,} training images belonged to one client only.
"""

ANALYSIS = f"""
Table 2 and Figure 3 set out the trade-off. Pooling the data maximizes accuracy but places every record on one server, a single breach target. Keeping data local is most private but yields models that cannot recognize other organizations' classes. Federated learning sits between them, and secure aggregation moved it further toward privacy at no measured cost in accuracy, because the masks cancel up to floating-point rounding. Adding noise to the aggregate, as differential privacy does, would protect the final model too, at a measured price: accuracy fell from {pct(S['noise']['0'])} to {pct(S['noise']['0.01'])} and {pct(S['noise']['0.03'])} as the noise grew (Figure 3). What federation costs depends on how different the participants are: {100 * (cen - iid):.1f} points when their data resemble each other, {100 * (cen - fed):.1f} under the brief's split.

The protection has limits. The isolation here is simulated inside one Python process; real deployments rely on separate machines and authenticated channels. Secure aggregation hides individual updates, which can otherwise reveal training images (Zhu et al., 2019), but the final model can still leak through model-inversion attacks (Fredrikson et al., 2015), and a malicious client could poison the average. A production system should therefore add differential privacy, robust aggregation and more rounds or drift correction when organizations' data differ this much.
"""

REFERENCES = [
    "Bonawitz, K., Ivanov, V., Kreuter, B., Marcedone, A., McMahan, H. B., Patel, S., Ramage, D., Segal, A., &amp; Seth, K. (2017). "
    "Practical secure aggregation for privacy-preserving machine learning. In <i>Proceedings of the 2017 ACM SIGSAC Conference on "
    "Computer and Communications Security</i> (pp. 1175–1191). ACM. https://doi.org/10.1145/3133956.3133982",
    "Fredrikson, M., Jha, S., &amp; Ristenpart, T. (2015). Model inversion attacks that exploit confidence information and basic "
    "countermeasures. In <i>Proceedings of the 22nd ACM SIGSAC Conference on Computer and Communications Security</i> "
    "(pp. 1322–1333). ACM. https://doi.org/10.1145/2810103.2813677",
    "LeCun, Y., Bottou, L., Bengio, Y., &amp; Haffner, P. (1998). Gradient-based learning applied to document recognition. "
    "<i>Proceedings of the IEEE, 86</i>(11), 2278–2324. https://doi.org/10.1109/5.726791",
    "McMahan, H. B., Moore, E., Ramage, D., Hampson, S., &amp; Agüera y Arcas, B. (2017). Communication-efficient learning of "
    "deep networks from decentralized data. In A. Singh &amp; J. Zhu (Eds.), <i>Proceedings of the 20th International Conference "
    "on Artificial Intelligence and Statistics</i> (Vol. 54, pp. 1273–1282). PMLR. https://proceedings.mlr.press/v54/mcmahan17a.html",
    "Zhu, L., Liu, Z., &amp; Han, S. (2019). Deep leakage from gradients. In H. Wallach, H. Larochelle, A. Beygelzimer, "
    "F. d’Alché-Buc, E. Fox, &amp; R. Garnett (Eds.), <i>Advances in Neural Information Processing Systems 32</i> "
    "(pp. 14774–14784). Curran Associates. https://arxiv.org/abs/1906.08935",
]


def body_word_count() -> int:
    return len(re.findall(r"\S+", re.sub(r"[*]", "", " ".join([INTRO, METHOD, RESULTS, ANALYSIS]))))


TABLE1 = [[c, ", ".join(str(d) for d in S["split"][c]["digits"]), f"{S['split'][c]['train']:,}", pct(P[c]["federated"]),
           pct(P[c]["centralized"]), pct(P[c]["local-only (own model)"]), pct(P[c]["local-only on full test set"])] for c in CL]
TABLE1.append(["Full test set", "0–9", "–", pct(fed), pct(cen), "–", pct(loc) + " (mean)"])
TABLE2 = [["Centralized", "All images and labels", "Every record", pct(cen)],
          ["FedAvg, plain", "None", "Each client's weights", pct(fed)],
          ["FedAvg + secure aggregation", "None", "Only the sum of weights", pct(fed)],
          ["FedAvg, IID clients (reference)", "None", "Only the sum of weights", pct(iid)],
          ["Local-only", "None", "Nothing", pct(loc)]]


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
<h1>Privacy-Utility Analysis</h1>
{paras(ANALYSIS)}
<section class="refs">
  <h1>References</h1>
  {refs_html}
</section>
<section class="float-page">
{table(1, "Test Accuracy on Each Client's Digits and on the Full Test Set",
       ["Client", "Digits", "Training images", "Federated", "Centralized", "Local-only (own digits)", "Local-only (full test set)"],
       TABLE1, f"Local-only models trained {R * CFG['local_epochs']} epochs on one client's data alone.")}
{table(2, "Privacy-Utility Trade-Off",
       ["Approach", "Raw data leaving clients", "What the server sees", "Test accuracy"], TABLE2,
       "10,000 MNIST test images. Secure aggregation produced the same model as plain FedAvg because the masks cancel.")}
</section>
<section class="float-page">
{figure(1, "Global Test Accuracy per Communication Round", FIGS["fig_convergence"],
        "The centralized model is scored every 3 epochs, the work of one federated round.")}
</section>
<section class="float-page">
{figure(2, "A Masked Message Compared With the Client's True Update", FIGS["fig_secagg"],
        "Each point is one parameter. No linear relation is visible (r ≈ 0), so a single masked message gives the server no usable view of the update. In this simulation the mask seeds come from a shared seed; the real protocol derives them by pairwise key agreement.")}
</section>
<section class="float-page">
{figure(3, "Accuracy Against Privacy Protection", FIGS["fig_tradeoff"],
        "Top: approaches ordered by privacy; squares are the same FedAvg with IID clients. Bottom: FedAvg with secure aggregation and Gaussian noise added to the global weights each round (not calibrated to a formal ε).")}
</section>
</body></html>"""


def main() -> None:
    html_path = HERE / "Module12_Lab_Report_APA.html"
    html_path.write_text(build_html(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={OUT_PDF}", html_path.as_uri()],
                   check=True, capture_output=True)
    print(f"Source notebook: {NOTEBOOK.name}")
    print(f"Body word count: {body_word_count()}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
