"""Build the Capstone 7 research report (HTML -> PDF via headless Chrome).

Every number and figure comes from an executed notebook: the cell tagged "summary" prints a JSON summary and the
cells tagged "fig_*" hold the figures, so pointing this script at the Colab-executed notebook produces a report that
matches that run exactly.

Usage:  python report/build_report.py [path/to/executed_notebook.ipynb]
Output: Bandari_Ruthvik_Nath_Capstone7_Report.pdf (project folder)
"""
import base64
import html
import json
import re
import subprocess
import sys
from pathlib import Path

TITLE = "Detecting Phishing Emails With Machine Learning: A Tuned, Threshold-Calibrated and Layered Detector"
AUTHOR = "Ruthvik Nath Bandari"
COURSE = "AAI6680: AI for Cybersecurity · Northeastern University"
INSTRUCTOR = "Mimoza Dimodugno, PhD"
DATE = "October 27, 2026"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOTEBOOK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Bandari_Ruthvik_Nath_Capstone7_Notebook.ipynb"
OUT_PDF = ROOT / "Bandari_Ruthvik_Nath_Capstone7_Report.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def load(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    summary, figs = None, {}
    for cell in nb["cells"]:
        tags = cell.get("metadata", {}).get("tags", [])
        if cell["cell_type"] != "code" or not tags:
            continue
        for out in cell.get("outputs", []):
            if tags[0] == "summary" and out.get("name") == "stdout":
                t = "".join(out["text"])
                summary = json.loads(t[t.index("{"):t.rindex("}") + 1])
            png = out.get("data", {}).get("image/png")
            if tags[0].startswith("fig_") and png:
                (HERE / f"{tags[0]}.png").write_bytes(base64.b64decode(png))
                figs[tags[0]] = HERE / f"{tags[0]}.png"
    if summary is None:
        sys.exit("No summary output: run the notebook to the end first.")
    return summary, figs


S, FIGS = load(NOTEBOOK)
pct = lambda v, d=1: f"{100 * v:.{d}f}%"
V, T, R = S["validation"], S["test"], S["robustness"]
FULL_V = next(v for k, v in V.items() if k.startswith("Full model"))
BASE_V = V["Baseline: TF-IDF + logistic regression (C=1)"]
TUNED_V = V["Tuned TF-IDF + logistic regression"]
T_BASE, T_FULL5 = T["Baseline @ 0.5"], T["Full model @ 0.5"]
T_FULL = next(v for k, v in T.items() if k.startswith("Full model @") and k != "Full model @ 0.5")
THR = S["threshold"]
ND, AT = R["Full model (no defense)"], R["Adversarial training"]
AVG, LAY, META = R["Averaging ensemble"], R["Layered ensemble (text OR URL/header)"], R["URL/header model alone"]
GW, OB, BOTH = "phishing caught: good-word (unseen)", "phishing caught: obfuscation (unseen)", "phishing caught: both (unseen)"
CS = S["cross_source"]
# recover the exact share from the count, so 4-decimal rounding in the summary cannot shift the last digit
cs_rate = lambda k: round(CS[k] * CS['Nazario emails (all unseen)']) / CS['Nazario emails (all unseen)']
PS = S["per_source"]
AT_WORD = "failed" if AT[GW] <= ND[GW] + 0.02 else "helped only a little"
_fp = [e["subject"] for e in S["errors"] if e["error"] == "false positive"][:2]
_fn = [e["subject"] for e in S["errors"] if e["error"] == "false negative"][:2]
quote = lambda xs: " and ".join(f'"{x[:50].strip()}"' for x in xs) or "none"
FP_SUBJ, FN_SUBJ = quote(_fp), quote(_fn)
n_legit_test = int(round(T_FULL["false positives"] / T_FULL["false-positive rate"])) if T_FULL["false-positive rate"] else 0


def md(text):
    t = html.escape(text, quote=False)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    return t


def paras(block):
    return "\n".join(f"<p>{md(p.strip())}</p>" for p in block.strip().split("\n\n"))


def bullets(items):
    return "<ul>" + "".join(f"<li>{md(i)}</li>" for i in items) + "</ul>"


def table(num, title, head, rows, note=""):
    body = "".join("<tr>" + "".join(f"<td>{md(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    n = f'<p class="note"><i>Note.</i> {md(note)}</p>' if note else ""
    return (f'<div class="tbl"><p class="cap"><b>Table {num}</b> <i>{md(title)}</i></p><table><thead><tr>'
            + "".join(f"<th>{md(h)}</th>" for h in head) + f"</tr></thead><tbody>{body}</tbody></table>{n}</div>")


def figure(num, title, key, note, width="100%"):
    return (f'<div class="fig"><p class="cap"><b>Figure {num}</b> <i>{md(title)}</i></p>'
            f'<img src="{FIGS[key].as_uri()}" style="width:{width}"><p class="note"><i>Note.</i> {md(note)}</p></div>')


# ---- 1 Problem ------------------------------------------------------------------------------------------------
PROBLEM = """
Phishing is a fraudulent email that impersonates a trusted sender (a bank, a supplier, an executive) to make the recipient click a malicious link, give up credentials or send money. It is the most reported cybercrime: the FBI received 191,561 phishing and spoofing complaints in 2025, and business email compromise alone cost victims US$3.05 billion (Federal Bureau of Investigation [FBI], 2026). For organizations the impact is stolen accounts, fraudulent payments, ransomware footholds and the cost of incident response. Traditional defenses fall short because they recognize what they have already seen: blocklists list a malicious link only after it is reported, and in one study caught fewer than 20% of phishing sites at hour zero, when they first appeared (Sheng et al., 2009), while hand-written rules break when attackers change a word or a domain. Machine learning improves detection by learning statistical patterns across the wording, links and sender details of millions of emails, scoring every new message in milliseconds, generalizing to messages it has never seen and adapting when it is retrained on new attacks.
"""
GOALS = [
    "**Goal:** a detector that flags phishing in incoming email with high recall while flagging no more than 0.25% of legitimate messages.",
    "**Scope:** English email text with sender and subject headers; links are analysed as text, not visited. Attachments, images and live sender authentication (SPF/DKIM/DMARC) are out of scope.",
    "**Deliverables:** a tuned and threshold-calibrated model, an evaluation with error analysis, a robustness test, and a reusable scoring function.",
]

# ---- 2 Research review ----------------------------------------------------------------------------------------
LIT = [
    ("Fette et al. (2007): PILFER",
     "≈860 phishing emails (Nazario corpus) and ≈6,950 legitimate emails (SpamAssassin, 2002–2003); body, headers and links",
     "Random forest on 10 hand-crafted features (IP-based links, link-text mismatch, HTML, number of links and domains, email age of linked domains)",
     "Accuracy 99.5%; false-positive rate 0.13%; false-negative rate 3.5% (≈96.5% recall); precision not reported",
     "Few, interpretable, cheap features / small, dated corpus; features hand-tuned to 2006 attacks"),
    ("Al-Subaiey et al. (2024)",
     "82,486 emails merged from six public corpora (Enron, Ling, CEAS, Nazario, Nigerian Fraud, SpamAssassin); sender, date, subject, body; 80/20 split",
     "TF-IDF and Word2Vec features with classical classifiers; best: TF-IDF + support vector machine; explainable-AI web application",
     "Accuracy 99.1%; precision 99%; recall 99%; F1 0.99",
     "Large, public, explainable and deployed / random split mixes corpora, so source artefacts can inflate scores; no adversarial testing"),
    ("Linh et al. (2026)",
     "17,538 emails from a public Kaggle dataset (6,558 phishing, 10,980 legitimate); email text only; 80/20 split",
     "Fine-tuned DistilBERT transformer benchmarked against naive Bayes, random forest, XGBoost, LSTM and BiLSTM",
     "Accuracy 98.63%; precision 98.86%; recall 98.95%; F1 98.91% (80/20 tables)",
     "Contextual language understanding, careful benchmark / text only (no URLs or headers); GPU cost; one dataset"),
]
RESEARCH = """
The three studies span two decades and three families of methods (Table 1). Fette et al. (2007) showed that a handful of structural features, especially about links, separate phishing from legitimate mail. Al-Subaiey et al. (2024) showed that plain TF-IDF with a linear classifier reaches about 99% on a large merged corpus, the same source used here, and added explanations for users. Linh et al. (2026) showed that a transformer reaches similar scores from text alone at a much higher compute cost. Two gaps motivate this project: none of the three tests what happens when the attacker adapts the email, and the near-perfect scores come from random splits of mixed corpora, which can hide source artefacts. This project therefore combines the TF-IDF approach with link and header features (following Fette et al.), removes source artefacts, tests on an unseen corpus and attacks its own model.
"""

# ---- 3 Data and features --------------------------------------------------------------------------------------
DATA = f"""
**Dataset.** The *Phishing Email Dataset* on Kaggle (Alam, 2024) merges six public corpora. I use the four that keep email headers: CEAS 2008 ({S['by_source']['CEAS 2008']:,} emails), SpamAssassin ({S['by_source']['SpamAssassin']:,}), Nigerian Fraud ({S['by_source']['Nigerian Fraud']:,}) and the Nazario phishing corpus ({S['by_source']['Nazario']:,}). After removing {S['n_empty']} empty bodies, {S['n_dups']} exact duplicates and {S['n_near_dups']:,} near-duplicates (the same template with different links, addresses or numbers), {S['n_clean']:,} emails remain: {S['n_phish']:,} phishing or malicious spam (label 1) and {S['n_legit']:,} legitimate (label 0). The positive class mixes credential phishing, advance-fee fraud and malicious spam, as labelled by the dataset authors.

**Preprocessing plan.** Subject and body are joined, Unicode-normalized, stripped of HTML and MIME encoding lines, lower-cased and cut at 5,000 characters. Links, email addresses and numbers become placeholder tokens, so the model learns that a link is present rather than memorizing one domain. Three fields were deliberately **excluded** because they identify the corpus rather than the attack: the recipient address (every Nazario email goes to one mailbox), the date (each corpus comes from a different year) and the names of the collecting mailboxes in the text. Without these exclusions a model can score highly by recognizing the archive. Body text can still carry residual corpus artefacts, such as the word "date" from forwarded headers or a recurring name, which the error examples in Table 5 show; this is one reason for the cross-corpus test in Section 6.
"""
FEATS = [
    ("Text content", "TF-IDF word 1–2-grams and character 3–5-grams of subject + body", "Phishing relies on persuasive language (urgency, credentials, money); character n-grams survive misspellings and look-alike letters", "Computed from the message alone; fast sparse vectors"),
    ("URLs", "Number of links and link domains, longest link, raw-IP links, '@' in a link, URL shorteners, risky TLDs, plain-http links", "The link is the payload of most phishing; disguised or raw-IP links are classic signs (Fette et al., 2007)", "Parsed from the body with regular expressions; no need to visit the site"),
    ("Headers", "Free-mail sender, digits in the sender address, missing display name, email address in the display name, risky sender TLD, subject length, capitals, urgency words, Re:/Fwd: prefix", "Attackers spoof names and use throwaway domains; replies and forwards are typical of real conversations", "Available on every email at the gateway, before the user opens it"),
    ("Metadata / behaviour", "HTML body, exclamation marks, urgency, credential and money-word counts, body length", "Capture the call to action and the pressure tactic independent of exact wording", "Cheap counts; robust to rewording that keeps the intent"),
]

# ---- 4 Ethics ---------------------------------------------------------------------------------------------------
ETHICS = f"""
**False positives.** A legitimate email that is quarantined is a missed invoice, a delayed contract or a customer complaint that nobody answers; finance and HR messages, which use the same vocabulary as fraud (payment, account, password), are most at risk. Frequent false alarms also train users to ignore warnings and push IT to switch the filter off. **False negatives** let a real attack reach the inbox, where one click can cost far more. The two errors therefore have to be traded consciously, not left at a default 0.5 threshold.

**Strategies to minimize false positives.** (1) Choose the threshold for a false-positive budget: here, at most 0.25% of legitimate validation emails flagged. (2) Quarantine with a one-click release instead of deleting, and use a softer warning banner for medium scores. (3) Allow-list verified partners and internal senders, combined with sender authentication. (4) Route uncertain scores to a human analyst. (5) Retrain on user-reported false positives.

**The precision-recall trade-off.** Raising the threshold from 0.5 to {THR:.3f} cut validation false positives from {S['threshold_table']['0.5']['false positives']} to {next(v['false positives'] for k, v in S['threshold_table'].items() if abs(float(k) - THR) < 0.001)} while recall fell from {pct(S['threshold_table']['0.5']['recall'], 2)} to {pct(next(v['recall'] for k, v in S['threshold_table'].items() if abs(float(k) - THR) < 0.001), 2)}: a few more phishing emails are missed so that far fewer real emails are blocked, and the layered defenses (user training, link sandboxing, reporting) are relied on to catch the rest.

**Privacy and fairness.** Email is personal data. The model should run inside the organization's mail gateway so content never leaves it, keep only scores and features rather than message bodies, limit who can read quarantined mail, and state the processing in the privacy notice under laws such as the GDPR. Because the training data is old and English-language, the model may flag non-native English or unusual business styles more often; false-positive rates should be monitored by department and language, and every decision should be explainable, which the linear model supports by listing the words and signals that raised the score.
"""

# ---- 5 Model ----------------------------------------------------------------------------------------------------
cmp_rows = [(k.replace("Full model: word + char TF-IDF + URL/header features (LR, C=", "Full model (LR, C=").replace("Baseline: ", ""),
             f"{v['precision']:.4f}", f"{v['recall']:.4f}", f"{v['F1']:.4f}", f"{v['PR-AUC']:.4f}", f"{int(v['false positives'])}")
            for k, v in V.items()]
MODEL = f"""
**Baseline.** TF-IDF word unigrams and bigrams (terms in at least three emails, sublinear term frequency) feed an L2-regularized logistic regression with C = 1. On the validation set it reached F1 {BASE_V['F1']:.4f} with {BASE_V['false positives']} false positives (Table 3).

**Tuning.** A grid search with 5-fold stratified cross-validation on the training set ({S['n_grid']} settings) chose n-grams {tuple(S['best_params']['ngram_range'])}, minimum document frequency {S['best_params']['min_df']} and C = {S['best_params']['C']:g} (cross-validated PR-AUC {S['cv_best_prauc']:.4f}). This raised validation F1 to {TUNED_V['F1']:.4f} and cut false positives from {BASE_V['false positives']} to {TUNED_V['false positives']}.

**Algorithm comparison and final model.** Complement naive Bayes, a calibrated linear SVM and a *full model* (logistic regression on word TF-IDF + character n-grams + the {S['n_features']} URL/header/behaviour features, C = {S['full_C']} chosen on validation) were compared. {len(S['tied_models'])} models were within 0.0005 of the best validation PR-AUC ({max(v['PR-AUC'] for v in V.values()):.4f}), so their differences are within noise. Among them I chose the full model as a design preference, not a measured win: it is the only one that also uses link and sender evidence, which proved valuable under attack (Section 6), and its weights explain each decision. On the test set it improved on the baseline from F1 {T_BASE['F1']:.4f} to {T_FULL5['F1']:.4f} and from {int(T_BASE['false positives'])} to {int(T_FULL5['false positives'])} false positives at the default threshold.
"""

# ---- 6 Evaluation ----------------------------------------------------------------------------------------------
METHOD = f"""
**Split.** After deduplication, the {S['n_clean']:,} emails were split 70/15/15, stratified by label and source: {S['n_train']:,} for training and cross-validated tuning, {S['n_val']:,} for comparing models and choosing the threshold, and {S['n_test']:,} held out until the end. A second test retrains the final pipeline without any Nazario emails and scores all of them, measuring generalization to a phishing corpus the model has never seen.

**Metrics.** Precision (how many flagged emails are really phishing) is the false-positive guard; recall (how much phishing is caught) is the security goal; F1 summarizes both at one threshold; PR-AUC and ROC-AUC measure ranking quality across all thresholds. PR-AUC was used for tuning because it focuses on the positive class, and the false-positive rate is reported because it is what users experience. Accuracy alone is avoided because it hides which kind of error is made.
"""
thr_rows = [(f"{float(k):g}" + (" (chosen)" if abs(float(k) - THR) < 0.001 else ""), f"{v['precision']:.4f}", f"{v['recall']:.4f}",
             f"{v['false-positive rate']:.4f}", int(v['false positives']), int(v['false negatives']))
            for k, v in sorted(S["threshold_table"].items(), key=lambda kv: float(kv[0]))]
RESULTS = f"""
**Threshold.** On the validation set, the threshold of {THR:.3f} (rounded to {THR:.2f} below) is the one that catches the most phishing while flagging at most 0.25% of legitimate email (Table 4; Figure 2). The cap holds exactly only on the data it was tuned on.

**Test results.** On the untouched test set at {THR:.2f}, the full model reached precision {T_FULL['precision']:.4f}, recall {T_FULL['recall']:.4f}, F1 {T_FULL['F1']:.4f}, ROC-AUC {T_FULL['ROC-AUC']:.4f} and PR-AUC {T_FULL['PR-AUC']:.4f}, with {int(T_FULL['false positives'])} false positives (a {pct(T_FULL['false-positive rate'], 2)} false-positive rate, against the 0.25% validation cap) and {int(T_FULL['false negatives'])} missed phishing emails among the {S['n_test']:,} test emails (Figure 3). Compared with the default 0.5, the calibrated threshold cut test false positives from {int(T_FULL5['false positives'])} to {int(T_FULL['false positives'])} at the cost of {int(T_FULL['false negatives']) - int(T_FULL5['false negatives'])} more misses. Phishing recall was {pct(PS['CEAS 2008']['phishing recall'])} on CEAS, {pct(PS['Nigerian Fraud']['phishing recall'])} on advance-fee fraud and {pct(PS['Nazario']['phishing recall'])} on Nazario credential phishing.

**Error examples.** Table 5 lists the highest-confidence mistakes. The false positives include {FP_SUBJ}; the false negatives include {FN_SUBJ}. Both kinds of error sit where legitimate bulk or automated mail and phishing written in plain language look alike, which is where sender authentication and link analysis in a full email gateway add value.

**Generalization.** With Nazario in training, {pct(PS['Nazario']['phishing recall'])} of its test emails were caught. Retrained without Nazario, the model caught only {pct(cs_rate('caught at chosen threshold'))} of the {CS['Nazario emails (all unseen)']:,} Nazario phishing emails at the chosen threshold ({pct(cs_rate('caught at 0.5'))} at 0.5). Much of the near-perfect in-distribution score therefore comes from learning each corpus's style rather than phishing in general, a risk that also applies to the random-split results in the literature; the model must be retrained on recent, local phishing.
"""
ROBUST = f"""
**Adversarial robustness.** Two cheap evasion attacks were applied to the test phishing (Figure 4). Disguising the 30 most phishing-like words with look-alike letters cost little ({pct(ND[OB])} still caught without any defense, against {pct(ND['phishing caught: clean'])} clean), because many other words, character n-grams and the URL and header features still match. Appending 40 legitimate-sounding words, the *good word attack* (Lowd & Meek, 2005), cut detection to {pct(ND[GW])}. Adversarial training on a broad pool of such words {AT_WORD} against an unseen word list ({pct(AT[GW])} caught), and averaging three models reached {pct(AVG[GW])}. A **layered ensemble** that flags an email when either the adversarially trained text model or a gradient-boosting model on URL and header features is confident caught {pct(LAY[GW])} under the attack and {pct(LAY[BOTH])} under both attacks, but nearly all of that came from the URL/header model, which caught {pct(META[GW])} on its own because it does not read the text; the layered ensemble flagged {pct(LAY['legit flagged (test FPR)'], 2)} of legitimate test mail ({'above' if LAY['legit flagged (test FPR)'] > 0.003 else 'within rounding of'} the 0.25% validation budget). The lesson is that a text classifier is not made robust by retraining alone; a second layer of link and sender evidence raised the attacker's cost, though an attacker who also changes links and sender details would weaken it.
"""
err_rows = [(e["error"], e["source"], f"{e['score']:.3f}", e["subject"][:46], e["pushed toward the wrong answer by"]) for e in S["errors"][:6]]

# ---- 7 Reproducibility / 8 Conclusion ------------------------------------------------------------------------
REPRO = f"""
All code is in one Google Colab notebook that downloads the dataset itself through `kagglehub` (no login). Every random step (data split, cross-validation folds, models, attack sampling) uses seed 42. The run that produced this report used Python {S['versions']['python']}, scikit-learn {S['versions']['scikit-learn']}, pandas {S['versions']['pandas']} and NumPy {S['versions']['numpy']}; `requirements.txt` lists tested version ranges for every package and `README.md` gives the setup steps. To reproduce: install the requirements (or open the notebook in Colab), choose *Run all*, and compare the printed summary with this report; the trained model is saved as `phishing_detector.joblib` and exposed through `predict_phishing(email_text, subject, sender)`, which validates its inputs, returns the probability, decision and top signals, and returns an error message instead of crashing.
"""
CONCLUSION = f"""
A tuned logistic regression on TF-IDF text, link and header features detects phishing in this dataset with F1 {T_FULL['F1']:.3f} while flagging {pct(T_FULL['false-positive rate'], 2)} of legitimate test mail, and it explains each decision. Two results matter more than that score: the model caught only {pct(CS['caught at chosen threshold'], 0)} of an unseen phishing corpus, and appending ordinary words defeated every text-only defense, while a layer built on links and headers held at {pct(LAY[GW], 0)}. A deployable phishing filter is therefore a layered system with a deliberately chosen threshold, human review of uncertain cases, privacy-preserving processing and continuous retraining, not a single accurate model.
"""

REFS = [
    "Al-Subaiey, A., Al-Thani, M., Alam, N. A., Antora, K. F., Khandakar, A., &amp; Uz Zaman, S. A. (2024). Novel interpretable and robust web-based AI platform for phishing email detection. <i>Computers and Electrical Engineering, 120</i>, Article 109625. https://doi.org/10.1016/j.compeleceng.2024.109625",
    "Alam, N. A. (2024). <i>Phishing email dataset</i> [Data set]. Kaggle. https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset",
    "Federal Bureau of Investigation. (2026). <i>2025 IC3 annual report</i>. Internet Crime Complaint Center. https://www.ic3.gov/AnnualReport/Reports/2025_IC3Report.pdf",
    "Fette, I., Sadeh, N., &amp; Tomasic, A. (2007). Learning to detect phishing emails. In <i>Proceedings of the 16th International Conference on World Wide Web</i> (pp. 649–656). ACM. https://doi.org/10.1145/1242572.1242660",
    "Linh, D. M., Chau, H. M., Thanh, L. H., Nguyen, N. T. B., &amp; Quy, L. D. (2026). DistilBERT for efficient and accurate email phishing detection: A benchmark against machine and deep learning models. <i>Ingénierie des Systèmes d’Information, 31</i>(3), 901–910. https://doi.org/10.18280/isi.310321",
    "Lowd, D., &amp; Meek, C. (2005). Good word attacks on statistical spam filters. In <i>Proceedings of the Second Conference on Email and Anti-Spam (CEAS 2005)</i>.",
    "Sheng, S., Wardman, B., Warner, G., Cranor, L. F., Hong, J., &amp; Zhang, C. (2009). An empirical analysis of phishing blacklists. In <i>Proceedings of the Sixth Conference on Email and Anti-Spam (CEAS 2009)</i>.",
]


def words():
    text = " ".join([PROBLEM, RESEARCH, DATA, ETHICS, MODEL, METHOD, RESULTS, ROBUST, REPRO, CONCLUSION] + GOALS)
    return len(re.findall(r"\S+", re.sub(r"[*]", "", text)))


def build():
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title><style>
@page {{ size: letter; margin: 0.8in 0.85in 0.8in;
        @bottom-center {{ content: counter(page); font: 9pt Georgia, serif; color: #555; }} }}
html {{ font: 10.5pt/1.38 Georgia, "Times New Roman", serif; color: #111; }}
body {{ margin: 0; }}
h1.title {{ font: bold 17pt/1.25 Georgia, serif; margin: 0 0 4pt; color: #0F1B2D; }}
.byline {{ font-size: 9.5pt; color: #444; margin: 0 0 10pt; padding-bottom: 8pt; border-bottom: 1.5px solid #0F1B2D; }}
h2 {{ font: bold 12.5pt Georgia, serif; color: #0F1B2D; margin: 12pt 0 4pt; break-after: avoid; }}
p {{ margin: 0 0 6pt; text-align: justify; hyphens: auto; }}
code {{ font-family: Menlo, Consolas, monospace; font-size: 8.8pt; }}
ul {{ margin: 0 0 6pt 16pt; padding: 0; }} li {{ margin-bottom: 2pt; }}
.tbl, .fig {{ break-inside: avoid; margin: 6pt 0 9pt; }}
.cap {{ font-size: 9.5pt; margin: 0 0 3pt; text-align: left; }}
.note {{ font-size: 8.5pt; color: #333; margin: 2pt 0 0; text-align: left; }}
table {{ width: 100%; border-collapse: collapse; font: 8.4pt/1.3 "Helvetica Neue", Arial, sans-serif; }}
th {{ text-align: left; border-top: 1.2px solid #000; border-bottom: 0.8px solid #000; padding: 3pt 4pt; font-weight: 600; }}
td {{ padding: 3pt 4pt; vertical-align: top; border-bottom: 0.4px solid #ccc; }}
tbody tr:last-child td {{ border-bottom: 1.2px solid #000; }}
img {{ display: block; margin: 2pt auto 0; }}
.refs p {{ text-indent: -0.4in; padding-left: 0.4in; text-align: left; font-size: 9.5pt; margin-bottom: 4pt; }}
.refs {{ break-before: page; }}
</style></head><body>
<h1 class="title">{html.escape(TITLE)}</h1>
<p class="byline">{html.escape(AUTHOR)} · {html.escape(COURSE)} · {html.escape(INSTRUCTOR)} · {html.escape(DATE)}</p>

<h2>1. Problem Definition</h2>
{paras(PROBLEM)}
{bullets(GOALS)}

<h2>2. Research Review</h2>
{table(1, "Three AI-Based Phishing Email Detection Methods Compared", ["Study", "Dataset (size, source, type)", "AI/ML technique", "Key results", "Strength / limitation"], LIT,
       "Results as reported by each study; Al-Subaiey et al. figures are from the arXiv version of the paper (arXiv:2405.11619).")}
{paras(RESEARCH)}

<h2>3. Data and Features</h2>
{paras(DATA)}
{table(2, "Selected Email Components, Rationale and Practicality", ["Component", "Features", "Why it signals phishing", "Why it is practical"], FEATS)}
{figure(1, "Average URL, Header and Body Features in Legitimate and Phishing Email", "fig_features", "Means over the cleaned dataset. Several header signals (digits in the sender address, '@' inside a link, urgent subject words) are several times more common in phishing; replies and forwards are far more common in legitimate mail.")}

<h2>4. Ethics: False Positives, False Negatives and Privacy</h2>
{paras(ETHICS)}

<h2>5. Model Building</h2>
{paras(MODEL)}
{table(3, "Validation Results by Model (Threshold 0.5)", ["Model", "Precision", "Recall", "F1", "PR-AUC", "False positives"], cmp_rows,
       f"Validation set of {S['n_val']:,} emails. LR = logistic regression.")}

<h2>6. Evaluation</h2>
{paras(METHOD)}
{table(4, "Threshold Analysis on the Validation Set (Full Model)", ["Threshold", "Precision", "Recall", "False-positive rate", "False positives", "False negatives"], thr_rows)}
{figure(2, "Precision-Recall Curves and the Effect of the Decision Threshold", "fig_threshold", f"Validation set. The red point and dashed line mark the chosen threshold of {THR:.2f}.")}
{paras(RESULTS)}
{figure(3, "Test-Set Confusion Matrices at the Default and the Chosen Threshold", "fig_confusion", f"Untouched test set of {S['n_test']:,} emails.", "84%")}
{table(5, "Examples of Test-Set Errors at the Chosen Threshold", ["Error", "Source", "Score", "Subject", "Pushed toward the wrong answer by"], err_rows,
       "Signals are words present in the email and URL/header features that fired, read from the logistic-regression weights.")}
{paras(ROBUST)}
{figure(4, "Detection of Test Phishing Under Evasion Attacks, by Defense", "fig_robust", "Every detector's threshold flags at most 0.25% of legitimate validation email. 'Unseen' attacks were not used to build the adversarial training data.")}

<h2>7. Reproducibility</h2>
{paras(REPRO)}

<h2>8. Conclusion</h2>
{paras(CONCLUSION)}

<section class="refs"><h2>References</h2>
{"".join(f"<p>{r}</p>" for r in REFS)}
</section>
</body></html>"""


def main():
    page = HERE / "Capstone7_Report.html"
    page.write_text(build(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={OUT_PDF}", page.as_uri()], check=True, capture_output=True)
    print(f"Source notebook: {NOTEBOOK.name}\nBody words: {words()}\nWrote {OUT_PDF}")


if __name__ == "__main__":
    main()
