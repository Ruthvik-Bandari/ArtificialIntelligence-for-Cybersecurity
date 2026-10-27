"""Build the Capstone 7 notebook (cells defined here; executed with nbconvert or in Colab).

Usage:  python build_notebook.py
Output: Bandari_Ruthvik_Nath_Capstone7_Notebook.ipynb
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "Bandari_Ruthvik_Nath_Capstone7_Notebook.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s, tag=None):
    cell = nbf.v4.new_code_cell(s.strip("\n"))
    if tag:
        cell.metadata["tags"] = [tag]
    cells.append(cell)


md(r"""
# Capstone 7 · An AI Phishing Email Detector: Text, URL and Header Features, Tuned, Threshold-Calibrated and Hardened

**AAI6680: AI for Cybersecurity** · Ruthvik Nath Bandari · Northeastern University

This notebook is the implementation half of the capstone. It builds a phishing email detector from a public dataset,
tunes it, sets its decision threshold to keep false alarms rare, shows the mistakes it still makes, tests it against
evasion attacks, hardens it with adversarial training and an ensemble, and packages it as a function that scores any
email.

| Brief item | Section |
|---|---|
| Data, preprocessing and feature extraction (text, URLs, headers) | 1–3 |
| Baseline: TF-IDF + logistic regression | 4 |
| Hyperparameter tuning with cross-validation; algorithm comparison | 5 |
| Precision-recall curves and threshold analysis | 6 |
| Test-set evaluation: metrics, confusion matrix, error examples, cross-source check | 7 |
| Adversarial robustness: evasion attacks, adversarial training, ensemble defense | 8 |
| Deployment package: `predict_phishing()` with validation and error handling | 9 |
| Reproducibility: seeds, versions, steps | 0 and 10 |

**Run it:** *Runtime → Run all* in Google Colab (CPU is enough, about 10 minutes). The dataset downloads automatically.
""")

md(r"""
## 0 · Setup and reproducibility

All randomness is fixed with `SEED = 42` (NumPy, the data split, cross-validation folds and every model). The versions
printed below are the ones that produced the saved outputs; `requirements.txt` lists the version ranges this notebook
was built and tested with (Colab already provides every package).
""")

code(r'''
import html
import json
import re
import sys
import time
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import scipy
import sklearn
import joblib
from IPython.display import Markdown, display
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score, average_precision_score,
                             precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42
np.random.seed(SEED)
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.max_colwidth", 110)

VERSIONS = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__, "joblib": joblib.__version__}
print(VERSIONS)
''')

md(r"""
## 1 · Data

**Dataset.** [*Phishing Email Dataset*](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) on
Kaggle (Alam, 2024; CC BY-SA 4.0), compiled for Al-Subaiey et al. (2024). It
merges six public corpora. This project uses the **four that keep the email headers** (sender, receiver, date, subject,
body and a URL flag), because the rubric asks for text, URL *and* header features:

| Source | What it contains |
|---|---|
| CEAS 2008 challenge | real mailbox traffic, legitimate and spam/phishing |
| Nazario | a phishing-only corpus collected by Jose Nazario |
| Nigerian Fraud | advance-fee ("419") fraud emails |
| SpamAssassin | legitimate mailing-list mail and spam |

The label is 1 for phishing/spam (malicious) and 0 for legitimate. The Enron and Ling files are left out because they
have no headers.
""")

code(r'''
import kagglehub

data_dir = Path(kagglehub.dataset_download("naserabdullahalam/phishing-email-dataset"))
SOURCES = {"CEAS_08": "CEAS 2008", "Nazario": "Nazario", "Nigerian_Fraud": "Nigerian Fraud", "SpamAssasin": "SpamAssassin"}
frames = []
for fname, name in SOURCES.items():
    f = next(data_dir.rglob(f"{fname}.csv"))
    d = pd.read_csv(f, low_memory=False)
    d["source"] = name
    frames.append(d[["sender", "receiver", "date", "subject", "body", "urls", "label", "source"]])
raw = pd.concat(frames, ignore_index=True)
print(f"{len(raw):,} emails loaded")
pd.crosstab(raw["source"], raw["label"].map({0: "legitimate", 1: "phishing/spam"}), margins=True)
''')

md(r"""
### 1.1 Cleaning

* Missing subjects, senders and bodies become empty strings; emails with an empty body are dropped.
* **Duplicates** are dropped *before* splitting, so one email can never sit in both the training and the test set:
  exact copies here, and near-copies (the same template with different links, addresses or numbers) after the text
  is normalised in section 2.
* **Fields that would leak the source are not used.** The recipient address and the year identify the corpus rather
  than the attack (every Nazario email goes to `monkey.org`, CEAS mail to `ceas-challenge.cc`, SpamAssassin mail is from
  2002). A model given those fields would learn "which archive", not "which scam", so they are excluded.
""")

code(r'''
df = raw.copy()
for c in ["sender", "receiver", "subject", "body"]:
    df[c] = df[c].fillna("").astype(str)
n0 = len(df)
df = df[df["body"].str.strip().str.len() > 0]
n_empty = n0 - len(df)
n1 = len(df)
df = df.drop_duplicates(subset=["subject", "body"]).reset_index(drop=True)
n_dups = n1 - len(df)
print(f"Dropped {n_empty} empty bodies and {n_dups:,} duplicate emails → {len(df):,} emails "
      f"({df['label'].sum():,} phishing/spam, {(df['label'] == 0).sum():,} legitimate)")
for lab, name in [(0, "LEGITIMATE"), (1, "PHISHING")]:
    ex = df[df["label"] == lab].sample(1, random_state=3).iloc[0]
    print(f"\n--- {name} example ({ex['source']}) ---\nFrom: {ex['sender'][:70]}\nSubject: {ex['subject'][:90]}\n"
          f"{' '.join(ex['body'].split())[:300]} …")
''')

md(r"""
## 2 · Preprocessing and feature extraction

**Text (subject + body).** Unicode is normalised (NFKC), HTML tags and entities are removed, URLs and email addresses
are replaced by placeholder tokens (`urltoken`, `emailtoken`) so the model learns *that* a link is present rather than
memorising one domain, numbers become `numtoken`, the names of the collecting mailboxes and corpora (*monkey*, *jose*,
*ceas*, *spamassassin*…) are deleted because they reveal the source rather than the scam, text is lower-cased and very long emails are cut at 5,000 characters.
TF-IDF (word 1–2-grams; later also character 3–5-grams) turns the cleaned text into weighted term vectors.

**URL features** (from links in the raw body): number of links, distinct link domains, longest link, links to a raw IP
address, an `@` inside a link, URL shorteners, risky top-level domains and plain `http` links.

**Header and behavioural features** (sender and subject): free-mail sender, digits in the sender address, sender name
that contains a different email address, missing display name, risky sender TLD, subject length, capital letters and
urgency words in the subject, reply/forward prefix, and body-level signals (HTML, exclamation marks, urgency and
credential words, money words).
""")

code(r'''
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
TAG_RE = re.compile(r"<[^>]+>")
MIME_RE = re.compile(r"(?im)^(?:content-[\w-]+:.*|mime-version:.*|this is a multi-part message in mime format.*|--+[=_\w.-]{6,}.*)$")
CORPUS_WORDS = re.compile(r"\b(?:monkey|jose|nazario|ceas|spamassassin|taint)\b", re.I)   # mailbox/corpus names
FREE_MAIL = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "msn.com", "live.com", "mail.com",
             "yahoo.co.uk", "hotmail.co.uk", "ymail.com", "rediffmail.com", "gmx.com", "gmx.net", "mail.ru", "yandex.ru",
             "maktoob.com", "zoho.com", "protonmail.com", "icloud.com"}
RISKY_TLD = {"ru", "cn", "tk", "top", "xyz", "info", "biz", "click", "link", "work", "ml", "ga", "cf", "gq", "pw", "cc",
             "kr", "br", "in", "ws"}
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly", "tiny.cc"}
URGENT = ["urgent", "immediately", "suspend", "verify", "confirm", "expire", "limited time", "act now", "within 24",
          "final notice", "unusual activity", "locked", "security alert", "update your"]
CREDS = ["password", "login", "log in", "sign in", "account", "ssn", "social security", "credit card", "bank",
         "pin", "username", "billing"]
MONEY = ["$", "€", "£", "usd", "million", "dollars", "transfer", "wire", "lottery", "prize", "winner", "inheritance",
         "payment", "invoice"]


def clean_text(subject, body, max_chars=5000):
    t = unicodedata.normalize("NFKC", f"{subject} \n {body}")[:max_chars * 2]
    t = MIME_RE.sub(" ", t)                            # MIME boundaries and part headers are encoding noise
    t = html.unescape(TAG_RE.sub(" ", t))
    t = URL_RE.sub(" urltoken ", t)
    t = EMAIL_RE.sub(" emailtoken ", t)
    t = CORPUS_WORDS.sub(" ", t)
    t = re.sub(r"\d+", " numtoken ", t)
    return " ".join(t.lower().split())[:max_chars]


def host(url):
    u = re.sub(r"^(?:https?://)?(?:www\.)?", "", url.lower())
    return re.split(r"[/:?#]", u)[0]


def count_any(text, words):
    return sum(text.count(w) for w in words)


def features(sender, subject, body):
    links = URL_RE.findall(body)
    hosts = [host(u) for u in links]
    addr = (EMAIL_RE.findall(sender) or [""])[-1].lower()
    dom = addr.split("@")[-1] if "@" in addr else ""
    name = sender.split("<")[0].strip().strip('"') if "<" in sender else ""
    low_body, low_subj = body.lower(), subject.lower()
    letters = [c for c in subject if c.isalpha()]
    return {
        # URL features
        "n_urls": len(links), "n_url_domains": len(set(hosts)), "max_url_len": max(map(len, links), default=0),
        "url_ip": int(any(re.match(r"^\d{1,3}(\.\d{1,3}){3}$", h) for h in hosts)),
        "url_at": int(any("@" in u for u in links)), "url_shortener": int(any(h in SHORTENERS for h in hosts)),
        "url_risky_tld": int(any(h.rsplit(".", 1)[-1] in RISKY_TLD for h in hosts if "." in h)),
        "url_http_only": int(any(u.lower().startswith("http://") for u in links)),
        # header / behavioural features
        "sender_free_mail": int(dom in FREE_MAIL), "sender_digits": int(bool(re.search(r"\d{3,}", addr.split("@")[0]))),
        "sender_name_has_email": int("@" in name), "sender_no_name": int(name == ""),
        "sender_risky_tld": int(dom.rsplit(".", 1)[-1] in RISKY_TLD if dom else 0),
        "subject_len": len(subject), "subject_caps": sum(c.isupper() for c in letters) / max(len(letters), 1),
        "subject_urgent": count_any(low_subj, URGENT), "subject_re_fwd": int(bool(re.match(r"^\s*(re|fw|fwd)\s*:", low_subj))),
        # body signals
        "body_html": int(bool(TAG_RE.search(body))), "body_exclaim": body.count("!"),
        "body_urgent": count_any(low_body, URGENT), "body_creds": count_any(low_body, CREDS),
        "body_money": count_any(low_body, MONEY), "body_len": len(body),
    }


t0 = time.time()
df["text"] = [clean_text(s, b) for s, b in zip(df["subject"], df["body"])]
F = pd.DataFrame([features(se, su, bo) for se, su, bo in zip(df["sender"], df["subject"], df["body"])])
FEATURES = list(F.columns)
df = pd.concat([df, F], axis=1)
n2 = len(df)
df = df.drop_duplicates(subset="text").reset_index(drop=True)       # near-duplicates: identical after normalisation
n_near = n2 - len(df)
print(f"Dropped {n_near:,} near-duplicate emails (same normalised text) → {len(df):,} emails "
      f"({df['label'].sum():,} phishing/spam, {(df['label'] == 0).sum():,} legitimate)")
print(f"Preprocessed {len(df):,} emails in {time.time() - t0:.0f}s; {len(FEATURES)} URL/header/body features")
print("\nCleaned text example:\n", df.loc[df["label"] == 1, "text"].iloc[0][:300])
''')

code(r'''
compare = df.groupby("label")[FEATURES].mean().T
compare.columns = ["legitimate (mean)", "phishing (mean)"]
compare["ratio"] = compare["phishing (mean)"] / compare["legitimate (mean)"].replace(0, np.nan)
compare.sort_values("ratio", ascending=False).round(3)
''')

code(r'''
SHOW = {"url_at": "'@' inside a link", "sender_digits": "Digits in sender address", "sender_free_mail": "Free-mail sender",
        "sender_no_name": "Sender has no display name", "body_creds": "Credential words", "body_money": "Money words",
        "subject_urgent": "Urgent subject words", "subject_re_fwd": "Re:/Fwd: subject"}
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for ax, (col, title) in zip(axes.ravel(), SHOW.items()):
    m = df.groupby("label")[col].mean()
    ax.bar(["Legit", "Phish"], m.values, color=["#1E846F", "#C0392B"])
    for i, v in enumerate(m.values):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=11)
fig.suptitle("Average URL, header and body features: legitimate vs phishing", y=1.0)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_features.png", dpi=200, bbox_inches="tight"); plt.show()
''', tag="fig_features")

md(r"""
## 3 · Train / validation / test split

* **70% training** (model fitting and 5-fold stratified cross-validation for tuning),
* **15% validation** (comparing models and choosing the decision threshold),
* **15% test** (touched once, at the end).

The split is stratified by label *and* source, so every set keeps the same mix of corpora and classes.
""")

code(r'''
strat = df["label"].astype(str) + "_" + df["source"]
idx_train, idx_tmp = train_test_split(df.index, test_size=0.30, stratify=strat, random_state=SEED)
idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, stratify=strat[idx_tmp], random_state=SEED)
tr, va, te = df.loc[idx_train], df.loc[idx_val], df.loc[idx_test]
y_tr, y_va, y_te = tr["label"].values, va["label"].values, te["label"].values
print(f"train {len(tr):,} · validation {len(va):,} · test {len(te):,}")
print("phishing share:", {k: round(v["label"].mean(), 3) for k, v in [("train", tr), ("val", va), ("test", te)]})
''')

md(r"""
## 4 · Baseline: TF-IDF + logistic regression

The simplest credible text classifier: word unigrams and bigrams weighted by TF-IDF (terms in at least 3 emails,
sublinear term frequency), fed to an L2-regularised logistic regression with default `C = 1`.
""")

code(r'''
def scores(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"precision": precision_score(y, pred), "recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "false-positive rate": fp / (fp + tn), "false positives": int(fp), "false negatives": int(fn)}


baseline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True)),
    ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)),
])
t0 = time.time()
baseline.fit(tr["text"], y_tr)
p_base_va = baseline.predict_proba(va["text"])[:, 1]
results = {"Baseline: TF-IDF + logistic regression (C=1)": scores(y_va, p_base_va)}
print(f"Baseline trained in {time.time() - t0:.0f}s")
pd.DataFrame(results).T
''')

md(r"""
## 5 · Model optimisation

### 5.1 Hyperparameter tuning with 5-fold cross-validation

`GridSearchCV` searches the TF-IDF n-gram range, the minimum document frequency and the regularisation strength `C`,
using 5 stratified folds of the *training* set and **average precision (PR-AUC)** as the score, because the goal is to
rank phishing above legitimate mail across all thresholds.
""")

code(r'''
grid = GridSearchCV(
    Pipeline([("tfidf", TfidfVectorizer(sublinear_tf=True, max_features=100_000)),
              ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
    param_grid={"tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__min_df": [2, 5], "clf__C": [1, 10, 30]},
    scoring="average_precision", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1, refit=True)
t0 = time.time()
grid.fit(tr["text"], y_tr)
cv = pd.DataFrame(grid.cv_results_)[["params", "mean_test_score", "std_test_score"]].sort_values("mean_test_score", ascending=False)
print(f"Grid search ({len(cv)} settings × 5 folds) in {time.time() - t0:.0f}s; best: {grid.best_params_}, "
      f"CV PR-AUC {grid.best_score_:.4f}")
results["Tuned TF-IDF + logistic regression"] = scores(y_va, grid.predict_proba(va["text"])[:, 1])
cv.head(6)
''')

md(r"""
### 5.2 Algorithm comparison and richer features

Using the tuned vocabulary settings, three more models are compared on the validation set:

* **Complement Naive Bayes** (a classic spam filter),
* **Linear SVM** (calibrated with 3-fold sigmoid scaling so it outputs probabilities),
* **Full model:** logistic regression on word TF-IDF **plus character 3–5-gram TF-IDF** (robust to misspellings and
  obfuscation) **plus the 23 URL/header/body features** (log-scaled and standardised), with its own `C` chosen on the
  validation set from {1, 3, 10}.

**Selection.** If several models are within 0.0005 of the best validation PR-AUC, the differences are within noise,
so the choice is a design preference rather than a measured win: I keep the full model, because it is the only one that
also uses link and sender evidence (useful when wording is manipulated, section 8) and its weights explain every
decision. The table shows what that preference costs (for example, the SVM may have fewer validation false positives).
""")

code(r'''
best_ngram, best_mindf, best_C = (grid.best_params_[k] for k in ["tfidf__ngram_range", "tfidf__min_df", "clf__C"])
word_vec = TfidfVectorizer(ngram_range=best_ngram, min_df=best_mindf, max_features=100_000, sublinear_tf=True)
Xw_tr = word_vec.fit_transform(tr["text"]); Xw_va = word_vec.transform(va["text"]); Xw_te = word_vec.transform(te["text"])

nb = ComplementNB(alpha=0.3).fit(Xw_tr, y_tr)
results["Complement Naive Bayes"] = scores(y_va, nb.predict_proba(Xw_va)[:, 1])
svm = CalibratedClassifierCV(LinearSVC(C=0.5, random_state=SEED), cv=3).fit(Xw_tr, y_tr)
results["Linear SVM (calibrated)"] = scores(y_va, svm.predict_proba(Xw_va)[:, 1])

char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=150_000, sublinear_tf=True)
Xc_tr = char_vec.fit_transform(tr["text"]); Xc_va = char_vec.transform(va["text"]); Xc_te = char_vec.transform(te["text"])
scaler = StandardScaler().fit(np.log1p(tr[FEATURES]))
Xf = lambda d: csr_matrix(scaler.transform(np.log1p(d[FEATURES])))


def full_matrix(Xw, Xc, d):
    return hstack([Xw, Xc, Xf(d)]).tocsr()


X_tr_full, X_va_full, X_te_full = full_matrix(Xw_tr, Xc_tr, tr), full_matrix(Xw_va, Xc_va, va), full_matrix(Xw_te, Xc_te, te)
t0 = time.time()
full_candidates = {}
for c_ in [1, 3, 10]:
    m_ = LogisticRegression(C=c_, max_iter=3000, random_state=SEED).fit(X_tr_full, y_tr)
    full_candidates[c_] = (m_, scores(y_va, m_.predict_proba(X_va_full)[:, 1]))
FULL_C = max(full_candidates, key=lambda c_: (round(full_candidates[c_][1]["PR-AUC"], 4), full_candidates[c_][1]["F1"]))
full = full_candidates[FULL_C][0]
p_full_va = full.predict_proba(X_va_full)[:, 1]
results[f"Full model: word + char TF-IDF + URL/header features (LR, C={FULL_C})"] = scores(y_va, p_full_va)
print(f"Full model: C chosen {FULL_C} on validation; 3 fits in {time.time() - t0:.0f}s")
comparison = pd.DataFrame(results).T
best_prauc = comparison["PR-AUC"].max()
tied = comparison.index[comparison["PR-AUC"] >= best_prauc - 0.0005].tolist()
SELECTED = next((m for m in tied if m.startswith("Full model")), comparison["PR-AUC"].idxmax())
print("Within 0.0005 of the best validation PR-AUC:", tied)
print("Selected:", SELECTED)
comparison
''')

code(r'''
fig, ax = plt.subplots(figsize=(11, 4.2))
cmp_ = comparison[["precision", "recall", "F1", "PR-AUC"]]
cmp_.index = [i.split(":")[0] if i.startswith(("Baseline", "Full")) else i for i in cmp_.index]
cmp_.plot.barh(ax=ax, width=0.8, color=["#1F5FAD", "#1E846F", "#E0A100", "#9B1B12"])
ax.set(xlim=(max(0.0, cmp_.values.min() - 0.03), 1.0), xlabel="Validation score", title="Model comparison (validation set, threshold 0.5)")
ax.invert_yaxis(); ax.legend(loc="lower right", ncol=4, fontsize=9)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_models.png", dpi=200, bbox_inches="tight"); plt.show()
''', tag="fig_models")

md(r"""
## 6 · Threshold analysis: trading recall for fewer false positives

A false positive hides a real email from a colleague, customer or supplier, so the default 0.5 threshold is replaced by
one chosen on the **validation** set: the threshold that catches the most phishing while flagging **no more than 0.25% of
legitimate validation emails** (1 in 400). The cap is met exactly on validation only; section 7 shows the rate actually
achieved on the untouched test set, and the precision-recall curve and table show what the cap costs in missed phishing.
""")

code(r'''
TARGET_FPR = 0.0025


def fpr_threshold(y, p, cap=TARGET_FPR):
    """Smallest threshold whose false-positive rate on (y, p) is at most `cap` (i.e. maximum recall under the cap)."""
    legit = np.sort(p[y == 0])[::-1]
    k = int(np.floor(cap * len(legit)))            # number of legitimate emails we may flag
    return float(np.nextafter(legit[k], 1)) if k < len(legit) else 0.0


THRESHOLD = fpr_threshold(y_va, p_full_va)
s_ = scores(y_va, p_full_va, THRESHOLD)
print(f"Chosen threshold: {THRESHOLD:.3f} (validation FPR {s_['false-positive rate']:.4f}, precision {s_['precision']:.4f}, "
      f"recall {s_['recall']:.4f})")
prec, rec, thr = precision_recall_curve(y_va, p_full_va)

rows = []
for t in [0.3, 0.5, 0.7, 0.9, THRESHOLD]:
    s = scores(y_va, p_full_va, t)
    rows.append({"threshold": round(t, 3), **{k: s[k] for k in ["precision", "recall", "F1", "false-positive rate",
                                                                 "false positives", "false negatives"]}})
thr_table = pd.DataFrame(rows).drop_duplicates("threshold").sort_values("threshold").set_index("threshold")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for name, p in [("Baseline", p_base_va), ("Full model", p_full_va)]:
    pr, rc, _ = precision_recall_curve(y_va, p)
    ax[0].plot(rc, pr, label=f"{name} (PR-AUC {average_precision_score(y_va, p):.4f})")
ax[0].scatter([s_["recall"]], [s_["precision"]], color="#C0392B", zorder=5, label=f"chosen threshold {THRESHOLD:.2f}")
ax[0].set(xlabel="Recall (phishing caught)", ylabel="Precision", ylim=(0.9, 1.002), xlim=(0.5, 1.0),
          title="Precision-recall curves (validation)"); ax[0].legend(loc="lower left", fontsize=9)
ts = np.linspace(0.05, 0.99, 60)
ax[1].plot(ts, [precision_score(y_va, (p_full_va >= t).astype(int)) for t in ts], label="precision")
ax[1].plot(ts, [recall_score(y_va, (p_full_va >= t).astype(int)) for t in ts], label="recall")
ax[1].plot(ts, [((p_full_va >= t) & (y_va == 0)).sum() / (y_va == 0).sum() * 20 for t in ts], label="false-positive rate × 20")
ax[1].axvline(THRESHOLD, color="#C0392B", ls="--"); ax[1].set(xlabel="Decision threshold", title="Threshold impact (validation)")
ax[1].legend(fontsize=9)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_threshold.png", dpi=200, bbox_inches="tight"); plt.show()
thr_table
''', tag="fig_threshold")

md(r"""
## 7 · Final evaluation on the untouched test set
""")

code(r'''
p_te = full.predict_proba(X_te_full)[:, 1]
p_base_te = baseline.predict_proba(te["text"])[:, 1]
test_table = pd.DataFrame({"Baseline @ 0.5": scores(y_te, p_base_te), "Full model @ 0.5": scores(y_te, p_te),
                           f"Full model @ {THRESHOLD:.2f}": scores(y_te, p_te, THRESHOLD)}).T
pred_te = (p_te >= THRESHOLD).astype(int)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for a, (t, title) in zip(ax, [(0.5, "Threshold 0.5"), (THRESHOLD, f"Chosen threshold {THRESHOLD:.2f}")]):
    ConfusionMatrixDisplay(confusion_matrix(y_te, (p_te >= t).astype(int)), display_labels=["Legit", "Phish"]).plot(
        ax=a, cmap="Blues", colorbar=False, values_format=",")
    a.set_title(f"Full model, test set: {title}")
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_confusion.png", dpi=200, bbox_inches="tight"); plt.show()
per_source = te.assign(pred=pred_te).groupby("source").apply(
    lambda g: pd.Series({"emails": len(g), "phishing recall": g.loc[g.label == 1, "pred"].mean() if (g.label == 1).any() else np.nan,
                         "legit flagged (FPR)": g.loc[g.label == 0, "pred"].mean() if (g.label == 0).any() else np.nan}),
    include_groups=False)
t05, tch = test_table.iloc[1], test_table.iloc[2]
display(test_table)
display(Markdown(f"At the default 0.5 the full model makes {int(t05['false positives'])} false positives and "
                 f"{int(t05['false negatives'])} false negatives on the test set; at the chosen {THRESHOLD:.2f} it makes "
                 f"{int(tch['false positives'])} and {int(tch['false negatives'])}. The test false-positive rate is "
                 f"{tch['false-positive rate']:.2%} against the 0.25% validation cap."))
per_source
''', tag="fig_confusion")

md(r"""
### 7.1 Error examples: what the model still gets wrong

For each mistake the table shows the subject, the start of the body and the terms that pushed the score up (for a false
positive) or down (for a false negative), read from the logistic-regression weights.
""")

code(r'''
names = np.array(list(word_vec.get_feature_names_out()) + list(char_vec.get_feature_names_out()) + FEATURES)
coef = full.coef_[0]
n_word = len(word_vec.vocabulary_)


from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
EXPLAINABLE = [f for f in FEATURES if f not in {"body_len", "subject_len", "max_url_len", "subject_caps"}]
feat_start = len(names) - len(FEATURES)


def drivers(i, direction, k=4):
    """Words present in the email, and URL/header features that fired, that moved the score toward the wrong answer."""
    x = X_te_full[i].toarray().ravel()
    contrib = x * coef
    raw = te.iloc[i]
    out = []
    for j in (np.argsort(contrib)[::-1] if direction > 0 else np.argsort(contrib)):
        if (contrib[j] > 0) != (direction > 0) or len(out) == k:
            break
        if j < n_word and names[j] not in ENGLISH_STOP_WORDS:
            out.append(names[j])
        elif j >= feat_start and names[j] in EXPLAINABLE and raw[names[j]] > 0:
            out.append(names[j])
    return ", ".join(out) or "—"


te_pos = np.arange(len(te))
fp_i = te_pos[(pred_te == 1) & (y_te == 0)]
fn_i = te_pos[(pred_te == 0) & (y_te == 1)]
fp_i = fp_i[np.argsort(-p_te[fp_i])][:4]
fn_i = fn_i[np.argsort(p_te[fn_i])][:4]
err = pd.DataFrame([{"error": kind, "source": te.iloc[i]["source"], "score": round(p_te[i], 3),
                     "subject": te.iloc[i]["subject"][:60], "body start": " ".join(te.iloc[i]["body"].split())[:120],
                     "pushed toward the wrong answer by": drivers(i, +1 if kind == "false positive" else -1)}
                    for kind, ids in [("false positive", fp_i), ("false negative", fn_i)] for i in ids])
print(f"Test errors at the chosen threshold: {len(te_pos[(pred_te == 1) & (y_te == 0)])} false positives, "
      f"{len(te_pos[(pred_te == 0) & (y_te == 1)])} false negatives out of {len(te):,} emails")
err
''')

md(r"""
### 7.2 Does it generalise to a phishing corpus it has never seen?

The test set above shares sources with the training set. A harder check: retrain the same pipeline **without any
Nazario emails** (the only pure credential-phishing corpus) and measure how much Nazario phishing it still catches.
""")

code(r'''
no_naz = tr["source"] != "Nazario"
wv = TfidfVectorizer(ngram_range=best_ngram, min_df=best_mindf, max_features=100_000, sublinear_tf=True)
cv_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=150_000, sublinear_tf=True)
sc_ = StandardScaler().fit(np.log1p(tr.loc[no_naz, FEATURES]))
mk = lambda d, fit=False: hstack([wv.fit_transform(d["text"]) if fit else wv.transform(d["text"]),
                                  cv_.fit_transform(d["text"]) if fit else cv_.transform(d["text"]),
                                  csr_matrix(sc_.transform(np.log1p(d[FEATURES])))]).tocsr()
m_naz = LogisticRegression(C=best_C, max_iter=3000, random_state=SEED).fit(mk(tr[no_naz], fit=True), y_tr[no_naz.values])
naz_all = df[df["source"] == "Nazario"]
p_naz = m_naz.predict_proba(mk(naz_all))[:, 1]
cross_source = {"Nazario emails (all unseen)": len(naz_all), "caught at 0.5": float((p_naz >= 0.5).mean()),
                "caught at chosen threshold": float((p_naz >= THRESHOLD).mean())}
naz_in = per_source.loc["Nazario", "phishing recall"]
display(cross_source)
display(Markdown(f"**Interpretation.** When Nazario emails are in training, {naz_in:.1%} of the test ones are caught; "
                 f"when the corpus is unseen, only {cross_source['caught at 0.5']:.1%} at 0.5 and "
                 f"{cross_source['caught at chosen threshold']:.1%} at the chosen threshold (not re-tuned for this model). "
                 "Much of the near-perfect in-distribution score comes from learning each corpus's style, not phishing "
                 "in general, so the model must be retrained on recent, local phishing before deployment."))
''')

md(r"""
## 8 · Adversarial robustness: evasion attacks and defenses

Attackers adapt to filters. Two cheap, realistic text evasion attacks are applied to the phishing emails in the test set:

* **Obfuscation attack:** the 30 real words (no stop words or placeholder tokens) with the strongest phishing weight are
  disguised with digits or spaced-out letters (`click` → `cl1ck`, `c l i c k`), the trick spammers use against keyword
  filters. The words actually used are printed below.
* **Good-word attack:** 40 words with the strongest *legitimate* weight are appended to the email, diluting its score.

Each attack has a **seen** form (used to build the adversarial training data) and an **unseen** form the defenses never
trained on: obfuscation with look-alike Unicode letters (Cyrillic `а`, `е`, `о`, `р`, `с`) instead of digits, and good
words drawn from a *different* list (legitimate-weight ranks 41–120). Only the unseen results show real robustness.

Defenses:

1. **Adversarial training** — the training set is augmented with obfuscated copies and good-word copies of half the
   training phishing emails (labels unchanged); the appended good words come from a broad pool of 520 legitimate-leaning
   words (20–80 per email) that *excludes* the unseen test list. The full model is then retrained.
2. **Averaging ensemble** — the mean probability of three diverse models: the adversarially trained word+char+feature
   logistic regression, an adversarially trained character-only logistic regression (character n-grams survive
   obfuscation) and a gradient-boosting model on the URL/header features alone.
3. **Layered ensemble** — flag the email if **either** the adversarially trained text model **or** the URL/header
   model is confident (the maximum of the two probabilities). Appending words cannot lower the URL/header score, so
   this tests whether a second, non-text layer limits the good-word attack.

Every detector's threshold is re-set so that it flags at most 0.25% of legitimate validation emails, so the
comparison is at the same false-alarm budget. Note that the attacks change the email text only; the URL and header
features are computed from the original email, which is realistic for appended words but optimistic if an attacker
also changes links or sender details.
""")

code(r'''
rng = np.random.default_rng(SEED)
LEET = str.maketrans({"a": "@", "e": "3", "i": "1", "o": "0", "s": "5"})
word_names = word_vec.get_feature_names_out()
w_coef = full.coef_[0][:n_word]
uni = np.array([" " not in w and w.isalpha() and len(w) > 3 and not w.endswith("token") and w not in ENGLISH_STOP_WORDS
                for w in word_names])
TOP_PHISH = [word_names[j] for j in np.argsort(-w_coef) if uni[j]][:30]
legit_rank = [word_names[j] for j in np.argsort(w_coef) if uni[j]]
TOP_LEGIT, LEGIT_UNSEEN = legit_rank[:40], legit_rank[40:120]
LEGIT_TRAIN_POOL = legit_rank[:40] + legit_rank[120:600]          # broad pool for adversarial training, excludes the unseen list
HOMO = str.maketrans({"a": "а", "e": "е", "o": "о", "p": "р", "c": "с"})      # Cyrillic look-alikes


def obfuscate(text):
    for w in TOP_PHISH:
        disguised = w.translate(LEET) if rng.random() < 0.6 else " ".join(w)
        text = re.sub(rf"\b{re.escape(w)}\b", disguised, text)
    return text


def obfuscate_unseen(text):
    for w in TOP_PHISH:
        text = re.sub(rf"\b{re.escape(w)}\b", w.translate(HOMO), text)
    return text


def good_words(text):
    return text + " " + " ".join(rng.choice(TOP_LEGIT, 40))


def good_words_train(text):
    return text + " " + " ".join(rng.choice(LEGIT_TRAIN_POOL, int(rng.integers(20, 81))))


def good_words_unseen(text):
    return text + " " + " ".join(rng.choice(LEGIT_UNSEEN, 40))


def attack_rows(d, fn):
    a = d.copy()
    a["text"] = [fn(t) for t in a["text"]]
    return a


phish_te = te[te["label"] == 1]
ATTACKS = {"clean": phish_te,
           "obfuscation (seen)": attack_rows(phish_te, obfuscate), "good-word (seen)": attack_rows(phish_te, good_words),
           "obfuscation (unseen)": attack_rows(phish_te, obfuscate_unseen),
           "good-word (unseen)": attack_rows(phish_te, good_words_unseen),
           "both (unseen)": attack_rows(attack_rows(phish_te, obfuscate_unseen), good_words_unseen)}
print("Disguised words:", TOP_PHISH[:10], "…\nAppended words:", TOP_LEGIT[:10], "…")
''')

code(r'''
# Adversarial training: augment training phishing with attacked copies
ph_tr = tr[tr["label"] == 1].sample(frac=0.5, random_state=SEED)
aug = pd.concat([tr, attack_rows(ph_tr, obfuscate), attack_rows(ph_tr, good_words_train)], ignore_index=True)
y_aug = aug["label"].values
wv_a = TfidfVectorizer(ngram_range=best_ngram, min_df=best_mindf, max_features=100_000, sublinear_tf=True).fit(aug["text"])
cv_a = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=150_000, sublinear_tf=True).fit(aug["text"])
mat_a = lambda d: hstack([wv_a.transform(d["text"]), cv_a.transform(d["text"]), Xf(d)]).tocsr()
mat_c = lambda d: cv_a.transform(d["text"])
t0 = time.time()
full_adv = LogisticRegression(C=best_C, max_iter=3000, random_state=SEED).fit(mat_a(aug), y_aug)
char_adv = LogisticRegression(C=best_C, max_iter=3000, random_state=SEED).fit(mat_c(aug), y_aug)
meta = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=SEED).fit(tr[FEATURES], y_tr)
print(f"Adversarially trained models + feature booster trained in {time.time() - t0:.0f}s")

DETECTORS = {
    "Full model (no defense)": lambda d: full.predict_proba(full_matrix(word_vec.transform(d["text"]), char_vec.transform(d["text"]), d))[:, 1],
    "Adversarial training": lambda d: full_adv.predict_proba(mat_a(d))[:, 1],
    "Averaging ensemble": lambda d: (
        full_adv.predict_proba(mat_a(d))[:, 1] + char_adv.predict_proba(mat_c(d))[:, 1] + meta.predict_proba(d[FEATURES])[:, 1]) / 3,
    "Layered ensemble (text OR URL/header)": lambda d: np.maximum(full_adv.predict_proba(mat_a(d))[:, 1],
                                                                  meta.predict_proba(d[FEATURES])[:, 1]),
    "URL/header model alone": lambda d: meta.predict_proba(d[FEATURES])[:, 1],
}
legit_va, legit_te = va[va["label"] == 0], te[te["label"] == 0]
rob_rows = []
for name, f in DETECTORS.items():
    t_ = THRESHOLD
    if name != "Full model (no defense)":         # re-calibrate each defense to the same 0.25% validation FPR cap
        t_ = fpr_threshold(y_va, f(va))
    row = {"defense": name, "threshold": round(t_, 3), "legit flagged (test FPR)": float((f(legit_te) >= t_).mean())}
    for an, d in ATTACKS.items():
        row[f"phishing caught: {an}"] = float((f(d) >= t_).mean())
    rob_rows.append(row)
robust = pd.DataFrame(rob_rows).set_index("defense")
robust
''')

code(r'''
fig, ax = plt.subplots(figsize=(13, 4.8))
rc_cols = [c for c in robust.columns if c.startswith("phishing caught")]
rr = robust[rc_cols]; rr.columns = [c.replace("phishing caught: ", "") for c in rc_cols]
rr.index = ["No defense", "Adversarial training", "Averaging ensemble", "Layered ensemble", "URL/header model alone"]
rr.T.plot.bar(ax=ax, color=["#9AA3AF", "#1E846F", "#1F5FAD", "#9B1B12", "#E0A100"], width=0.85, rot=0)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=6.5)
ax.set(ylim=(0, 1.1), ylabel="Test phishing caught (recall)", xlabel="Attack on the phishing emails",
       title="Evasion attacks vs defenses (each threshold set to 0.25% validation false-positive rate)")
ax.tick_params(axis="x", labelsize=8)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, fontsize=9)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_robust.png", dpi=200, bbox_inches="tight"); plt.show()
''', tag="fig_robust")

code(r'''
R = robust
nd, at = R.loc["Full model (no defense)"], R.loc["Adversarial training"]
lay, avg, meta_r = R.loc["Layered ensemble (text OR URL/header)"], R.loc["Averaging ensemble"], R.loc["URL/header model alone"]
gw, ob, both = "phishing caught: good-word (unseen)", "phishing caught: obfuscation (unseen)", "phishing caught: both (unseen)"
fp = "legit flagged (test FPR)"
best_gw = R[gw].idxmax()
budget_word = "above" if lay[fp] > TARGET_FPR + 0.0005 else "within rounding of"
at_word = "did not help" if at[gw] <= nd[gw] + 0.02 else "helped only a little"
layer_wins = best_gw.startswith(("Layered", "URL/header"))
head3 = "A non-text layer helps most." if layer_wins else "A non-text layer does not fix it either."
lesson = ("a text classifier alone did not become robust to cheap rewording; a separate layer built on links and sender "
          "details held up, but only because this attack left those untouched. An attacker can change them too, at more "
          "effort, so they raise the cost of evasion rather than prevent it." if layer_wins else
          "none of these defenses resists cheap rewording; a deployed filter needs sender authentication, link analysis and "
          "user reporting around the model, and regular retraining on new attacks.")
robust_text = f"""
**What the robustness test shows.**
* **Look-alike-letter obfuscation hurt little here.** Without a defense, {nd[ob]:.1%} of phishing (vs {nd['phishing caught: clean']:.1%}
  clean) is still caught when the 30 most phishing-like words use Cyrillic look-alikes, because many other words,
  character n-grams and the URL/header features still match.
* **The good-word attack is the real threat.** Appending 40 legitimate-sounding words cuts detection by the undefended model to
  {nd[gw]:.1%}. Adversarial training on a broad word pool {at_word} on the unseen word list ({at[gw]:.1%}), and the
  averaging ensemble reaches {avg[gw]:.1%}: a bag-of-words score can always be diluted with words it has learned to trust.
* **{head3}** The layered ensemble catches {lay[gw]:.1%} under the unseen good-word attack and
  {lay[both]:.1%} under both attacks, but almost all of that comes from the URL/header model, which catches {meta_r[gw]:.1%} on its
  own (it does not read the text, so the attack cannot dilute it) and {meta_r['phishing caught: clean']:.1%} of clean phishing. On the
  test set the layered ensemble flags {lay[fp]:.2%} of legitimate mail ({budget_word} the 0.25% validation budget).
* **Lesson:** {lesson}
"""
display(Markdown(robust_text))
''')

md(r"""
## 9 · Deployment package

`predict_phishing()` wraps the final model (the full model, with its validation-chosen threshold) behind a small,
defensive interface:

* **Input:** `email_text` (required string), optional `subject` and `sender` strings, optional `threshold`.
* **Output:** a dictionary with the phishing probability, the yes/no decision, the threshold used and the five terms or
  features that raised the score most (`raised_score_most`).
* **Validation and errors:** wrong types raise `TypeError`; empty or whitespace-only text raises `ValueError`; text
  longer than 100,000 characters is truncated with a warning flag; any internal failure is caught and returned as an
  `error` field instead of crashing the caller.

The fitted components are saved with `joblib` to `phishing_detector.joblib`; reusing them elsewhere also needs the
preprocessing functions from section 2 (`clean_text`, `features`), which would be packaged in the same module.
""")

code(r'''
MODEL_PATH = Path("phishing_detector.joblib")
joblib.dump({"word_vec": word_vec, "char_vec": char_vec, "scaler": scaler, "model": full, "features": FEATURES,
             "threshold": THRESHOLD, "versions": VERSIONS}, MODEL_PATH)
print(f"Saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


def predict_phishing(email_text, subject="", sender="", threshold=None, bundle_path=MODEL_PATH):
    """Score one email.

    Parameters
    ----------
    email_text : str   body of the email (plain text or HTML)
    subject, sender : str, optional   header fields; improve accuracy when available
    threshold : float in (0, 1), optional   defaults to the threshold chosen on validation for a 0.25% false-positive cap

    Returns
    -------
    dict with keys: probability, is_phishing, threshold, raised_score_most, warnings  (or an 'error' key on failure)
    """
    for name, val in [("email_text", email_text), ("subject", subject), ("sender", sender)]:
        if not isinstance(val, str):
            raise TypeError(f"{name} must be a string, got {type(val).__name__}")
    if not email_text.strip():
        raise ValueError("email_text is empty")
    if threshold is not None and not (isinstance(threshold, (int, float)) and 0 < threshold < 1):
        raise ValueError("threshold must be a number between 0 and 1")
    warn = []
    if len(email_text) > 100_000:
        email_text, warn = email_text[:100_000], ["email_text truncated to 100,000 characters"]
    try:
        b = predict_phishing.bundle = getattr(predict_phishing, "bundle", None) or joblib.load(bundle_path)
        row = pd.DataFrame([features(sender, subject, email_text)])
        text = clean_text(subject, email_text)
        X = hstack([b["word_vec"].transform([text]), b["char_vec"].transform([text]),
                    csr_matrix(b["scaler"].transform(np.log1p(row[b["features"]])))]).tocsr()
        p = float(b["model"].predict_proba(X)[0, 1])
        t = b["threshold"] if threshold is None else float(threshold)
        contrib = X.toarray().ravel() * b["model"].coef_[0]
        vocab = list(b["word_vec"].get_feature_names_out())
        feat_names = vocab + [""] * len(b["char_vec"].vocabulary_) + b["features"]
        fstart = X.shape[1] - len(b["features"])
        keep = lambda j: (j < len(vocab) and feat_names[j] not in ENGLISH_STOP_WORDS) or (
            j >= fstart and feat_names[j] in EXPLAINABLE and row.iloc[0][feat_names[j]] > 0)
        idx = [j for j in np.argsort(-contrib)[:200] if contrib[j] > 0 and keep(j)][:5]
        return {"probability": round(p, 4), "is_phishing": p >= t, "threshold": round(t, 4),
                "raised_score_most": [feat_names[j] for j in idx], "warnings": warn}
    except Exception as exc:                       # never crash the mail pipeline
        return {"error": f"{type(exc).__name__}: {exc}", "probability": None, "is_phishing": None}
''')

code(r'''
examples = [
    dict(subject="Your account has been suspended", sender="Security Team <alert@secure-verify-login.xyz>",
         email_text="Dear customer, we detected unusual activity. Verify your account within 24 hours at "
                    "http://192.168.10.5/login or it will be locked. Enter your password and credit card number."),
    dict(subject="Re: notes from Tuesday's meeting", sender="Priya Shah <priya.shah@northeastern.edu>",
         email_text="Hi all, attached are the notes from Tuesday. The design review moves to next week. "
                    "Let me know if I missed anything. Thanks, Priya"),
    dict(subject="Invoice #4471 overdue", sender="accounts@quickpay-billing.top",
         email_text="Please wire the outstanding payment of $9,850 today to the new bank details below. Urgent."),
]
demo = pd.DataFrame([{"subject": e["subject"], **predict_phishing(**e)} for e in examples])
display(demo)

print("Error handling:")
for bad in [dict(email_text=None), dict(email_text="   "), dict(email_text="hello", threshold=2)]:
    try:
        predict_phishing(**bad)
    except (TypeError, ValueError) as exc:
        print(f"  {bad} → {type(exc).__name__}: {exc}")
''')

md(r"""
## 10 · Reproducing these results

1. **Google Colab:** nothing to install; every package is preinstalled. **Locally:** create a Python 3.12 environment and
   run `pip install -r requirements.txt` (version ranges; the exact versions of this run are printed in section 0).
2. *Runtime → Run all.* The dataset downloads from Kaggle with `kagglehub` (no login needed).
3. All random processes use `SEED = 42`; with the versions printed in section 0 the numbers match this saved run.
   Other library versions can change results slightly (typically in the third decimal place).
4. The figures are written to `figures/` and the trained model to `phishing_detector.joblib`.
""")

code(r'''
# Numbers used by the report and slides (read by build_report.py / build_deck.py)
def r4(d):
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (np.integer,)) else v)
            for k, v in d.items()}

summary = {
    "versions": VERSIONS, "n_raw": int(n0), "n_empty": int(n_empty), "n_dups": int(n_dups), "n_near_dups": int(n_near),
    "n_clean": int(len(df)),
    "n_phish": int(df["label"].sum()), "n_legit": int((df["label"] == 0).sum()),
    "by_source": {k: int(v) for k, v in df["source"].value_counts().items()},
    "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)), "n_features": len(FEATURES),
    "best_params": {"ngram_range": list(best_ngram), "min_df": int(best_mindf), "C": float(best_C)},
    "cv_best_prauc": round(float(grid.best_score_), 4), "n_grid": int(len(cv)),
    "validation": {k: r4(v) for k, v in results.items()},
    "threshold": round(THRESHOLD, 4), "target_fpr": TARGET_FPR, "full_C": FULL_C,
    "selected_model": SELECTED, "tied_models": tied,
    "threshold_table": {str(k): r4(v) for k, v in thr_table.to_dict(orient="index").items()},
    "test": {k: r4(v) for k, v in test_table.to_dict(orient="index").items()},
    "per_source": {k: r4(v) for k, v in per_source.to_dict(orient="index").items()},
    "cross_source": r4(cross_source),
    "errors": err.to_dict(orient="records"),
    "robustness": {k: r4(v) for k, v in robust.to_dict(orient="index").items()},
    "top_phish_words": TOP_PHISH[:10], "top_legit_words": TOP_LEGIT[:10],
    "demo": demo.astype(str).to_dict(orient="records"),
}
print(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
''', tag="summary")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": []}
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
