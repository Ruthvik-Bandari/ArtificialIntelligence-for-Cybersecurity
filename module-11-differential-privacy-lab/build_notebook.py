"""Build the Module 11 lab notebook (cells defined here; executed with nbconvert or in Colab).

Usage:  python build_notebook.py
Output: Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s, tag=None):
    cell = nbf.v4.new_code_cell(s.strip("\n"))
    if tag:
        cell.metadata["tags"] = [tag]
    cells.append(cell)


md(r"""
# Differential Privacy for Income Prediction: Laplace Noise, DP-SGD and Membership Inference

**AI for Cybersecurity, Module 11 Lab** · Ruthvik Nath Bandari · Northeastern University

This notebook protects the people in the Adult Income census data while still predicting whether a person earns more
than $50,000 a year. It uses differential privacy (DP) in two ways:
- **Input perturbation:** the Laplace mechanism adds calibrated noise to the sensitive numeric attributes before a
  logistic regression is trained.
- **Gradient perturbation (DP-SGD):** clipped, noisy gradients train a neural network.

Both are evaluated at the privacy budgets ε = 0.1, 0.5, 1.0 and 2.0. A membership inference attack, a re-identification
attack and a differencing attack then test how well the noise protects individual records.

**Runtime:** Google Colab, *Runtime → Run all*. It runs on CPU in a few minutes; no GPU is needed. The dataset loads
through scikit-learn (`fetch_openml`).

| Deliverable | Where |
|---|---|
| Adult Income loaded with scikit-learn; sensitive attributes examined | Step 1.1 |
| Numeric features that need noise identified; fixed bounds and scaling | Step 1.2 |
| Baseline logistic regression (utility benchmark) | Steps 1.3–1.4 |
| Sensitivity and privacy budget for ε = 0.1, 0.5, 1.0, 2.0 | Step 1.5 |
| Privacy-utility evaluation framework (metrics and guarantees) | Step 1.6 |
| Laplace mechanism with noise calibrated to sensitivity/ε | Step 2.1 |
| Privacy-preserving pipeline: noise in preprocessing, models trained per ε | Step 2.2 |
| Gradient perturbation (DP-SGD) for a neural network, with a privacy accountant | Steps 2.3–2.5 |
| Accuracy degradation versus privacy strength | Step 2.6 |
| Accuracy, precision and recall across ε | Step 3.1 |
| Privacy-utility trade-off curves | Step 3.2 |
| Membership inference attack | Step 3.3 |
| Individual record protection (re-identification and differencing attacks) | Step 3.4 |
| Privacy report with ε selection for deployment | Step 3.5 |
""")

md(r"""
## Setup

Randomness is seeded with `SEED = 42`. Every privacy-preserving model is trained `REPEATS = 5` times with different
noise, because one noisy run can be lucky or unlucky; tables report the mean and standard deviation. The four privacy
budgets are the ones the brief specifies. Four larger budgets (5, 10, 25 and 50) are added only for input perturbation,
to show where its accuracy starts to recover. δ = 10⁻⁵ is the small failure probability that DP-SGD's guarantee allows;
it is below 1/n for the training set, as is standard.
""")

code(r'''
import importlib, json, math, platform, subprocess, sys, time, warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from IPython.display import Markdown, display
from scipy.special import expit, gammaln, logsumexp
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

T0 = time.time()
SEED = 42
EPSILONS = [0.1, 0.5, 1.0, 2.0]         # privacy budgets from the brief
EPS_CONTEXT = [5.0, 10.0, 25.0, 50.0]    # larger budgets, input perturbation only, for context
DELTA = 1e-5
REPEATS = 5

pd.set_option("display.precision", 4)
pd.set_option("display.width", 170)
plt.rcParams.update({"figure.dpi": 110, "font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"input": "#d95f02", "dpsgd": "#1b9e77", "base": "#444444", "np": "#7570b3", "chance": "#999999"}
VERSIONS = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
print(json.dumps(VERSIONS, indent=1))
''')

md(r"""
## Step 1 · Privacy-sensitive data preparation

### 1.1 Loading Adult Income and examining the sensitive attributes

The Adult dataset (Becker & Kohavi, 1996) holds 48,842 records from the 1994 US Census, each with 14 attributes and an
income label (≤ $50K or > $50K a year). It is loaded with scikit-learn's `fetch_openml`. Exact duplicate rows are
removed, so that no identical record appears in both the training and the test set; otherwise the membership inference attack in
Step 3.3 would count a "member" as a non-member.

The brief's sensitive attributes are **age, education, hours worked and income**. Capital gains and losses are also
treated as sensitive, because they reveal a person's finances.
""")

code(r'''
adult = fetch_openml("adult", version=2, as_frame=True)
raw = adult.frame
df = raw.drop_duplicates().reset_index(drop=True)
y_all = (df["class"] == ">50K").astype(int).to_numpy()

print(f"{len(raw):,} records, {raw.shape[1] - 1} attributes and the income label")
print(f"{len(raw) - len(df)} exact duplicate rows removed -> {len(df):,} records")
print("missing values:", {k: int(v) for k, v in raw.isna().sum().items() if v})
print(f"income > $50K: {y_all.mean():.1%}   income <= $50K: {1 - y_all.mean():.1%}\n")

SENSITIVE_NUM = ["age", "education-num", "hours-per-week", "capital-gain", "capital-loss"]
summary_tbl = df[SENSITIVE_NUM].describe().T[["mean", "std", "min", "50%", "max"]].round(1)
summary_tbl["share of zeros"] = (df[SENSITIVE_NUM] == 0).mean().round(3)
display(summary_tbl)
print("Share earning > $50K by sensitive group:")
display(pd.DataFrame({
    "age 17-29": [y_all[df["age"] < 30].mean()], "age 30-49": [y_all[(df["age"] >= 30) & (df["age"] < 50)].mean()],
    "age 50+": [y_all[df["age"] >= 50].mean()],
    "HS-grad": [y_all[df["education"] == "HS-grad"].mean()], "Bachelors": [y_all[df["education"] == "Bachelors"].mean()],
    "Doctorate": [y_all[df["education"] == "Doctorate"].mean()],
    "< 40 h/week": [y_all[df["hours-per-week"] < 40].mean()], "40+ h/week": [y_all[df["hours-per-week"] >= 40].mean()],
}, index=["P(income > $50K)"]).round(3))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for a, col, bins in zip(ax, ["age", "education-num", "hours-per-week"], [range(17, 92, 3), np.arange(0.5, 17.5, 1), range(0, 101, 5)]):
    for lab, c, name in [(0, "#8da0cb", "≤ $50K"), (1, "#fc8d62", "> $50K")]:
        a.hist(df.loc[y_all == lab, col], bins=bins, alpha=0.65, color=c, label=name)
    a.set_title(col)
    a.set_ylabel("people")
ax[0].legend()
plt.suptitle("Sensitive attributes by income class")
plt.tight_layout()
plt.show()
''')

md(r"""
### 1.2 Which features need noise: fixed bounds and scaling

The Laplace mechanism needs the **sensitivity** of what it releases: the most one person's record can change it. For a
numeric attribute that is the width of its allowed range, so every numeric attribute is clipped to fixed bounds. In a
deployment the bounds must be fixed without looking at the private data, because bounds computed from the data leak
information themselves (Dwork & Roth, 2014). Here they come from each attribute's meaning: ages 17 to 90, the 16
education levels, a week of at most 99 hours, and the census top code of $99,999, used for both capital gains and capital
losses. Each attribute is then scaled to [0, 1], so its sensitivity becomes exactly 1. The two capital attributes are
log-scaled first because most values are 0 and a few are very large.

The categorical attributes are one-hot encoded from the categories declared in the dataset's schema, plus "Unknown"
for missing values, rather than from the categories that happen to appear in the training data. An encoding built from
the data would reveal whether someone with a rare value (for example, the only person from one country) is in it.

| Group | Attributes | Treatment |
|---|---|---|
| **Numeric, sensitive: need noise** | age, education-num, hours-per-week, capital-gain, capital-loss | clipped, scaled to [0, 1], Laplace noise in Step 2.2 |
| Categorical | workclass, marital-status, occupation, relationship, race, sex, native-country | one-hot encoded from the schema; not noised by input perturbation, protected only by DP-SGD |
| Label | income (> $50K) | not noised by input perturbation, protected only by DP-SGD |
| Dropped | fnlwgt (census sampling weight, describes the survey design rather than the person); education (same information as education-num) | — |
""")

code(r'''
BOUNDS = {"age": (17, 90), "education-num": (1, 16), "hours-per-week": (1, 99),
          "capital-gain": (0, 99_999), "capital-loss": (0, 99_999)}
LOG_SCALED = {"capital-gain", "capital-loss"}
CATEGORICAL = ["workclass", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]
NUM = list(BOUNDS)


def scale_numeric(frame):
    """Clip each numeric attribute to its fixed bounds and map it to [0, 1]."""
    cols = []
    for c, (lo, hi) in BOUNDS.items():
        v = frame[c].to_numpy(float).clip(lo, hi)
        cols.append(np.log1p(v - lo) / np.log1p(hi - lo) if c in LOG_SCALED else (v - lo) / (hi - lo))
    return np.stack(cols, axis=1)


def unscale_numeric(Z):
    """Map scaled values back to the original units (used to show what noise does to a record)."""
    out = {}
    for j, (c, (lo, hi)) in enumerate(BOUNDS.items()):
        out[c] = lo + np.expm1(Z[:, j] * np.log1p(hi - lo)) if c in LOG_SCALED else lo + Z[:, j] * (hi - lo)
    return pd.DataFrame(out)


clip_share = {c: float(((df[c] < lo) | (df[c] > hi)).mean()) for c, (lo, hi) in BOUNDS.items()}
display(pd.DataFrame({
    "lower bound": [b[0] for b in BOUNDS.values()], "upper bound": [b[1] for b in BOUNDS.values()],
    "scaling": ["log" if c in LOG_SCALED else "linear" for c in NUM],
    "share of values clipped": [clip_share[c] for c in NUM]}, index=NUM))
''')

md(r"""
### 1.3 Train and test split

70% of the records train the models and 30% are held out as the test set, stratified by income. The test set is used
only for the final evaluation. A validation split of 20% of the training records is set aside in Step 2.4 for choosing
the network settings and the recommended privacy budget, so that no choice is made on test data.
""")

code(r'''
idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.3, stratify=y_all, random_state=SEED)
cat_frame = pd.DataFrame({c: pd.Categorical(df[c].astype(object).where(df[c].notna(), "Unknown"),
                                            categories=list(df[c].cat.categories) + ["Unknown"])
                          for c in CATEGORICAL})          # categories from the schema, not from the data
cat_dummies = pd.get_dummies(cat_frame)
CAT_COLS = cat_dummies.columns
X_cat_all = cat_dummies.to_numpy(float)
X_num_all = scale_numeric(df)

Xtr_num, Xte_num = X_num_all[idx_train], X_num_all[idx_test]
Xtr_cat, Xte_cat = X_cat_all[idx_train], X_cat_all[idx_test]
Xtr, Xte = np.hstack([Xtr_num, Xtr_cat]), np.hstack([Xte_num, Xte_cat])
ytr, yte = y_all[idx_train], y_all[idx_test]
N_TRAIN = len(ytr)

rng_val = np.random.default_rng(SEED)
perm = rng_val.permutation(N_TRAIN)
val_idx, fit_idx = perm[:int(0.2 * N_TRAIN)], perm[int(0.2 * N_TRAIN):]

print(f"train {N_TRAIN:,}   test {len(yte):,}   (validation for tuning: {len(val_idx):,} of the training records)")
print(f"features: {len(NUM)} numeric + {len(CAT_COLS)} one-hot categorical = {Xtr.shape[1]}")
print(f"share > $50K: train {ytr.mean():.3f}, test {yte.mean():.3f}")
print(f"delta = {DELTA:g} < 1/n = {1 / N_TRAIN:.2e}")
''')

md(r"""
### 1.4 Baseline: logistic regression on the original data

The utility benchmark is a logistic regression trained on the original, noise-free features. Because only about 24% of
people earn more than $50K, a model that always answers "≤ $50K" is already about 76% accurate. Every model is
therefore also judged by precision, recall and F1 for the > $50K class, and by ROC-AUC.
""")

code(r'''
def evaluate(prob, y_true=None):
    """Utility metrics for the > $50K class."""
    y_true = yte if y_true is None else y_true
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "F1": f1_score(y_true, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_true, prob)}


t = time.time()
base_lr = LogisticRegression(max_iter=5000).fit(Xtr, ytr)
P_BASE = base_lr.predict_proba(Xte)[:, 1]
BASE = evaluate(P_BASE)
MAJORITY = 1 - yte.mean()
cat_lr = LogisticRegression(max_iter=5000).fit(Xtr_cat, ytr)
CAT_ONLY = evaluate(cat_lr.predict_proba(Xte_cat)[:, 1])

display(pd.DataFrame({"baseline logistic regression": BASE,
                      "categorical features only (numeric dropped)": CAT_ONLY,
                      "always '<= $50K'": {"accuracy": MAJORITY, "precision": 0, "recall": 0, "F1": 0,
                                           "ROC-AUC": 0.5}}).T)
print(classification_report(yte, (P_BASE >= 0.5).astype(int), target_names=["<= $50K", "> $50K"], digits=4))
print(f"fitted in {time.time() - t:.1f}s")
''')

md(r"""
### 1.5 Data sensitivity and the privacy budget

**ε-differential privacy** (Dwork et al., 2006) means that adding, removing or changing one person's data changes the
probability of any output by at most a factor of e^ε. A smaller ε gives a stronger guarantee and needs more noise. The
Laplace mechanism adds noise of scale b = Δ/ε, where Δ is the sensitivity.

- **Per attribute:** after scaling, each numeric attribute has sensitivity 1.
- **Per record:** changing one person's record can move all five numeric values at once, so the L1 sensitivity of the
  five-value vector is Δ = 5. Protecting the whole numeric record at budget ε therefore needs noise of scale b = 5/ε on
  every attribute. This is the same as giving each attribute ε/5.
- **Count queries** (Step 3.4): adding or removing one person changes a count by at most 1, so Δ = 1 and b = 1/ε.

The table translates each budget into noise. It also shows two limits that ε places on any attacker:
- the likelihood ratio e^ε;
- the largest advantage (true-positive rate minus false-positive rate) any attack can have in telling two neighbouring
  datasets apart, (e^ε − 1 + 2δ)/(e^ε + 1), from the hypothesis-testing view of DP (Kairouz et al., 2015). For DP-SGD,
  whose neighbours differ by one person's whole record, this caps **membership inference**. For input perturbation,
  whose neighbours differ in one person's numeric values, it caps guessing those values, not membership. It is shown
  for the assigned budgets, the ones DP-SGD is trained at.
""")

code(r'''
SENS_L1 = float(len(NUM))   # five attributes, each with sensitivity 1 after scaling
age_range, hours_range = BOUNDS["age"][1] - BOUNDS["age"][0], BOUNDS["hours-per-week"][1] - BOUNDS["hours-per-week"][0]


def mia_bound(eps, delta=0.0):
    """Largest advantage (TPR - FPR) any attack can have in telling two neighbouring datasets apart under (eps, delta)-DP."""
    return (math.exp(eps) - 1 + 2 * delta) / (math.exp(eps) + 1)


rows = []
for eps in EPSILONS + EPS_CONTEXT:
    b = SENS_L1 / eps
    rows.append({"epsilon": eps, "assigned budget": eps in EPSILONS, "ε per attribute": eps / len(NUM),
                 "Laplace scale b = 5/ε": b, "noise SD (scaled units)": math.sqrt(2) * b,
                 "noise SD for age (years)": math.sqrt(2) * b * age_range,
                 "noise SD for hours/week": math.sqrt(2) * b * hours_range,
                 "count-query scale 1/ε": 1 / eps, "likelihood ratio e^ε": math.exp(eps),
                 "max advantage of any attack": mia_bound(eps, DELTA) if eps in EPSILONS else np.nan})
BUDGET = pd.DataFrame(rows).set_index("epsilon")
budget_view = BUDGET.round(3).astype(object)
budget_view["likelihood ratio e^ε"] = BUDGET["likelihood ratio e^ε"].map(lambda v: f"{v:.3g}")
budget_view["max advantage of any attack"] = BUDGET["max advantage of any attack"].map(
    lambda v: "–" if np.isnan(v) else f"{v:.3f}")
display(budget_view)
print("Scaled numeric attributes have a standard deviation of only",
      np.round(Xtr_num.std(0), 3), "- the noise is far larger at every assigned budget.")
''')

md(r"""
### 1.6 The privacy-utility evaluation framework

Every model is scored with the same two-sided record:
- **Utility:** accuracy, precision, recall, F1 and ROC-AUC on the held-out test set, plus the accuracy lost relative to
  its non-private counterpart.
- **Privacy:** the mechanism, what it protects, ε and δ, and the measured success of the attacks in Steps 3.3–3.4.

The two pipelines give different kinds of guarantee, so the framework records both:
""")

code(r'''
GUARANTEES = pd.DataFrame({
    "Input perturbation (Laplace)": {
        "mechanism": "Laplace noise, scale 5/ε, on the five scaled numeric attributes of every training record",
        "neighbouring datasets": "one person's numeric attributes changed",
        "protects": "age, education, hours, capital gain and loss; not the categorical attributes or the label",
        "guarantee": "pure ε-DP (δ = 0) for the numeric columns, which could be released; the categorical columns "
                     "and the label stay in the clear",
        "baseline for utility loss": "logistic regression on the original data"},
    "Gradient perturbation (DP-SGD)": {
        "mechanism": "per-example gradient clipping + Gaussian noise, Poisson-sampled batches",
        "neighbouring datasets": "one person's whole record added or removed",
        "protects": "the whole record, label included, against anyone who sees the trained model",
        "guarantee": f"(ε, δ)-DP with δ = {DELTA:g}, from a Rényi-DP accountant",
        "baseline for utility loss": "the same network trained without clipping or noise, tuned separately"}})
display(GUARANTEES)
''')

md(r"""
## Step 2 · Differential privacy implementation

### 2.1 The Laplace mechanism

The Laplace mechanism (Dwork et al., 2006) releases f(x) + Lap(Δ/ε). For two inputs that differ by at most Δ, the
probability densities of any output differ by at most a factor of e^ε, which is the DP guarantee. The cell below
implements the mechanism and checks three things numerically:
- the noise has the intended scale;
- the noise has zero mean;
- the privacy-loss ratio stays within e^ε even for the most different pair of records (all five attributes at 0 versus
  all at 1).
""")

code(r'''
def laplace_mechanism(values, sensitivity, epsilon, rng):
    """Return values + Laplace noise with scale sensitivity / epsilon (Dwork et al., 2006)."""
    return np.asarray(values, float) + rng.laplace(0.0, sensitivity / epsilon, size=np.shape(values))


rng = np.random.default_rng(SEED)
x0, x1 = np.zeros(len(NUM)), np.ones(len(NUM))        # neighbouring records at maximal L1 distance 5
checks = []
for eps in EPSILONS:
    out = laplace_mechanism(np.tile(x0, (100_000, 1)), SENS_L1, eps, rng)
    b = SENS_L1 / eps
    log_ratio = (np.abs(out - x1).sum(1) - np.abs(out - x0).sum(1)) / b    # log p(out | x0) - log p(out | x1)
    checks.append({"epsilon": eps, "intended scale b": b, "measured scale (mean |noise|)": np.abs(out).mean(),
                   "mean noise": out.mean(), "largest privacy loss": np.abs(log_ratio).max(),
                   "within ε": bool(np.abs(log_ratio).max() <= eps + 1e-9)})
display(pd.DataFrame(checks).set_index("epsilon").round(4))
''')

md(r"""
### 2.2 Privacy-preserving pipeline A: noise during preprocessing

For each budget, Laplace noise is added once to the scaled numeric attributes of every training record, and a logistic
regression is trained on the noisy data. The categorical attributes are left as they are, because this mechanism covers
only the numeric ones. The test records stay clean, because the protected data are the training records; a deployed
model scores real applicants. The run is repeated five times per ε with fresh noise.
""")

code(r'''
def input_perturbation(eps, seed):
    rng = np.random.default_rng(seed)
    noisy_num = laplace_mechanism(Xtr_num, SENS_L1, eps, rng)
    model = LogisticRegression(max_iter=5000).fit(np.hstack([noisy_num, Xtr_cat]), ytr)
    return model, noisy_num


t = time.time()
INPUT_RUNS, INPUT_MODELS, NOISY_NUM = [], {}, {}
for eps in EPSILONS + EPS_CONTEXT:
    for r in range(REPEATS):
        model, noisy = input_perturbation(eps, seed=1000 * r + int(eps * 10))
        INPUT_RUNS.append({"epsilon": eps, "repeat": r, **evaluate(model.predict_proba(Xte)[:, 1])})
        if r == 0:
            INPUT_MODELS[eps], NOISY_NUM[eps] = model, noisy
INPUT_RUNS = pd.DataFrame(INPUT_RUNS)
INPUT_SUM = INPUT_RUNS.groupby("epsilon").agg(["mean", "std"])
print(f"{len(INPUT_RUNS)} models trained in {time.time() - t:.0f}s")
display(INPUT_SUM[["accuracy", "F1", "ROC-AUC"]].round(4))

coef = pd.DataFrame({"no noise": base_lr.coef_[0][:len(NUM)],
                     **{f"ε = {e:g}": INPUT_MODELS[e].coef_[0][:len(NUM)] for e in [1.0, 10.0, 50.0]}}, index=NUM)
print("Logistic-regression weights on the numeric attributes (noise shrinks them towards 0):")
display(coef.round(3))
''')

md(r"""
### 2.3 Gradient perturbation: DP-SGD for a neural network

DP-SGD (Abadi et al., 2016) makes the *training process* private instead of the data. At every step:
1. each training record joins the batch independently with probability q (Poisson sampling);
2. each record's gradient is computed separately and clipped to L2 norm at most C, which bounds any one person's
   influence;
3. Gaussian noise with standard deviation σ·C is added to the sum of the clipped gradients;
4. the noisy sum, divided by the expected batch size, updates the weights.

The network has one hidden layer: all input features → Dense(32, ReLU) → Dense(1, sigmoid). It is written in NumPy, so every
step of the algorithm is visible. For this architecture each record's gradient has a closed form, and its norm can be
computed without storing a separate gradient for every record.

**Privacy accounting.** The privacy loss of the whole run is tracked with Rényi differential privacy (RDP):
- each step is a Poisson-sampled Gaussian mechanism, whose RDP is computed exactly at integer orders (Mironov et al.,
  2019);
- the RDP adds up over the steps;
- the total converts to (ε, δ)-DP using the conversion of Balle et al. (2020).

For each target ε the noise multiplier σ is found by bisection. The next cell checks the per-record gradients against
finite differences, and the accountant against Google's open-source `dp-accounting` library when it can be installed.
""")

code(r'''
def init_mlp(d, hidden, rng):
    return {"W1": rng.normal(0, math.sqrt(2 / d), (d, hidden)), "b1": np.zeros(hidden),
            "W2": rng.normal(0, math.sqrt(1 / hidden), hidden), "b2": np.zeros(1)}


def forward(P, X):
    z1 = X @ P["W1"] + P["b1"]
    h = np.maximum(z1, 0.0)
    return z1, h, h @ P["W2"] + P["b2"][0]


def predict_mlp(P, X):
    return expit(forward(P, X)[2])


def bce(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def clipped_gradient_sum(P, X, y, clip):
    """Sum of per-record gradients, each clipped to L2 norm <= clip (no clipping if clip is None)."""
    z1, h, z2 = forward(P, X)
    dz2 = expit(z2) - y                                   # dLoss/dz2 for each record
    dz1 = np.outer(dz2, P["W2"]) * (z1 > 0)               # dLoss/dz1 for each record
    norms = np.sqrt(((X ** 2).sum(1) + 1) * (dz1 ** 2).sum(1) + ((h ** 2).sum(1) + 1) * dz2 ** 2)
    c = np.ones(len(X)) if clip is None else np.minimum(1.0, clip / np.maximum(norms, 1e-12))
    grads = {"W1": X.T @ (c[:, None] * dz1), "b1": (c[:, None] * dz1).sum(0),
             "W2": h.T @ (c * dz2), "b2": np.array([(c * dz2).sum()])}
    return grads, norms


def train_mlp(X, y, *, epochs, batch, lr, clip=None, sigma=0.0, hidden=32, momentum=0.9, seed=0):
    """Mini-batch SGD with momentum. With clip and sigma > 0 this is DP-SGD (Abadi et al., 2016)."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    q = batch / n
    steps = int(round(epochs / q))
    P = init_mlp(d, hidden, rng)
    V = {k: np.zeros_like(v) for k, v in P.items()}
    for _ in range(steps):
        idx = np.flatnonzero(rng.random(n) < q)           # Poisson sampling
        g, _ = clipped_gradient_sum(P, X[idx], y[idx].astype(float), clip)
        for k in P:
            noise = rng.normal(0.0, sigma * clip, g[k].shape) if sigma > 0 else 0.0
            V[k] = momentum * V[k] + (g[k] + noise) / batch
            P[k] = P[k] - lr * V[k]
    return P, {"q": q, "steps": steps}


RDP_ORDERS = np.arange(2, 257)


def rdp_sampled_gaussian(q, sigma, alpha):
    """RDP of order alpha (integer) for one Poisson-sampled Gaussian step (Mironov et al., 2019)."""
    if q >= 1.0:
        return alpha / (2 * sigma ** 2)
    k = np.arange(alpha + 1)
    log_terms = (gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
                 + (alpha - k) * math.log1p(-q) + k * math.log(q) + k * (k - 1) / (2 * sigma ** 2))
    return float(logsumexp(log_terms)) / (alpha - 1)


def dpsgd_epsilon(q, sigma, steps, delta=DELTA):
    """(epsilon, delta) after `steps` steps, RDP-to-DP conversion of Balle et al. (2020)."""
    return min(steps * rdp_sampled_gaussian(q, sigma, int(a)) + math.log((a - 1) / a)
               - (math.log(delta) + math.log(a)) / (a - 1) for a in RDP_ORDERS)


def noise_for_epsilon(target, q, steps, delta=DELTA):
    """Smallest noise multiplier sigma whose epsilon is at most `target` (bisection on a log scale)."""
    lo, hi = 0.2, 2000.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if dpsgd_epsilon(q, mid, steps, delta) > target else (lo, mid)
    return hi


# Check 1: closed-form per-record gradients against finite differences
rng = np.random.default_rng(SEED)
P_chk = init_mlp(Xtr.shape[1], 32, rng)
worst = 0.0
for i in rng.choice(N_TRAIN, 3, replace=False):
    g, _ = clipped_gradient_sum(P_chk, Xtr[i:i + 1], ytr[i:i + 1].astype(float), None)
    for _ in range(20):
        k = rng.choice(["W1", "b1", "W2", "b2"])
        j = tuple(rng.integers(0, s) for s in P_chk[k].shape)
        h_ = 1e-6
        P_plus = {kk: v.copy() for kk, v in P_chk.items()}
        P_plus[k][j] += h_
        P_minus = {kk: v.copy() for kk, v in P_chk.items()}
        P_minus[k][j] -= h_
        fd = (bce(predict_mlp(P_plus, Xtr[i:i + 1]), ytr[i]) - bce(predict_mlp(P_minus, Xtr[i:i + 1]), ytr[i]))[0] / (2 * h_)
        worst = max(worst, abs(fd - g[k][j]) / max(1e-8, abs(fd) + abs(g[k][j])))
print(f"per-record gradient check: largest relative difference from finite differences = {worst:.1e}")

# Check 2: the accountant against Google's dp-accounting library (skipped if it cannot be installed or run)
ACCOUNTANT_CHECK = None
try:
    try:
        import dp_accounting
    except ImportError:
        # --no-deps: the library pins old versions of common packages; installing them could break this notebook
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "dp-accounting==0.7.0"],
                       capture_output=True)
        importlib.invalidate_caches()
        import dp_accounting
    diffs = []
    for q_, s_, T_ in [(0.0075, 1.0, 1300), (0.0075, 4.0, 1300), (0.01, 0.8, 2000)]:
        acc = dp_accounting.rdp.RdpAccountant(orders=[int(a) for a in RDP_ORDERS])
        acc.compose(dp_accounting.PoissonSampledDpEvent(q_, dp_accounting.GaussianDpEvent(s_)), T_)
        ref, ours = acc.get_epsilon(DELTA), dpsgd_epsilon(q_, s_, T_)
        diffs.append(abs(ref - ours))
        print(f"q = {q_}, sigma = {s_}, {T_} steps: epsilon {ours:.5f} (this notebook) vs {ref:.5f} (dp-accounting)")
    ACCOUNTANT_CHECK = max(diffs)
except Exception as exc:
    print(f"dp-accounting cross-check skipped ({type(exc).__name__})")
''')

md(r"""
### 2.4 Choosing settings and the recommended budget on validation data

All choices here use the validation split (a fifth of the training records), never the test set.
1. **DP-SGD recipe.** DP-SGD has four settings: epochs, expected batch size, learning rate and clipping norm C. Eight
   combinations were each trained once at every assigned ε. The one with the best mean validation accuracy over the
   four budgets is used for all of them, so the budgets share one recipe and can be compared fairly.
2. **Non-private benchmark.** The same network without clipping or noise is tuned separately over epochs, batch size and
   learning rate, so that DP-SGD is compared with the best non-private network, not a handicapped one.
3. **Recommended budget.** With these settings, each private budget and the non-private network are trained three
   times. The recommended ε is the smallest assigned budget whose mean validation accuracy is within 1 percentage point
   of the non-private network.

The search itself is not covered by the privacy accounting; a production system would need to account for it too.
""")

code(r'''
X_fit, y_fit, X_val, y_val = Xtr[fit_idx], ytr[fit_idx], Xtr[val_idx], ytr[val_idx]
GRID = [dict(epochs=e, batch=b, lr=lr, clip=c) for e in [5] for b in [256, 1024] for lr in [0.1, 0.3] for c in [0.5, 1.0]]
t = time.time()
tune = []
for cfg in GRID:
    q = cfg["batch"] / len(y_fit)
    steps = int(round(cfg["epochs"] / q))
    accs = []
    for eps in EPSILONS:
        sigma = noise_for_epsilon(eps, q, steps)
        P, _ = train_mlp(X_fit, y_fit, sigma=sigma, seed=7, **cfg)
        accs.append(accuracy_score(y_val, predict_mlp(P, X_val) >= 0.5))
    tune.append({**cfg, **{f"val acc ε={e:g}": a for e, a in zip(EPSILONS, accs)}, "mean val acc": np.mean(accs)})
TUNE = pd.DataFrame(tune).sort_values("mean val acc", ascending=False).reset_index(drop=True)
print("1. DP-SGD recipe (one run per budget):")
display(TUNE.round(4))
best = TUNE.iloc[0]
DP_CFG = {"epochs": int(best["epochs"]), "batch": int(best["batch"]), "lr": float(best["lr"]), "clip": float(best["clip"])}

NP_GRID = [dict(epochs=e, batch=b, lr=lr) for e in [5, 15] for b in [256, 1024] for lr in [0.1, 0.3]]
np_tune = []
for cfg in NP_GRID:
    accs = [accuracy_score(y_val, predict_mlp(train_mlp(X_fit, y_fit, seed=s, **cfg)[0], X_val) >= 0.5) for s in (7, 8, 9)]
    np_tune.append({**cfg, "mean val acc": np.mean(accs)})
NP_TUNE = pd.DataFrame(np_tune).sort_values("mean val acc", ascending=False).reset_index(drop=True)
print("2. Non-private benchmark (three runs each):")
display(NP_TUNE.round(4))
NP_CFG = {"epochs": int(NP_TUNE.iloc[0]["epochs"]), "batch": int(NP_TUNE.iloc[0]["batch"]), "lr": float(NP_TUNE.iloc[0]["lr"])}

q_fit = DP_CFG["batch"] / len(y_fit)
steps_fit = int(round(DP_CFG["epochs"] / q_fit))
VAL_ACC = {"non-private": np.mean([accuracy_score(y_val, predict_mlp(train_mlp(X_fit, y_fit, seed=s, **NP_CFG)[0], X_val) >= 0.5)
                                   for s in (21, 22, 23)])}
for eps in EPSILONS:
    sigma = noise_for_epsilon(eps, q_fit, steps_fit)
    VAL_ACC[eps] = np.mean([accuracy_score(y_val, predict_mlp(train_mlp(X_fit, y_fit, sigma=sigma, seed=s, **DP_CFG)[0],
                                                              X_val) >= 0.5) for s in (21, 22, 23)])
VAL_GAP = {e: VAL_ACC["non-private"] - VAL_ACC[e] for e in EPSILONS}
EPS_STAR = next((e for e in EPSILONS if VAL_GAP[e] <= 0.01), None)
print("3. Validation accuracy with the chosen settings (three runs each):")
display(pd.DataFrame({"validation accuracy": VAL_ACC, "gap to non-private (points)": {e: 100 * g for e, g in VAL_GAP.items()}}
                     ).round(4).astype(object).fillna("–"))
print(f"DP-SGD recipe {DP_CFG}; non-private recipe {NP_CFG}; recommended budget: "
      f"{'ε = ' + format(EPS_STAR, 'g') if EPS_STAR is not None else 'none within 1 point'}   ({time.time() - t:.0f}s)")
''')

md(r"""
### 2.5 Training the network at every privacy budget

Three kinds of network are trained on the full training set, five times each:
- **DP-SGD at each ε:** the chosen recipe, with clipping and calibrated noise.
- **Non-private:** its own tuned recipe, with no clipping and no noise. This is the network's utility benchmark.
- **Clipping only:** the DP-SGD recipe with clipping but no noise. It has no privacy guarantee, but it shows roughly how
  much of DP-SGD's accuracy cost comes from clipping rather than from noise.
""")

code(r'''
q_main = DP_CFG["batch"] / N_TRAIN
steps_main = int(round(DP_CFG["epochs"] / q_main))
SIGMAS = {eps: noise_for_epsilon(eps, q_main, steps_main) for eps in EPSILONS}
display(pd.DataFrame({"noise multiplier σ": SIGMAS,
                      "achieved ε": {e: dpsgd_epsilon(q_main, s, steps_main) for e, s in SIGMAS.items()},
                      "noise SD on the averaged gradient": {e: s * DP_CFG["clip"] / DP_CFG["batch"] for e, s in SIGMAS.items()}}
                     ).rename_axis("target ε").round(4))
print(f"sampling rate q = {q_main:.5f}, {steps_main} steps, delta = {DELTA:g}")

t = time.time()
DP_RUNS, DP_MODELS = [], {}
DP_RECIPE = {k: DP_CFG[k] for k in ["epochs", "batch", "lr"]}
variants = [("non-private", NP_CFG, None, 0.0), ("clipping only", DP_RECIPE, DP_CFG["clip"], 0.0)] + \
           [(eps, DP_RECIPE, DP_CFG["clip"], SIGMAS[eps]) for eps in EPSILONS]
for name, recipe, clip, sigma in variants:
    for r in range(REPEATS):
        P, _ = train_mlp(Xtr, ytr, clip=clip, sigma=sigma, seed=100 + r, **recipe)
        DP_RUNS.append({"model": name, "repeat": r, **evaluate(predict_mlp(P, Xte))})
        if r == 0:
            DP_MODELS[name] = P
DP_RUNS = pd.DataFrame(DP_RUNS)
DP_SUM = DP_RUNS.groupby("model", sort=False).agg(["mean", "std"])
print(f"{len(DP_RUNS)} networks trained in {time.time() - t:.0f}s")
display(DP_SUM[["accuracy", "F1", "ROC-AUC"]].round(4))
NP_MLP = DP_SUM.loc["non-private"].xs("mean", level=1)
''')

md(r"""
### 2.6 Accuracy lost versus strength of protection

For each budget, the accuracy lost by each pipeline relative to its own non-private benchmark, next to what that budget
guarantees.
""")

code(r'''
DEG = pd.DataFrame({
    "input perturbation: accuracy": {e: INPUT_SUM.loc[e, ("accuracy", "mean")] for e in EPSILONS + EPS_CONTEXT},
    "input perturbation: loss vs baseline (points)": {e: 100 * (BASE["accuracy"] - INPUT_SUM.loc[e, ("accuracy", "mean")])
                                                       for e in EPSILONS + EPS_CONTEXT},
    "DP-SGD: accuracy": {e: DP_SUM.loc[e, ("accuracy", "mean")] for e in EPSILONS},
    "DP-SGD: loss vs non-private network (points)": {e: 100 * (NP_MLP["accuracy"] - DP_SUM.loc[e, ("accuracy", "mean")])
                                                      for e in EPSILONS},
    "likelihood ratio e^ε": {e: math.exp(e) for e in EPSILONS + EPS_CONTEXT},
}).rename_axis("ε")
deg_view = DEG.round(3).astype(object)
deg_view["likelihood ratio e^ε"] = DEG["likelihood ratio e^ε"].map(lambda v: f"{v:.3g}")
display(deg_view.where(DEG.notna(), "–"))
print(f"baseline logistic regression {BASE['accuracy']:.4f}; non-private network {NP_MLP['accuracy']:.4f}; "
      f"clipping only {DP_SUM.loc['clipping only', ('accuracy', 'mean')]:.4f}; "
      f"categorical features only {CAT_ONLY['accuracy']:.4f}; always '<= $50K' {MAJORITY:.4f}")
''')

md(r"""
## Step 3 · Privacy analysis and model evaluation

### 3.1 Income-prediction performance across privacy budgets

Mean ± standard deviation over five runs, on the held-out test set. Precision, recall and F1 refer to the > $50K class.
""")

code(r'''
metric_cols = ["accuracy", "precision", "recall", "F1", "ROC-AUC"]
rows = {("Reference", "baseline logistic regression"): BASE,
        ("Reference", "non-private network"): dict(NP_MLP),
        ("Reference", "network, clipping only"): dict(DP_SUM.loc["clipping only"].xs("mean", level=1))}
for e in EPSILONS:
    rows[("Input perturbation", f"ε = {e:g}")] = dict(INPUT_SUM.loc[e].xs("mean", level=1))
for e in EPSILONS:
    rows[("DP-SGD", f"ε = {e:g}")] = dict(DP_SUM.loc[e].xs("mean", level=1))
COMPARE = pd.DataFrame(rows).T[metric_cols]
STD = pd.DataFrame({("Reference", "non-private network"): dict(DP_SUM.loc["non-private"].xs("std", level=1)),
                    ("Reference", "network, clipping only"): dict(DP_SUM.loc["clipping only"].xs("std", level=1)),
                    **{("Input perturbation", f"ε = {e:g}"): dict(INPUT_SUM.loc[e].xs("std", level=1)) for e in EPSILONS},
                    **{("DP-SGD", f"ε = {e:g}"): dict(DP_SUM.loc[e].xs("std", level=1)) for e in EPSILONS}}).T[metric_cols]
print("Mean over five runs:")
display(COMPARE.round(4))
print("Standard deviation over five runs:")
display(STD.round(4))
''')

md(r"""
### 3.2 Privacy-utility trade-off curves

Accuracy (top) and F1 (bottom) against ε, on a log scale where a smaller ε means stronger privacy. The shaded band marks
the four assigned budgets; the larger budgets are shown for input perturbation only. Error bars are ± one standard
deviation over five runs.
""")

code(r'''
fig, axes = plt.subplots(2, 1, figsize=(7.6, 9.4))
EPS_ALL = EPSILONS + EPS_CONTEXT
for ax, metric in zip(axes, ["accuracy", "F1"]):
    ax.axvspan(0.08, 2.4, color="#f0f0f0", zorder=0)
    ax.text(0.45, 0.5, "assigned\nbudgets", transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=10,
            color="#888888")
    ax.errorbar(EPS_ALL, [INPUT_SUM.loc[e, (metric, "mean")] for e in EPS_ALL],
                yerr=[INPUT_SUM.loc[e, (metric, "std")] for e in EPS_ALL], marker="o", color=COL["input"],
                capsize=3, label="Input perturbation (Laplace) + logistic regression")
    ax.errorbar(EPSILONS, [DP_SUM.loc[e, (metric, "mean")] for e in EPSILONS],
                yerr=[DP_SUM.loc[e, (metric, "std")] for e in EPSILONS], marker="s", color=COL["dpsgd"], capsize=3,
                label="DP-SGD neural network")
    ax.axhline(BASE[metric], color=COL["base"], ls="--", lw=1.2, label="baseline logistic regression (no noise)")
    ax.axhline(NP_MLP[metric], color=COL["np"], ls=":", lw=1.6, label="non-private network")
    ax.axhline(CAT_ONLY[metric], color=COL["input"], ls=(0, (1, 3)), lw=1.4, label="numeric attributes dropped")
    if metric == "accuracy":
        ax.axhline(MAJORITY, color=COL["chance"], ls="-.", lw=1, label="always '≤ $50K'")
    ax.set_xscale("log")
    ax.set_xticks(EPS_ALL)
    ax.set_xticklabels([f"{e:g}" for e in EPS_ALL])
    ax.set_xlabel("privacy budget ε (log scale; smaller = stronger privacy)", fontsize=11)
    ax.set_ylabel(f"test {metric}", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.set_title(f"{metric.capitalize()} versus ε", fontsize=12)
axes[0].legend(fontsize=10, loc="lower right")
plt.tight_layout()
plt.show()
''', tag="fig_tradeoff")

md(r"""
### 3.3 Membership inference attack

A membership inference attack tries to tell whether a given person's record was in the training data (Shokri et al.,
2017). This one is the loss-threshold attack of Yeom et al. (2018): models usually fit their training records better,
so a low loss suggests "member". Every record is scored by its negative loss, and success is measured in two ways:
- the ROC-AUC, where 0.5 is guessing;
- the membership advantage, the largest true-positive rate minus false-positive rate over all thresholds, where 0 is
  guessing.

Two settings are tested.
1. **The models above.** Non-members are all test records; members are the same number of random training records.
2. **A worst case.** On only 1,000 records, a large network (256 hidden units) trained for 400 epochs overfits badly,
   which is what membership attacks exploit. DP-SGD needs a much shorter schedule (20 epochs, expected batch 200,
   clipping norm 0.5), because every step spends privacy budget. The same network is therefore also trained on that
   short schedule without privacy. Comparing DP-SGD with this **short non-private** run separates the effect of DP from
   the effect of training for less time. Results are means of three runs with different records.

Even a model with no leakage shows some advantage by chance on a finite sample. A permutation test estimates that
chance level: membership labels are shuffled 500 times, using one model's scores per setting (the baseline logistic
regression in setting 1, the short non-private run in setting 2). It is an approximate yardstick, not an exact test for
every model.
""")

code(r'''
def membership_attack(prob_fn, Xm, ym, Xn, yn):
    """Loss-threshold membership inference (Yeom et al., 2018)."""
    score = -np.r_[bce(prob_fn(Xm), ym), bce(prob_fn(Xn), yn)]
    member = np.r_[np.ones(len(ym)), np.zeros(len(yn))]
    fpr, tpr, _ = roc_curve(member, score)
    return {"AUC": roc_auc_score(member, score), "advantage": float((tpr - fpr).max()), "fpr": fpr, "tpr": tpr,
            "score": score, "member": member}


def chance_level(score, member, n_perm=500, seed=SEED):
    """95th percentile of the advantage, and the central 95% range of the AUC, when membership is random."""
    rng = np.random.default_rng(seed)
    adv, auc = [], []
    for _ in range(n_perm):
        m = rng.permutation(member)
        f, t_, _ = roc_curve(m, score)
        adv.append((t_ - f).max())
        auc.append(roc_auc_score(m, score))
    return float(np.quantile(adv, 0.95)), (float(np.quantile(auc, 0.025)), float(np.quantile(auc, 0.975)))


# Setting 1: the models from Step 2
rng = np.random.default_rng(SEED)
mem = rng.choice(N_TRAIN, len(yte), replace=False)
Xm, ym, Xn, yn = Xtr[mem], ytr[mem], Xte, yte
targets = {"baseline logistic regression": lambda X: base_lr.predict_proba(X)[:, 1],
           "non-private network": lambda X: predict_mlp(DP_MODELS["non-private"], X)}
for e in EPSILONS:
    targets[f"DP-SGD ε = {e:g}"] = (lambda P: lambda X: predict_mlp(P, X))(DP_MODELS[e])
for e in EPSILONS:
    targets[f"input perturbation ε = {e:g}"] = (lambda m: lambda X: m.predict_proba(X)[:, 1])(INPUT_MODELS[e])
MIA_MAIN = pd.DataFrame({k: {kk: v for kk, v in membership_attack(f, Xm, ym, Xn, yn).items() if kk in ("AUC", "advantage")}
                         for k, f in targets.items()}).T
r0 = membership_attack(targets["baseline logistic regression"], Xm, ym, Xn, yn)
CHANCE_MAIN_ADV, CHANCE_MAIN_AUC = chance_level(r0["score"], r0["member"])
print(f"Setting 1 ({len(yte):,} members vs {len(yte):,} non-members). With random membership, 95% of AUCs fall in "
      f"{CHANCE_MAIN_AUC[0]:.3f}-{CHANCE_MAIN_AUC[1]:.3f} and the advantage stays below {CHANCE_MAIN_ADV:.3f}.")
display(MIA_MAIN.round(4))

# Setting 2: worst case on 1,000 records
N_STRESS = 1000
STRESS_OVERFIT = dict(epochs=400, batch=32, lr=0.1, hidden=256)
STRESS_SHORT = dict(epochs=20, batch=200, lr=0.5, hidden=256)
STRESS_CLIP = 0.5
q_s = STRESS_SHORT["batch"] / N_STRESS
steps_s = int(round(STRESS_SHORT["epochs"] / q_s))
STRESS_SIGMAS = {e: noise_for_epsilon(e, q_s, steps_s) for e in EPSILONS}
STRESS_NAMES = ["overfit, non-private", "short, non-private"] + EPSILONS
t = time.time()
stress_rows, ROC, chances = [], {}, []
for rep in range(3):
    rng = np.random.default_rng(SEED + rep)
    mem = rng.choice(N_TRAIN, N_STRESS, replace=False)
    non = rng.choice(len(yte), N_STRESS, replace=False)
    Xm, ym, Xn, yn = Xtr[mem], ytr[mem], Xte[non], yte[non]
    for name in STRESS_NAMES:
        if name == "overfit, non-private":
            P, _ = train_mlp(Xm, ym, seed=rep, **STRESS_OVERFIT)
        elif name == "short, non-private":
            P, _ = train_mlp(Xm, ym, seed=rep, **STRESS_SHORT)
        else:
            P, _ = train_mlp(Xm, ym, clip=STRESS_CLIP, sigma=STRESS_SIGMAS[name], seed=rep, **STRESS_SHORT)
        res = membership_attack(lambda X: predict_mlp(P, X), Xm, ym, Xn, yn)
        stress_rows.append({"model": name, "repeat": rep, "AUC": res["AUC"], "advantage": res["advantage"],
                            "train accuracy": accuracy_score(ym, predict_mlp(P, Xm) >= 0.5),
                            "test accuracy": accuracy_score(yte, predict_mlp(P, Xte) >= 0.5)})
        if name == "short, non-private":
            chances.append(chance_level(res["score"], res["member"], seed=SEED + rep))
        if rep == 0:
            ROC[name] = res
STRESS_RUNS = pd.DataFrame(stress_rows)
MIA_STRESS = STRESS_RUNS.groupby("model", sort=False)[["train accuracy", "test accuracy", "AUC", "advantage"]].mean()
MIA_STRESS["DP cap on advantage"] = [np.nan, np.nan] + [mia_bound(e, DELTA) for e in EPSILONS]
MIA_STRESS["noise multiplier σ"] = [np.nan, np.nan] + [STRESS_SIGMAS[e] for e in EPSILONS]
CHANCE_ADV = float(np.mean([c[0] for c in chances]))
CHANCE_AUC = (float(np.mean([c[1][0] for c in chances])), float(np.mean([c[1][1] for c in chances])))
RESOLVABLE = [e for e in EPSILONS if mia_bound(e, DELTA) > CHANCE_ADV]
WITHIN_BOUND = all(MIA_STRESS.loc[e, "advantage"] <= mia_bound(e, DELTA) for e in RESOLVABLE)
print(f"\nSetting 2 (worst case, {N_STRESS:,} members vs {N_STRESS:,} non-members, mean of 3 runs, {time.time() - t:.0f}s). "
      f"With random membership the advantage stays below about {CHANCE_ADV:.3f} and 95% of AUCs fall in "
      f"{CHANCE_AUC[0]:.3f}-{CHANCE_AUC[1]:.3f}. Majority-class accuracy is {MAJORITY:.3f}.")
display(MIA_STRESS.round(4).astype(object).where(MIA_STRESS.notna(), "–"))

fig, ax = plt.subplots(2, 1, figsize=(7.6, 9.6))
shades = plt.cm.Greens(np.linspace(0.45, 0.95, len(EPSILONS)))
ax[0].plot(ROC["overfit, non-private"]["fpr"], ROC["overfit, non-private"]["tpr"], color=COL["np"], lw=2.2,
           label=f"overfit, non-private (AUC {MIA_STRESS.loc['overfit, non-private', 'AUC']:.3f})")
ax[0].plot(ROC["short, non-private"]["fpr"], ROC["short, non-private"]["tpr"], color="#b3a9d9", lw=2,
           label=f"short schedule, non-private (AUC {MIA_STRESS.loc['short, non-private', 'AUC']:.3f})")
for e, c in zip(EPSILONS, shades):
    ax[0].plot(ROC[e]["fpr"], ROC[e]["tpr"], color=c, lw=1.4,
               label=f"short schedule, DP-SGD ε = {e:g} (AUC {MIA_STRESS.loc[e, 'AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], color=COL["chance"], ls="--", lw=1, label="guessing")
ax[0].set_xlabel("false-positive rate", fontsize=11)
ax[0].set_ylabel("true-positive rate", fontsize=11)
ax[0].set_title("Attack ROC curves on the worst-case network (one run)", fontsize=12)
ax[0].legend(fontsize=10, loc="lower right")
labels = ["overfit\nnon-private", "short\nnon-private"] + [f"DP-SGD\nε = {e:g}" for e in EPSILONS]
x = np.arange(len(STRESS_NAMES))
adv = [MIA_STRESS.loc[n, "advantage"] for n in STRESS_NAMES]
ax[1].axhspan(0, CHANCE_ADV, color="#e0e0e0", zorder=0, label="95% chance level (no leakage)")
ax[1].bar(x, adv, color=[COL["np"], "#b3a9d9"] + [COL["dpsgd"]] * len(EPSILONS), width=0.6, zorder=2,
          label="measured attack advantage (mean of 3 runs)")
ax[1].hlines([mia_bound(e, DELTA) for e in EPSILONS], x[2:] - 0.32, x[2:] + 0.32, colors="k", lw=2.2, zorder=3,
             label="DP cap: largest advantage any attack can have")
for i, n in enumerate(STRESS_NAMES):
    cap = mia_bound(n, DELTA) if i >= 2 else 1.0
    y_txt = cap + 0.012 if cap - adv[i] < 0.12 else adv[i] + 0.012
    ax[1].text(i, y_txt, f"{adv[i]:.3f}\nacc {MIA_STRESS.loc[n, 'test accuracy']:.0%}", ha="center",
               va="bottom", fontsize=9.5, zorder=4)
ax[1].set_xticks(x)
ax[1].set_xticklabels(labels, fontsize=10.5)
ax[1].set_ylabel("membership advantage (TPR − FPR)", fontsize=11)
ax[1].set_ylim(0, 0.85)
ax[1].set_title("Measured advantage and test accuracy versus the DP cap", fontsize=12)
ax[1].legend(fontsize=10, loc="upper left")
plt.tight_layout()
plt.show()
''', tag="fig_mia")

md(r"""
### 3.4 Individual record protection

Three views of one question: can an attacker single out a specific person?

1. **One person's record before and after noise.** The released numeric attributes of one training record are shown at
   each budget.
2. **Re-identification by linkage.** An attacker knows facts about a target (for example from a public profile), looks
   for the closest row in the released training data, and so learns the rest of that row, including income. Two
   attackers are tested on 500 random targets:
   - **A** knows the target's five numeric attributes, all of which are noised;
   - **B** also knows the seven categorical attributes, which input perturbation releases unchanged.

   Ties are split evenly, so the rate is the chance of picking the target's own row.
3. **Differencing attack on income.** An attacker who knows every other person's income asks "how many people in the
   data earn more than $50K?". Without noise, subtracting the known count reveals the target's income exactly. With the
   Laplace mechanism (Δ = 1), the attacker guesses "> $50K" when the noisy difference exceeds 0.5. The success rate is
   1 − ½e^(−ε/2), and DP caps it at e^ε/(1 + e^ε).
""")

code(r'''
# 1. One person's record
who = int(np.flatnonzero((df.loc[idx_train, "capital-gain"].to_numpy() > 0) & (ytr == 1))[0])
rec = {"original": unscale_numeric(Xtr_num[who:who + 1]).iloc[0]}
for e in EPSILONS:
    rec[f"released, ε = {e:g}"] = unscale_numeric(np.clip(NOISY_NUM[e][who:who + 1], 0, 1)).iloc[0]
print(f"Training record {who} (income > $50K): numeric attributes as stored and as released. The noisy values are "
      "clipped back to the bounds for display, which is post-processing and costs no privacy.")
display(pd.DataFrame(rec).T.round(1))

# 2. Re-identification by linkage
num_key = pd.Series([r.tobytes().hex() for r in np.round(Xtr_num, 9)])
cat_key = cat_frame.iloc[idx_train].astype(str).agg("|".join, axis=1).reset_index(drop=True)
cat_codes = pd.factorize(cat_key)[0]
group = lambda keys: pd.Series(keys).map(pd.Series(keys).value_counts()).to_numpy()
UNIQUE = {"five numeric attributes": float((group(num_key) == 1).mean()),
          "seven categorical attributes": float((group(cat_key) == 1).mean()),
          "all twelve": float((group(num_key + "#" + cat_key) == 1).mean())}
rng = np.random.default_rng(SEED)
tgt = rng.choice(N_TRAIN, 500, replace=False)


def linkage(released, use_categorical):
    hits = []
    for i in tgt:
        cand = np.flatnonzero(cat_codes == cat_codes[i]) if use_categorical else np.arange(N_TRAIN)
        d = np.abs(released[cand] - Xtr_num[i]).sum(1)
        closest = d == d.min()
        hits.append(closest[cand == i][0] / closest.sum())
    return float(np.mean(hits))


REID = pd.DataFrame({k: {"attacker A: numeric only": linkage(rel, False),
                         "attacker B: numeric + categorical": linkage(rel, True)}
                     for k, rel in [("no noise", Xtr_num)] + [(e, NOISY_NUM[e]) for e in EPSILONS + EPS_CONTEXT]}).T
print("Share of training records that are unique on:", {k: f"{v:.1%}" for k, v in UNIQUE.items()})
print(f"Re-identification rate for 500 targets (random guessing: {1 / N_TRAIN:.4%}):")
display(REID.round(4))

# 3. Differencing attack on the >$50K count
rng = np.random.default_rng(SEED)
DIFF = []
for e in EPSILONS:
    noise = rng.laplace(0, 1 / e, 200_000)
    DIFF.append({"epsilon": e, "attacker success (formula)": 1 - 0.5 * math.exp(-e / 2),
                 "attacker success (simulated)": float(((1 + noise) > 0.5).mean()),
                 "DP cap e^ε/(1+e^ε)": math.exp(e) / (1 + math.exp(e)),
                 "typical error on a count, ±b": 1 / e})
DIFF = pd.DataFrame(DIFF).set_index("epsilon")
print("Differencing attack on 'how many earn > $50K?' (100% success without noise; 50% is a coin flip):")
display(DIFF.round(4))

fig, ax = plt.subplots(2, 1, figsize=(7.6, 9.0))
groups = ["no noise"] + EPSILONS + EPS_CONTEXT
xg = np.arange(len(groups))
for off, col, c in [(-0.2, "attacker A: numeric only", COL["input"]), (0.2, "attacker B: numeric + categorical", "#7f3b08")]:
    vals = [100 * REID.loc[g, col] for g in groups]
    ax[0].bar(xg + off, vals, width=0.38, color=c, label=col)
    for xi, v in zip(xg + off, vals):
        if v >= 0.5:
            ax[0].text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=9.5)
ax[0].axvspan(0.5, 4.5, color="#f0f0f0", zorder=0)
ax[0].set_xticks(xg)
ax[0].set_xticklabels(["no\nnoise"] + [f"ε =\n{g:g}" for g in groups[1:]], fontsize=10)
ax[0].set_ylabel("targets re-identified (%)", fontsize=11)
ax[0].set_ylim(0, 105)
ax[0].set_title("Linking a known person to their row in the released data\n(shaded: assigned budgets)", fontsize=12)
ax[0].legend(fontsize=10, loc="upper right")
xd = np.arange(len(EPSILONS))
succ = DIFF["attacker success (formula)"].to_numpy()
ax[1].bar(xd, succ, color=COL["input"], width=0.55, label="attacker success with Laplace noise")
ax[1].hlines(DIFF["DP cap e^ε/(1+e^ε)"], xd - 0.3, xd + 0.3, colors="k", lw=2.2, label="DP cap")
ax[1].axhline(1.0, color=COL["base"], ls="--", label="no noise (100%)")
ax[1].axhline(0.5, color=COL["chance"], ls="-.", label="coin flip")
for i, v in enumerate(succ):
    ax[1].text(i, v / 2, f"{v:.1%}", ha="center", fontsize=10, color="white", fontweight="bold")
ax[1].set_xticks(xd)
ax[1].set_xticklabels([f"ε = {e:g}" for e in EPSILONS], fontsize=10)
ax[1].set_ylim(0, 1.15)
ax[1].set_ylabel("share of correct income guesses", fontsize=11)
ax[1].set_title("Differencing attack on the > $50K count", fontsize=12)
ax[1].legend(fontsize=10, loc="upper left", ncol=2)
plt.tight_layout()
plt.show()
''', tag="fig_individual")

md(r"""
### 3.5 Privacy report and ε selection

The text below is generated from the results above, so it always matches this run. The recommended budget comes from
the validation rule in Step 2.4; the test results here only confirm it.
""")

code(r'''
acc = lambda s, e: s.loc[e, ("accuracy", "mean")]
sd = lambda s, e: s.loc[e, ("accuracy", "std")]
pct = lambda v: f"{100 * v:.1f}%"
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m} × 10{str(int(e)).translate(SUP)}"


np_acc, clip_acc = NP_MLP["accuracy"], acc(DP_SUM, "clipping only")
dp_gap = {e: np_acc - acc(DP_SUM, e) for e in EPSILONS}
se = lambda a, b: math.sqrt((sd(DP_SUM, a) ** 2 + sd(DP_SUM, b) ** 2) / REPEATS)
in_lo, in_hi = min(acc(INPUT_SUM, e) for e in EPSILONS), max(acc(INPUT_SUM, e) for e in EPSILONS)
in_flat = max(abs(acc(INPUT_SUM, e) - CAT_ONLY["accuracy"]) for e in EPSILONS)
recover = next((e for e in EPS_CONTEXT if acc(INPUT_SUM, e) - CAT_ONLY["accuracy"] > 0.005), None)
upper = [e for e in EPSILONS if e >= 0.5]
gap_upper = np.mean([dp_gap[e] for e in upper])
noise_part = np.mean([clip_acc - acc(DP_SUM, e) for e in upper])
clip_part = np_acc - clip_acc
small_gap = all(dp_gap[e] <= 2 * se("non-private", e) for e in upper)

if small_gap:
    cost_txt = (f"At ε ≥ 0.5 the difference from the non-private network was within twice its standard error over "
                f"five runs, so it is not distinguishable from run-to-run variation.")
elif noise_part <= 0.001:
    cost_txt = (f"At ε ≥ 0.5 DP-SGD lost {100 * gap_upper:.1f} points on average. The clipping-only network, which adds "
                f"no noise, gave {pct(clip_acc)}, so the loss comes from clipping, and the noise itself cost no measurable "
                f"accuracy at these budgets (five runs per model).")
else:
    cost_txt = (f"At ε ≥ 0.5 DP-SGD lost {100 * gap_upper:.1f} points on average. The clipping-only network gave "
                f"{pct(clip_acc)}, which suggests that roughly {100 * clip_part:.1f} points come from clipping and "
                f"{100 * noise_part:.1f} from noise; with five runs per model this split is approximate.")
recall_txt = (f"Recall for the > $50K class fell from {NP_MLP['recall']:.3f} without privacy to "
              f"{DP_SUM.loc[EPSILONS[1], ('recall', 'mean')]:.3f} at ε = {EPSILONS[1]:g} and "
              f"{DP_SUM.loc[EPSILONS[0], ('recall', 'mean')]:.3f} at ε = {EPSILONS[0]:g}, while precision moved from "
              f"{NP_MLP['precision']:.3f} to {DP_SUM.loc[EPSILONS[1], ('precision', 'mean')]:.3f} and "
              f"{DP_SUM.loc[EPSILONS[0], ('precision', 'mean')]:.3f}"
              + (": privacy costs most in finding high earners." if NP_MLP['recall'] - DP_SUM.loc[EPSILONS[1], ('recall', 'mean')]
                 > NP_MLP['precision'] - DP_SUM.loc[EPSILONS[1], ('precision', 'mean')]
                 else ", so privacy costs a little in both finding high earners and being right when flagging them."))
main_in = CHANCE_MAIN_AUC[0] <= MIA_MAIN["AUC"].min() and MIA_MAIN["AUC"].max() <= CHANCE_MAIN_AUC[1]
ov, sh = MIA_STRESS.loc["overfit, non-private"], MIA_STRESS.loc["short, non-private"]
dp_adv = {e: MIA_STRESS.loc[e, "advantage"] for e in EPSILONS}
dp_test = {e: MIA_STRESS.loc[e, "test accuracy"] for e in EPSILONS}
useful = [e for e in EPSILONS if dp_test[e] > MAJORITY]
unresolved = [e for e in EPSILONS if e not in RESOLVABLE]
reidA = {e: REID.loc[e, "attacker A: numeric only"] for e in EPSILONS}
reidB = {e: REID.loc[e, "attacker B: numeric + categorical"] for e in EPSILONS}
star_txt = f"ε = {EPS_STAR:g}" if EPS_STAR is not None else "none of the assigned budgets"

if WITHIN_BOUND:
    bound_txt = "Every measured advantage stayed under its DP cap"
else:
    bound_txt = "At least one measured advantage exceeded its DP cap by more than the chance level explains, which should be investigated"
if unresolved:
    bound_txt += (f"; at ε = {', '.join(f'{e:g}' for e in unresolved)} the cap is below this experiment's chance level, "
                  "so the experiment cannot test it there")

report = f"""
**Utility.** The baseline logistic regression reached {pct(BASE['accuracy'])} accuracy (F1 {BASE['F1']:.3f}), against
{pct(MAJORITY)} for always predicting "≤ $50K". With **input perturbation**, Laplace noise of scale 5/ε on the five numeric
attributes gave {f"{pct(in_lo)} accuracy at every assigned budget" if pct(in_lo) == pct(in_hi) else f"{pct(in_lo)}–{pct(in_hi)} accuracy across the assigned budgets"},
{"the same as" if 100 * in_flat < 0.05 else f"within {100 * in_flat:.1f} points of"} a model that drops the numeric attributes altogether ({pct(CAT_ONLY['accuracy'])}). The noise
(standard deviation {BUDGET.loc[2.0, 'noise SD for age (years)']:.0f} years of age even at ε = 2) erases the numeric
attributes, and the model falls back on the categorical ones, which this mechanism does not protect.
{f"Accuracy rose more than half a point above that level only from ε = {recover:g} upward, where the guarantee is weak (e^ε ≈ {sci(math.exp(recover))})." if recover else "Accuracy had not risen more than half a point above that level even at ε = 50."}
**DP-SGD** reached {", ".join(f"{pct(acc(DP_SUM, e))} at ε = {e:g}" for e in EPSILONS)}, against
{pct(np_acc)} for the separately tuned non-private network. {cost_txt} {recall_txt}

**Membership inference.** Against the models trained on the full training set, the loss-threshold attack's AUC was
{MIA_MAIN['AUC'].min():.3f}–{MIA_MAIN['AUC'].max():.3f}, {"inside" if main_in else "close to"} the range expected by chance
({CHANCE_MAIN_AUC[0]:.3f}–{CHANCE_MAIN_AUC[1]:.3f}), so models that generalize well leak little even without DP. In the
worst case (1,000 records), the overfit network leaked clearly (AUC {ov['AUC']:.3f}, advantage {ov['advantage']:.3f}).
Training for less time reduced but did not remove the leak: the short non-private run kept advantage {sh['advantage']:.3f}
at {pct(sh['test accuracy'])} test accuracy. DP-SGD on the same short schedule {"cut the advantage to" if max(dp_adv.values()) < sh['advantage'] else "left the advantage at"}
{", ".join(f"{dp_adv[e]:.3f} at ε = {e:g}" for e in EPSILONS)} (chance level about {CHANCE_ADV:.3f}).
{bound_txt}. On so few records, DP also cost accuracy: test accuracy was {", ".join(f"{pct(dp_test[e])}" for e in EPSILONS)}
at those budgets, {("so none beat" if not useful else f"so only ε = {' and '.join(f'{e:g}' for e in useful)} beat") + f" always predicting the majority class ({pct(MAJORITY)})" if len(useful) < len(EPSILONS) else f"all above the majority-class rate ({pct(MAJORITY)})"}.
Small datasets pay more for the same ε, because the noise is set by ε while the signal grows with the number of records.
Measured attacks are only a lower bound on leakage; the DP guarantee is the upper bound, and it caps any membership attack
at an advantage of {", ".join(f"{mia_bound(e, DELTA):.3f} for ε = {e:g}" for e in EPSILONS)}.

**Individual records.** Without noise, {pct(UNIQUE['five numeric attributes'])} of people are unique on the five
numeric attributes, and an attacker who knows them finds the target's row {pct(REID.loc['no noise', 'attacker A: numeric only'])} of the time.
In the noisy data, {"that attacker found none of the " + str(len(tgt)) + " targets at any assigned budget" if round(max(reidA.values()) * len(tgt)) == 0 else f"that attacker found at most {round(max(reidA.values()) * len(tgt))} of {len(tgt)} targets at any assigned budget"}. But the categorical
attributes are released in the clear: an attacker who also knows them found {pct(min(reidB.values()))}–{pct(max(reidB.values()))}
of targets at every assigned budget ({pct(REID.loc['no noise', 'attacker B: numeric + categorical'])} without noise), and with each
row comes that person's true income. A differencing attack on a noise-free count of high earners reveals any one person's
income with certainty; with the Laplace mechanism its success fell to
{", ".join(f"{pct(DIFF.loc[e, 'attacker success (formula)'])} at ε = {e:g}" for e in EPSILONS)}.

**Recommended budget.** On validation data, the smallest assigned budget within one point of the non-private network
was **{star_txt}**.
{f"On the test set it was {abs(100 * dp_gap[EPS_STAR]):.1f} points {'below' if dp_gap[EPS_STAR] > 0 else 'above'} the non-private network, and its guarantee caps any membership attacker's advantage at {mia_bound(EPS_STAR, DELTA):.3f}." if EPS_STAR is not None else "The budget must therefore be chosen by how much accuracy the use case can give up."}
For deployment:
- **A model shared outside the organization, or used for credit or employment decisions:** use DP-SGD at
  {star_txt}. Larger budgets add little accuracy here but weaken the guarantee quickly (e^ε = {math.exp(2):.1f} at ε = 2).
- **Aggregate statistics** such as counts of high earners: release them with the Laplace mechanism at ε ≤ 0.5. The
  typical error is about {1 / 0.5:.0f} people on counts of thousands, and a differencing attacker succeeds at most
  {pct(DIFF.loc[0.5, 'attacker success (formula)'])} of the time.
- **Releasing record-level data:** input perturbation of the numeric columns is not enough. It removes their value while
  the categorical columns still re-identify {pct(min(reidB.values()))}–{pct(max(reidB.values()))} of people and expose their
  income. Train with DP-SGD or answer aggregate queries instead.

In every case the budget must cover all releases about the same people, because ε adds up across them.
"""
display(Markdown(report))
''', tag="assessment")

md(r"""
### Machine-readable summary

The cell below prints every result above as JSON. The PDF report is generated from this output, so its numbers match
this run exactly.
""")

code(r'''
r6 = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 6)
K = lambda k: f"{k:g}" if isinstance(k, float) else str(k)
summary = {
    "versions": VERSIONS,
    "config": {"epsilons": EPSILONS, "eps_context": EPS_CONTEXT, "delta": DELTA, "repeats": REPEATS,
               "bounds": BOUNDS, "sens_l1": SENS_L1, "dp_sgd": DP_CFG, "non_private": NP_CFG, "q": r6(q_main),
               "steps": steps_main, "stress_overfit": STRESS_OVERFIT, "stress_short": STRESS_SHORT,
               "stress_clip": STRESS_CLIP, "stress_n": N_STRESS},
    "data": {"n_raw": int(len(raw)), "n_dedup": int(len(df)), "n_train": int(N_TRAIN), "n_test": int(len(yte)),
             "pos_rate": r6(y_all.mean()), "n_features": int(Xtr.shape[1]), "n_cat": int(len(CAT_COLS))},
    "baseline": {k: r6(v) for k, v in BASE.items()}, "cat_only": {k: r6(v) for k, v in CAT_ONLY.items()},
    "majority": r6(MAJORITY),
    "budget": {K(e): {"b": r6(BUDGET.loc[e, "Laplace scale b = 5/ε"]),
                      "age_sd": r6(BUDGET.loc[e, "noise SD for age (years)"])} for e in EPSILONS + EPS_CONTEXT},
    "sigmas": {K(e): r6(s) for e, s in SIGMAS.items()},
    "input": {K(e): {m: {"mean": r6(INPUT_SUM.loc[e, (m, "mean")]), "std": r6(INPUT_SUM.loc[e, (m, "std")])}
                     for m in metric_cols} for e in EPSILONS + EPS_CONTEXT},
    "dpsgd": {K(k): {m: {"mean": r6(DP_SUM.loc[k, (m, "mean")]), "std": r6(DP_SUM.loc[k, (m, "std")])} for m in metric_cols}
              for k in DP_SUM.index},
    "val_acc": {K(k): r6(v) for k, v in VAL_ACC.items()}, "eps_star": EPS_STAR,
    "accountant_check_max_diff": r6(ACCOUNTANT_CHECK), "grad_check": r6(worst),
    "mia_main": {k: {"AUC": r6(v["AUC"]), "advantage": r6(v["advantage"])} for k, v in MIA_MAIN.iterrows()},
    "mia_main_chance": {"AUC_lo": r6(CHANCE_MAIN_AUC[0]), "AUC_hi": r6(CHANCE_MAIN_AUC[1]), "advantage": r6(CHANCE_MAIN_ADV)},
    "mia_stress": {K(k): {c: r6(v[c]) for c in ["train accuracy", "test accuracy", "AUC", "advantage",
                                                "DP cap on advantage", "noise multiplier σ"]}
                   for k, v in MIA_STRESS.iterrows()},
    "mia_stress_chance": {"AUC_lo": r6(CHANCE_AUC[0]), "AUC_hi": r6(CHANCE_AUC[1]), "advantage": r6(CHANCE_ADV)},
    "within_bound": bool(WITHIN_BOUND), "unresolved_eps": unresolved,
    "unique": {k: r6(v) for k, v in UNIQUE.items()},
    "reid": {K(k): {c: r6(v[c]) for c in REID.columns} for k, v in REID.iterrows()},
    "reid_targets": int(len(tgt)),
    "differencing": {K(e): {"success": r6(DIFF.loc[e, "attacker success (formula)"]),
                            "cap": r6(DIFF.loc[e, "DP cap e^ε/(1+e^ε)"])} for e in EPSILONS},
    "recover_eps": recover, "input_flat_pts": r6(100 * in_flat),
    "cost": {"small_gap": bool(small_gap), "gap_upper": r6(gap_upper), "clip_part": r6(clip_part),
             "noise_part": r6(noise_part)},
    "runtime_min": round((time.time() - T0) / 60, 1),
}
print(json.dumps(summary, indent=1, ensure_ascii=False))
''', tag="summary")

md(r"""
## References

Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., & Zhang, L. (2016). Deep learning with
differential privacy. In *Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security*
(pp. 308–318). ACM. https://doi.org/10.1145/2976749.2978318

Balle, B., Barthe, G., Gaboardi, M., Hsu, J., & Sato, T. (2020). Hypothesis testing interpretations and Rényi
differential privacy. In S. Chiappa & R. Calandra (Eds.), *Proceedings of the Twenty Third International Conference on
Artificial Intelligence and Statistics* (Vol. 108, pp. 2496–2506). PMLR. https://proceedings.mlr.press/v108/balle20a.html

Becker, B., & Kohavi, R. (1996). *Adult* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

Dwork, C., McSherry, F., Nissim, K., & Smith, A. (2006). Calibrating noise to sensitivity in private data analysis. In
S. Halevi & T. Rabin (Eds.), *Theory of cryptography* (pp. 265–284). Springer. https://doi.org/10.1007/11681878_14

Dwork, C., & Roth, A. (2014). The algorithmic foundations of differential privacy. *Foundations and Trends in
Theoretical Computer Science, 9*(3–4), 211–407. https://doi.org/10.1561/0400000042

Kairouz, P., Oh, S., & Viswanath, P. (2015). The composition theorem for differential privacy. In F. Bach & D. Blei
(Eds.), *Proceedings of the 32nd International Conference on Machine Learning* (Vol. 37, pp. 1376–1385). PMLR.
https://proceedings.mlr.press/v37/kairouz15.html

Mironov, I., Talwar, K., & Zhang, L. (2019). *Rényi differential privacy of the sampled Gaussian mechanism*
(arXiv:1908.10530). arXiv. https://doi.org/10.48550/arXiv.1908.10530

Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017). Membership inference attacks against machine learning
models. In *2017 IEEE Symposium on Security and Privacy* (pp. 3–18). IEEE. https://doi.org/10.1109/SP.2017.41

Yeom, S., Giacomelli, I., Fredrikson, M., & Jha, S. (2018). Privacy risk in machine learning: Analyzing the connection
to overfitting. In *2018 IEEE 31st Computer Security Foundations Symposium* (pp. 268–282). IEEE.
https://doi.org/10.1109/CSF.2018.00027
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": []}
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
