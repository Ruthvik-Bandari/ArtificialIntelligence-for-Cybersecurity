"""Build the Module 6 lab notebook (cells defined here; executed with nbconvert or in Colab).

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
# Adversarial Attacks and Defenses for a Neural-Network Intrusion Detection System (CICIDS-2017)

**AI for Cybersecurity, Module 6 Lab** · Ruthvik Nath Bandari · Northeastern University

This notebook trains a neural-network intrusion detection system (IDS) on the CICIDS-2017 network flows, attacks it with
the Fast Gradient Sign Method (FGSM), measures which attacks can be hidden and how easily, and then builds and compares
defenses: adversarial training, an ensemble with majority voting, input preprocessing and gradient masking.

Runs on Google Colab (CPU is enough) with *Runtime → Run all* in about 5–10 minutes.

| Deliverable | Where |
|---|---|
| FGSM attack implementation and adversarial examples (ε = 0.01, 0.1, 0.3) | Step 1 |
| Vulnerability assessment: per-attack-type, targeted vs untargeted, transferability, minimum ε | Step 2 |
| Robust defense system: adversarial training + ensemble, preprocessing, gradient masking | Step 3 |
| Security evaluation and deployment recommendations, reflection | Step 4 |
""")

md("## Setup")

code(r'''
import glob
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import Markdown, display

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.float_format", "{:.4f}".format)
EPSILONS = [0.01, 0.1, 0.3]
print("PyTorch", torch.__version__, "on", DEVICE)
''')

md(r"""
## Step 1 · Model setup and FGSM attack implementation

### 1.1 Load CICIDS-2017

CICIDS-2017 (Sharafaldin et al., 2018) is five days of real network traffic from the Canadian Institute for
Cybersecurity, turned into 2.8 million labelled flows with about 80 features each (duration, packet counts, bytes,
inter-arrival times, TCP flags, header lengths, window sizes). The official download at
[unb.ca/cic/datasets/ids-2017.html](https://www.unb.ca/cic/datasets/ids-2017.html) now sits behind a registration form,
so the notebook loads a public Kaggle mirror of the eight official *MachineLearningCVE* CSV files
(`chethuhn/network-intrusion-dataset`, same file names and the same 2,830,743 flows) with `kagglehub`, which needs no
login.

**Protocols.** These CSV files have no *Protocol* column, so protocol enters the model indirectly: through the
destination port (the service), the TCP flag counts (FIN, SYN, RST, PSH, ACK, URG) and the header lengths.
""")

code(r'''
import kagglehub

data_dir = Path(kagglehub.dataset_download("chethuhn/network-intrusion-dataset"))
files = sorted(glob.glob(str(data_dir / "**" / "*.pcap_ISCX.csv"), recursive=True))
print(len(files), "files:", [Path(f).name for f in files])

t0 = time.time()
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
raw.columns = raw.columns.str.strip()
num_cols = raw.columns.drop("Label")
raw[num_cols] = raw[num_cols].astype("float32")      # halves memory on Colab
raw["Label"] = raw["Label"].astype(str).map(lambda s: re.sub(r"[^\x20-\x7E]+", "-", s).strip())
print(f"{len(raw):,} flows × {raw.shape[1]} columns loaded in {time.time() - t0:.0f}s")
raw["Label"].value_counts().to_frame("flows")
''')

md(r"""
### 1.2 Clean the data and build a balanced working sample

* Rows with infinite or missing values (from divide-by-zero rates such as *Flow Bytes/s*) and exact duplicate rows are
  dropped; the 8 constant columns and the duplicated *Fwd Header Length.1* column are removed.
* BENIGN flows outnumber attacks 4 to 1, and three attack types have fewer than 40 flows. To keep the notebook fast and
  every attack type represented, the working sample keeps up to 60,000 BENIGN flows and up to 6,000 flows of each attack
  type (all flows of the rare ones). The split into training and test data is stratified 70/30.
""")

code(r'''
n_raw = len(raw)
df = raw.replace([np.inf, -np.inf], np.nan).dropna()
n_bad = len(raw) - len(df)
n_dup_before = len(df)
df = df.drop_duplicates()
n_dup = n_dup_before - len(df)
drop_cols = [c for c in df.columns if c != "Label" and df[c].nunique() <= 1] + ["Fwd Header Length.1"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])
FEATURES = [c for c in df.columns if c != "Label"]
print(f"Removed {n_bad:,} rows with inf/NaN and {n_dup:,} duplicates; {len(FEATURES)} features kept")

CAP_BENIGN, CAP_ATTACK = 60_000, 6_000
parts = [g.sample(min(len(g), CAP_BENIGN if lab == "BENIGN" else CAP_ATTACK), random_state=SEED)
         for lab, g in df.groupby("Label")]
data = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
del raw, df, parts
import gc; gc.collect()

CLASSES = ["BENIGN"] + sorted(c for c in data["Label"].unique() if c != "BENIGN")
BENIGN = 0
cls_idx = {c: i for i, c in enumerate(CLASSES)}
y_all = data["Label"].map(cls_idx).values
X_df = data[FEATURES].astype("float64")

X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(X_df.values, y_all, test_size=0.3, stratify=y_all, random_state=SEED)
print(f"Working sample: {len(data):,} flows ({(y_all == BENIGN).sum():,} BENIGN, {(y_all != BENIGN).sum():,} attacks, "
      f"{len(CLASSES) - 1} attack types)")
print(f"Train {len(y_tr):,} · Test {len(y_te):,}")
pd.Series(data["Label"]).value_counts().to_frame("flows in sample")
''')

md(r"""
### 1.3 Feature scaling

Flow features span many orders of magnitude (a duration can be 1 µs or 2 minutes), so each value is first compressed
with a signed log, *sign(x)·log(1+|x|)*, and then min-max scaled to **[0, 1]** using the training data only. All FGSM
perturbations are made in this scaled space, so **ε = 0.1 means each feature may move by up to 10% of its observed
range**, and adversarial flows are clipped back into [0, 1].
""")

code(r'''
def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))

scaler = MinMaxScaler().fit(slog(X_tr_raw))
X_tr = np.clip(scaler.transform(slog(X_tr_raw)), 0, 1).astype("float32")
X_te = np.clip(scaler.transform(slog(X_te_raw)), 0, 1).astype("float32")
Xtr_tensor, ytr_t = torch.tensor(X_tr), torch.tensor(y_tr)
Xtr_t = Xtr_tensor
Xte_t, yte_t = torch.tensor(X_te), torch.tensor(y_te)
print("Scaled feature range:", X_tr.min(), "to", X_tr.max(), "| features:", X_tr.shape[1])
''')

md(r"""
### 1.4 Baseline neural-network IDS

A multilayer perceptron (two hidden layers of 128 and 64 units, ReLU, dropout) classifies each flow into BENIGN or one of
the 14 attack types. Class weights (inverse square-root of class frequency) stop the large classes from drowning out
the rare ones.
""")

code(r'''
class MLP(nn.Module):
    def __init__(self, d_in, n_out, hidden=(128, 64), p=0.2):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(p)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


counts = np.bincount(y_tr, minlength=len(CLASSES))
CLASS_W = torch.tensor((counts.max() / counts) ** 0.5, dtype=torch.float32)
CLASS_W = CLASS_W / CLASS_W.mean()


def fgsm(model, x, y, eps, targeted=False, target=BENIGN):
    """One-step FGSM in the scaled [0, 1] feature space.
    Untargeted: step UP the loss of the true class (any wrong prediction counts).
    Targeted:   step DOWN the loss of the target class (push the flow toward BENIGN)."""
    model.eval()
    x = x.clone().detach().to(DEVICE).requires_grad_(True)
    labels = torch.full_like(y, target) if targeted else y
    loss = F.cross_entropy(model(x), labels.to(DEVICE))
    grad, = torch.autograd.grad(loss, x)
    step = -eps * grad.sign() if targeted else eps * grad.sign()
    return (x + step).clamp(0, 1).detach().cpu()


def train_mlp(hidden=(128, 64), epochs=20, adv_eps=None, seed=SEED, lr=1e-3, bs=512, X_train=None):
    """Train an MLP. With adv_eps, each batch is half clean and half FGSM examples crafted on the current model
    (targeted-to-BENIGN for attack flows, untargeted for benign flows)."""
    Xtr_t = Xtr_tensor if X_train is None else X_train
    torch.manual_seed(seed)
    model = MLP(X_tr.shape[1], len(CLASSES), hidden).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = CLASS_W.to(DEVICE)
    n = len(ytr_t)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            if adv_eps is not None:
                eps = float(np.random.choice(adv_eps))
                half = len(idx) // 2
                x_u = fgsm(model, xb[:half], yb[:half], eps)
                x_t = fgsm(model, xb[:half], yb[:half], eps, targeted=True)
                is_atk = (yb[:half] != BENIGN)
                x_adv = torch.where(is_atk.unsqueeze(1), x_t, x_u)
                xb = torch.cat([xb[half:], x_adv]); yb = torch.cat([yb[half:], yb[:half]])
            model.train()
            opt.zero_grad()
            loss = F.cross_entropy(model(xb.to(DEVICE)), yb.to(DEVICE), weight=w)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, bs=8192):
    model.eval()
    X = X if torch.is_tensor(X) else torch.tensor(X)
    return torch.cat([model(X[i:i + bs].to(DEVICE)).argmax(1).cpu() for i in range(0, len(X), bs)]).numpy()


t0 = time.time()
base = train_mlp()
pred_clean = predict(base, Xte_t)
base_acc = accuracy_score(y_te, pred_clean)
base_f1 = f1_score(y_te, pred_clean, average="macro")
atk = y_te != BENIGN
base_det = (pred_clean[atk] != BENIGN).mean()
base_fpr = (pred_clean[~atk] != BENIGN).mean()
print(f"Baseline MLP trained in {time.time() - t0:.0f}s")
print(f"Accuracy {base_acc:.4f} · macro-F1 {base_f1:.4f} · attack flows detected {base_det:.4f} · "
      f"false-alarm rate {base_fpr:.4f}")
print(classification_report(y_te, pred_clean, target_names=CLASSES, digits=3, zero_division=0))
''')

md(r"""
### 1.5 FGSM attack and adversarial examples

FGSM (Goodfellow et al., 2015) takes **one step of size ε in the direction of the sign of the loss gradient** with
respect to the input:

* **Untargeted:** *x′ = clip(x + ε·sign(∇ₓ L(f(x), y)))* — any wrong prediction is a success.
* **Targeted (evasion):** *x′ = clip(x − ε·sign(∇ₓ L(f(x), BENIGN)))* — push an attack flow toward *BENIGN*.

**Attack success rate (evasion)** = of the attack flows the IDS detected correctly as attacks, the share that are
classified *BENIGN* after the perturbation, i.e. real attacks that become undetected.
""")

code(r'''
det_mask = atk & (pred_clean != BENIGN)           # attack flows the IDS caught before any perturbation
X_det, y_det = Xte_t[det_mask], yte_t[det_mask]


def attack_metrics(model, X, y, eps, targeted, src_model=None):
    """Craft FGSM on src_model (default: the model itself) and score it on model."""
    X_adv = fgsm(src_model or model, X, y, eps, targeted=targeted)
    p = predict(model, X_adv)
    return X_adv, {"evasion (→ BENIGN)": (p == BENIGN).mean(),
                   "any misclassification": (p != y.numpy()).mean(),
                   "still detected as attack": (p != BENIGN).mean()}


rows, ADV = [], {}
for eps in EPSILONS:
    for targeted in (False, True):
        X_adv, m = attack_metrics(base, X_det, y_det, eps, targeted)
        ADV[(eps, targeted)] = X_adv
        rows.append({"epsilon": eps, "attack": "targeted → BENIGN" if targeted else "untargeted", **m})
fgsm_table = pd.DataFrame(rows).set_index(["epsilon", "attack"])
print(f"Attack flows detected before perturbation: {len(y_det):,}")
fgsm_table
''')

code(r'''
# Clean accuracy of the whole test set under untargeted FGSM (BENIGN flows perturbed too)
acc_under_attack = {eps: accuracy_score(y_te, predict(base, fgsm(base, Xte_t, yte_t, eps))) for eps in EPSILONS}
print("Baseline accuracy on the full test set under untargeted FGSM:",
      {f"ε={e}": round(a, 4) for e, a in acc_under_attack.items()})

# One adversarial example, shown in original units for the 8 features that changed most
i = int(np.where(y_det.numpy() == cls_idx["DDoS"])[0][0]) if "DDoS" in cls_idx else 0
x0, x1 = X_det[i:i + 1], ADV[(0.1, True)][i:i + 1]
def inv(z):
    v = scaler.inverse_transform(z.numpy())
    return np.sign(v) * np.expm1(np.abs(v))
d = pd.DataFrame({"feature": FEATURES, "original": inv(x0)[0], "adversarial (ε=0.1)": inv(x1)[0],
                  "scaled change": (x1 - x0).numpy()[0]})
d = d.reindex(d["scaled change"].abs().sort_values(ascending=False).index).head(8).set_index("feature")
print(f"Example: a {CLASSES[int(y_det[i])]} flow; prediction before = {CLASSES[predict(base, x0)[0]]}, "
      f"after targeted FGSM ε=0.1 = {CLASSES[predict(base, x1)[0]]}")
d
''')

code(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
t = fgsm_table.reset_index()
sns.barplot(data=t, x="epsilon", y="evasion (→ BENIGN)", hue="attack", palette=["#9AA3AF", "#C0392B"], ax=ax[0])
for c in ax[0].containers:
    ax[0].bar_label(c, fmt="%.2f", fontsize=9)
ax[0].set(title="Detected attack flows hidden as BENIGN", ylabel="Attack success rate (evasion)", ylim=(0, 1.05))
sns.barplot(data=t, x="epsilon", y="any misclassification", hue="attack", palette=["#9AA3AF", "#C0392B"], ax=ax[1])
for c in ax[1].containers:
    ax[1].bar_label(c, fmt="%.2f", fontsize=9)
ax[1].set(title="Any wrong prediction", ylabel="Share of detected attack flows", ylim=(0, 1.05))
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_fgsm.png", dpi=200, bbox_inches="tight"); plt.show()
''', tag="fig_fgsm")

md(r"""
## Step 2 · Vulnerability analysis and advanced attacks

### 2.1 Which attack types are most vulnerable?
""")

code(r'''
y_det_np = y_det.numpy()
vuln = {}
for eps in EPSILONS:
    p = predict(base, ADV[(eps, True)])
    vuln[f"ε={eps}"] = pd.Series(p == BENIGN).groupby(y_det_np).mean()
vuln = pd.DataFrame(vuln)
vuln.index = [CLASSES[i] for i in vuln.index]
vuln["detected flows"] = pd.Series(y_det_np).value_counts().reindex([cls_idx[c] for c in vuln.index]).values
vuln = vuln.sort_values("ε=0.1", ascending=False)

fig, ax = plt.subplots(figsize=(10, 5.5))
vv = vuln[[f"ε={e}" for e in EPSILONS]]
sns.heatmap(vv, annot=True, fmt=".2f", cmap="Reds", vmin=0, vmax=1, cbar_kws={"label": "evasion rate"}, ax=ax)
ax.set(title="Targeted FGSM: share of detected flows hidden as BENIGN, by attack type", xlabel="", ylabel="")
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_vuln.png", dpi=200, bbox_inches="tight"); plt.show()
vuln
''', tag="fig_vuln")

md(r"""
Two cautions when reading the heatmap: Heartbleed, SQL injection and Infiltration have only a handful of detected test
flows, so their 100% figures are anecdotal; and a few types are hidden slightly *less* often at ε = 0.3 than at ε = 0.1,
because one large FGSM step can overshoot past the BENIGN region into another class.

### 2.2 Targeted versus untargeted attacks

An untargeted attack only needs *some* wrong label, and often just turns one attack type into another (still an alert).
A targeted attack aims at the one label that matters to an attacker, *BENIGN*. The table compares how often each one
produces any error versus a real evasion, and where the untargeted predictions land.
""")

code(r'''
tvu = fgsm_table.unstack("attack")
display(tvu.round(4))
p_u = predict(base, ADV[(0.1, False)])
landing = pd.Series([CLASSES[k] for k in p_u[p_u != y_det_np]]).value_counts(normalize=True)
untargeted_to_other_attack = float(1 - landing.get("BENIGN", 0.0))
landing = landing.head(6)
print("Untargeted ε=0.1: where the misclassified attack flows land")
print(landing.round(3).to_string())
''')

md(r"""
### 2.3 Transferability to other architectures

Adversarial flows are crafted on the baseline MLP (white-box) and then given, unchanged, to models the attacker never
saw: a deeper and wider MLP trained with a different seed, a logistic-regression network, and a random forest (no
gradients at all). If they still evade, an attacker only needs a *substitute* model, not access to the real IDS. (A random forest decides
with hard thresholds on single features, so a small push that crosses one threshold can flip a whole branch; that is one
plausible reason it can be even easier to fool than the network the examples were crafted on.)
""")

code(r'''
t0 = time.time()
mlp_b = train_mlp(hidden=(256, 128, 64), seed=7)
logreg = train_mlp(hidden=(), seed=11, lr=5e-3)
rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=SEED,
                            class_weight="balanced_subsample").fit(X_tr, y_tr)
print(f"Three target models trained in {time.time() - t0:.0f}s")
TARGETS = {"Baseline MLP (white-box)": lambda X: predict(base, X), "Deeper MLP": lambda X: predict(mlp_b, X),
           "Logistic regression": lambda X: predict(logreg, X), "Random forest": lambda X: rf.predict(np.asarray(X))}

rows = []
for name, f in TARGETS.items():
    clean_p = f(Xte_t)
    caught = atk & (clean_p != BENIGN)
    Xs, ys = Xte_t[caught], yte_t[caught]
    r = {"model": name, "clean accuracy": accuracy_score(y_te, clean_p)}
    for eps in EPSILONS:
        r[f"evasion ε={eps}"] = (f(fgsm(base, Xs, ys, eps, targeted=True)) == BENIGN).mean()
    rows.append(r)
transfer = pd.DataFrame(rows).set_index("model")
transfer
''')

md(r"""
### 2.4 Perturbation bounds: the minimum ε that fools the IDS

For each detected attack flow, targeted FGSM is repeated over a fine grid of ε values (0.002 to 0.5) and the smallest ε
that turns the prediction into BENIGN is recorded. Flows that are never hidden within ε ≤ 0.5 count as *not fooled*.
""")

code(r'''
GRID = np.unique(np.round(np.concatenate([np.linspace(0.002, 0.05, 25), np.linspace(0.06, 0.5, 23)]), 4))
min_eps = np.full(len(y_det), np.nan)
for e in GRID:
    still = np.isnan(min_eps)
    if not still.any():
        break
    idx = np.where(still)[0]
    p = predict(base, fgsm(base, X_det[idx], y_det[idx], float(e), targeted=True))
    min_eps[idx[p == BENIGN]] = e

me = pd.DataFrame({"type": [CLASSES[k] for k in y_det_np], "min_eps": min_eps})
bounds = me.groupby("type")["min_eps"].agg(
    median="median", p25=lambda s: s.quantile(0.25), fooled_within_05=lambda s: s.notna().mean())
bounds["detected flows"] = me.groupby("type").size()
bounds = bounds.sort_values("median")
ranked = bounds[bounds["detected flows"] >= 100]
tie = lambda v: " and ".join(ranked.index[np.isclose(ranked["median"], v)])
most, least = tie(ranked["median"].min()), tie(ranked["median"].max())
most_eps, least_eps = float(ranked["median"].min()), float(ranked["median"].max())
overall_median_eps = float(np.nanmedian(min_eps))
fooled_any = float(np.isfinite(min_eps).mean())

fig, ax = plt.subplots(figsize=(9, 4))
for t_ in bounds.index[:6]:
    s = me.loc[me["type"] == t_, "min_eps"].fillna(np.inf).sort_values()
    ax.step(np.r_[0, s.values], np.r_[0, np.arange(1, len(s) + 1) / len(s)], where="post", label=t_)
ax.axvline(0.1, color="grey", ls="--", lw=1)
ax.set(xlim=(0, 0.5), ylim=(0, 1.02), xlabel="ε (share of feature range)", ylabel="Share of flows hidden as BENIGN",
       title="Minimum ε needed to hide a detected attack (6 most fragile types)")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_mineps.png", dpi=200, bbox_inches="tight"); plt.show()
print(f"Median minimum ε over all detected attack flows: {overall_median_eps:.3f}; "
      f"{fooled_any:.1%} of them can be hidden with ε ≤ 0.5")
bounds
''', tag="fig_mineps")

md(r"""
### 2.5 Vulnerability assessment
""")

code(r'''
tr = transfer["evasion ε=0.1"]
f1s = pd.Series(f1_score(y_te, pred_clean, average=None, labels=range(len(CLASSES))), index=CLASSES)
weak = f1s.drop(["Heartbleed", "Infiltration", "Web Attack - Sql Injection"], errors="ignore").idxmin()
weak_flagged = float((pred_clean[y_te == cls_idx[weak]] != BENIGN).mean())
assessment = f"""
| Finding | Evidence (baseline MLP) |
|---|---|
| Clean performance is high overall | accuracy {base_acc:.1%}, macro-F1 {base_f1:.3f}, {base_det:.1%} of attack flows detected |
| Weakest class on clean traffic | {weak} (F1 {f1s[weak]:.2f}), mostly confused with another attack type; {weak_flagged:.0%} of its flows are still flagged as *some* attack |
| A small targeted step hides most detected attacks | evasion {fgsm_table.loc[(0.01, 'targeted → BENIGN'), 'evasion (→ BENIGN)']:.1%} at ε=0.01, {fgsm_table.loc[(0.1, 'targeted → BENIGN'), 'evasion (→ BENIGN)']:.1%} at ε=0.1, {fgsm_table.loc[(0.3, 'targeted → BENIGN'), 'evasion (→ BENIGN)']:.1%} at ε=0.3 |
| Untargeted attacks cause errors but fewer evasions | ε=0.1: {fgsm_table.loc[(0.1, 'untargeted'), 'any misclassification']:.1%} misclassified, only {fgsm_table.loc[(0.1, 'untargeted'), 'evasion (→ BENIGN)']:.1%} hidden as BENIGN |
| Most / least vulnerable attack type (median minimum ε, types with ≥ 100 flows) | {most} (ε = {most_eps:.3f}) / {least} (ε = {least_eps:.3f}) |
| Minimum ε | median {overall_median_eps:.3f} of a feature's range; {fooled_any:.1%} of detected flows hidden within ε ≤ 0.5 |
| Transferability (ε=0.1, crafted on baseline) | deeper MLP {tr['Deeper MLP']:.1%}, logistic regression {tr['Logistic regression']:.1%}, random forest {tr['Random forest']:.1%} |
"""
display(Markdown(assessment))
''')

md(r"""
**Caveat on realism.** FGSM here may change any of the flow features, including derived statistics (means, rates) that an
attacker cannot set independently, and it ignores consistency between features. A real attacker controls fewer features
(packet sizes, timing, padding), so these numbers are an *upper bound* on how fragile the IDS is — the right worst case
for a defender, but not proof that every evasion is achievable on the wire.
""")

md(r"""
## Step 3 · Defense implementation and robustness evaluation

### 3.1 Adversarial training

The MLP is retrained from scratch on batches that are half clean flows and half FGSM flows crafted on the model as it
trains (ε drawn from {0.01, 0.1, 0.3}; untargeted for benign flows, targeted-to-BENIGN for attack flows), so it learns to
keep its prediction inside an ε-ball around each flow (Madry et al., 2018).
""")

code(r'''
t0 = time.time()
adv = train_mlp(adv_eps=EPSILONS)
print(f"Adversarially trained MLP in {time.time() - t0:.0f}s")
''')

md(r"""
### 3.2 Ensemble defense with majority voting

Three **diverse and individually hardened** members vote on every flow:

1. the adversarially trained MLP from 3.1;
2. a deeper adversarially trained MLP (256-128-64 units, different seed);
3. a random forest trained on clean flows **plus FGSM flows** crafted on both the baseline and the adversarially trained
   MLP (trees have no gradient for an attacker to follow).

A flow's label is the majority vote; if all three disagree, member 1 decides. For comparison, the evaluation also
includes an *unhardened* ensemble (member 1 voting with the ordinary random forest and deeper MLP from Step 2), to test
whether diversity alone gives robustness when most members are not hardened.
""")

code(r'''
t0 = time.time()
adv_b = train_mlp(hidden=(256, 128, 64), adv_eps=EPSILONS, seed=7)

# adversarially augmented random forest: clean training flows + FGSM versions (targeted for attacks, untargeted for benign)
rng = np.random.default_rng(SEED)
aug_X, aug_y = [X_tr], [y_tr]
for src in (base, adv):
    for eps in EPSILONS:
        idx = torch.tensor(rng.choice(len(y_tr), 8000, replace=False))
        xb, yb = Xtr_t[idx], ytr_t[idx]
        xa = torch.where((yb != BENIGN).unsqueeze(1), fgsm(src, xb, yb, eps, targeted=True), fgsm(src, xb, yb, eps))
        aug_X.append(xa.numpy()); aug_y.append(yb.numpy())
rf_adv = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=SEED,
                                class_weight="balanced_subsample").fit(np.vstack(aug_X), np.concatenate(aug_y))
print(f"Deeper adversarial MLP and adversarially augmented forest trained in {time.time() - t0:.0f}s "
      f"({sum(len(a) for a in aug_X):,} forest training rows)")


def vote(votes):
    out = votes[0].copy()
    agree12 = votes[1] == votes[2]
    out[agree12] = votes[1][agree12]
    return out


def ensemble_unhardened(X):
    X = X if torch.is_tensor(X) else torch.tensor(X)
    return vote(np.stack([predict(adv, X), rf.predict(X.numpy()), predict(mlp_b, X)]))


def ensemble_predict(X):
    X = X if torch.is_tensor(X) else torch.tensor(X)
    votes = np.stack([predict(adv, X), predict(adv_b, X), rf_adv.predict(X.numpy())])
    out = votes[0].copy()
    agree12 = votes[1] == votes[2]
    out[agree12] = votes[1][agree12]
    return out
''')

md(r"""
### 3.3 Input preprocessing and gradient masking

* **Input preprocessing (feature squeezing):** every scaled feature is rounded to one of 8 levels before classification
  (Xu et al., 2018). Small perturbations that do not cross a level boundary are erased.
* **Gradient masking:** the squeezing step is placed *inside* the model. Rounding has a zero gradient almost everywhere, so
  an attacker who backpropagates through the full pipeline gets no signal and FGSM stops working — *apparently*. The
  honest test is the **BPDA** attack (Athalye et al., 2018), which treats the rounding as the identity when computing
  the gradient. If BPDA succeeds, the robustness was an illusion.
""")

code(r'''
LEVELS = 8
squeeze = lambda X: torch.round(X * (LEVELS - 1)) / (LEVELS - 1)

# a model trained on squeezed inputs (so preprocessing does not cost accuracy)
sq_model = train_mlp(seed=21, X_train=squeeze(Xtr_tensor))


class Masked(nn.Module):
    """Squeezing inside the forward pass: autograd sees round(), whose gradient is zero."""
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        return self.m(torch.round(x * (LEVELS - 1)) / (LEVELS - 1))


class BPDA(nn.Module):
    """Same function, but the gradient passes straight through the rounding (straight-through estimator)."""
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        xq = torch.round(x * (LEVELS - 1)) / (LEVELS - 1)
        return self.m(x + (xq - x).detach())


masked, bpda = Masked(sq_model).eval(), BPDA(sq_model).eval()
''')

md(r"""
### 3.4 Robustness evaluation against new FGSM attacks

Every defense faces **fresh** FGSM attacks at ε = 0.01, 0.1 and 0.3. Wherever the defense has gradients, the attack is
white-box against that defense itself (the strongest case). The random forest and feature squeezing are attacked with transfer examples crafted on the baseline MLP. The ensembles face FGSM from **three sources** — the baseline MLP and two of their members — and a flow
counts as hidden if **any** source's version gets through (an attacker would simply use whichever works). This is still
not a fully adaptive attack on the vote, and the hardened forest was trained on FGSM flows from two of these sources, so
the ensemble numbers are optimistic. All defenses are tested with single-step FGSM at the ε values used in training;
multi-step attacks (PGD) and other ε values are not tested here. Metrics: clean accuracy and false-alarm rate (the cost of the defense) and evasion rate on attack flows
each model detected before the attack (the benefit).
""")

code(r'''
def evaluate(name, clf, craft, note):
    clean_p = clf(Xte_t)
    caught = atk & (clean_p != BENIGN)
    Xs, ys = Xte_t[caught], yte_t[caught]
    r = {"defense": name, "clean accuracy": accuracy_score(y_te, clean_p),
         "macro-F1": f1_score(y_te, clean_p, average="macro"),
         "false-alarm rate": (clean_p[~atk] != BENIGN).mean(), "attack detection": (clean_p[atk] != BENIGN).mean()}
    for eps in EPSILONS:
        crafted = craft(Xs, ys, eps)
        crafted = crafted if isinstance(crafted, list) else [crafted]
        hidden = np.logical_or.reduce([clf(xa) == BENIGN for xa in crafted])   # any source gets through
        r[f"evasion ε={eps}"] = hidden.mean()
    r["attack crafted on"] = note
    return r


pred_sq = lambda X: predict(sq_model, squeeze(X if torch.is_tensor(X) else torch.tensor(X)))
DEFENSES = [
    ("No defense (baseline MLP)", lambda X: predict(base, X), lambda X, y, e: fgsm(base, X, y, e, True), "itself"),
    ("Adversarial training", lambda X: predict(adv, X), lambda X, y, e: fgsm(adv, X, y, e, True), "itself"),
    ("Random forest", lambda X: rf.predict(np.asarray(X)), lambda X, y, e: fgsm(base, X, y, e, True), "baseline MLP (transfer)"),
    ("Ensemble vote, unhardened (adv-MLP + RF + deep MLP)", ensemble_unhardened,
     lambda X, y, e: [fgsm(m, X, y, e, True) for m in (base, adv, mlp_b)], "any of baseline / adv-MLP / deep MLP"),
    ("Ensemble vote (2 adv-MLPs + adv-RF)", ensemble_predict,
     lambda X, y, e: [fgsm(m, X, y, e, True) for m in (base, adv, adv_b)], "any of baseline / member 1 / member 2"),
    ("Input preprocessing (squeezing)", pred_sq, lambda X, y, e: fgsm(base, X, y, e, True), "baseline MLP (transfer)"),
    ("Gradient masking, naive FGSM", pred_sq, lambda X, y, e: fgsm(masked, X, y, e, True), "itself, masked gradient"),
    ("Gradient masking, BPDA FGSM", pred_sq, lambda X, y, e: fgsm(bpda, X, y, e, True), "itself, BPDA gradient"),
]
t0 = time.time()
defense_table = pd.DataFrame([evaluate(*d) for d in DEFENSES]).set_index("defense")
print(f"Evaluated {len(DEFENSES)} defenses in {time.time() - t0:.0f}s")
defense_table
''')

code(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
ev = defense_table[[f"evasion ε={e}" for e in EPSILONS]]
ev.columns = [f"ε={e}" for e in EPSILONS]
ev.plot.barh(ax=ax[0], color=["#F2B8B0", "#E06B5B", "#9B1B12"], width=0.8)
ax[0].invert_yaxis(); ax[0].set(xlim=(0, 1.05), xlabel="Evasion rate (lower is better)",
                                title="Detected attack flows hidden as BENIGN under fresh FGSM")
ax[0].legend(title="", loc="lower right")
dt = defense_table.drop(index="Gradient masking, naive FGSM")
ax[1].scatter(dt["clean accuracy"], dt["evasion ε=0.1"], s=90, color="#1F5FAD")
for n_, r_ in dt.iterrows():
    ax[1].annotate(n_.split(" (")[0].replace("Gradient masking, ", "Masking+"), (r_["clean accuracy"], r_["evasion ε=0.1"]),
                   fontsize=8, xytext=(5, 3), textcoords="offset points")
ax[1].set(xlabel="Clean accuracy", ylabel="Evasion rate at ε=0.1", title="Trade-off: accuracy vs robustness")
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_defense.png", dpi=200, bbox_inches="tight"); plt.show()
''', tag="fig_defense")

md(r"""
## Step 4 · Security evaluation report and recommendations
""")

code(r'''
D = defense_table
b, a, e = D.loc["No defense (baseline MLP)"], D.loc["Adversarial training"], D.loc["Ensemble vote (2 adv-MLPs + adv-RF)"]
sq = D.loc["Input preprocessing (squeezing)"]
u = D.loc["Ensemble vote, unhardened (adv-MLP + RF + deep MLP)"]
sq_word = "did not help" if sq["evasion ε=0.1"] >= b["evasion ε=0.1"] - 0.02 else "helped only a little"


def cmp(x, y, tol=0.02):
    """Plain-English comparison of two evasion rates (lower is better)."""
    return "close to" if abs(x - y) <= tol else ("better than" if x < y else "weaker than")
gm_n, gm_b = D.loc["Gradient masking, naive FGSM"], D.loc["Gradient masking, BPDA FGSM"]

report = f"""
**Attack.** The baseline IDS is accurate on clean traffic ({base_acc:.1%}) but fragile: a targeted FGSM step of ε = 0.1
hides {b['evasion ε=0.1']:.1%} of the attacks it had detected, and the median flow needs only ε = {overall_median_eps:.3f}.
The easiest attack type(s) to disguise: {most} (median ε = {most_eps:.3f}); the hardest: {least}
(ε = {least_eps:.3f}). Untargeted FGSM hides fewer flows ({fgsm_table.loc[(0.1, 'untargeted'), 'evasion (→ BENIGN)']:.1%} at
ε = 0.1) because {untargeted_to_other_attack:.0%} of its errors only turn one attack label into another, which still raises
an alert; an attacker who wants to stay hidden uses the targeted version.

**Transfer.** Examples crafted on the baseline also fool models the attacker never touched (random forest
{tr['Random forest']:.1%}, deeper MLP {tr['Deeper MLP']:.1%} at ε = 0.1), so keeping the model secret is not a defense.

**Defenses.** Adversarial training cuts white-box evasion at ε = 0.1 from {b['evasion ε=0.1']:.1%} to
{a['evasion ε=0.1']:.1%} (ε = 0.3: {b['evasion ε=0.3']:.1%} → {a['evasion ε=0.3']:.1%}) for a clean-accuracy cost of
{100 * (b['clean accuracy'] - a['clean accuracy']):.1f} percentage points (false alarms {b['false-alarm rate']:.1%} →
{a['false-alarm rate']:.1%}). Counting a flow as hidden if any of three FGSM sources hides it, the hardened ensemble's evasion is
{e['evasion ε=0.1']:.1%} at ε = 0.1 and {e['evasion ε=0.3']:.1%} at ε = 0.3, {cmp(e['evasion ε=0.1'], a['evasion ε=0.1'])} adversarial
training alone at ε = 0.1 ({a['evasion ε=0.1']:.1%}) and {cmp(e['evasion ε=0.3'], a['evasion ε=0.3'])} it at ε = 0.3
({a['evasion ε=0.3']:.1%}), while recovering part of the lost accuracy ({e['clean accuracy']:.1%} clean, {e['false-alarm rate']:.1%} false alarms). An ensemble in which most members are
*not* hardened is not robust ({u['evasion ε=0.1']:.1%} at ε = 0.1). Feature squeezing alone {sq_word} ({sq['evasion ε=0.1']:.1%} vs {b['evasion ε=0.1']:.1%} with no defense at ε = 0.1). Gradient masking looks perfect
against naive FGSM ({gm_n['evasion ε=0.1']:.1%}) but BPDA brings evasion back to {gm_b['evasion ε=0.1']:.1%}: it hides
the gradient, not the weakness.
"""
display(Markdown(report))
''')

md(r"""
### Deployment recommendations for a production IDS

1. **Deploy adversarially trained models inside an ensemble whose members are all hardened.** Adversarial training gives
   the measurable gain. Diversity alone does not: a plain random forest was fooled by transferred examples as easily as
   the network, and helped only once it was trained on adversarial flows.
2. **Never rely on gradient masking or secrecy.** Evaluate every defense with adaptive attacks (BPDA, transfer from
   substitute models, multi-step PGD) before trusting it.
3. **Constrain the input space.** Validate that flow statistics are physically consistent (packet counts, sizes and rates
   must agree) and squeeze or clip features; this removes the "free" dimensions FGSM exploits.
4. **Watch for disagreement.** When ensemble members disagree, or a flow sits close to the decision boundary, route it to
   an analyst or a slower deep-inspection path instead of letting it pass silently.
5. **Red-team and retrain continuously.** Track evasion at fixed ε values as a release metric next to accuracy, and
   retrain with fresh adversarial examples whenever the model or traffic changes.
""")

md(r"""
## Reflection

Every model I built before this module was judged on clean accuracy. This lab showed that a highly accurate IDS can be
switched off by a perturbation of a few percent of each feature's range, and that the attack transfers to models the
attacker has never seen. The most useful lesson was negative: gradient masking produced the best-looking number in the
table and the least real protection. I want to build security models that are evaluated the way an attacker would
evaluate them, with adaptive attacks and robustness metrics reported next to accuracy, and that combine learned
detectors with simple physical consistency checks that no gradient can argue with.
""")

code(r'''
# Numbers used by the PDF report (read by report/build_apa_report.py)
def tab(df_):
    return json.loads(df_.round(4).to_json(orient="index"))

summary = {
    "n_raw": int(n_raw),
    "n_sample": int(len(data)), "n_train": int(len(y_tr)), "n_test": int(len(y_te)), "n_features": len(FEATURES),
    "n_attack_types": len(CLASSES) - 1, "removed_bad": int(n_bad), "removed_dup": int(n_dup),
    "base": {"accuracy": round(base_acc, 4), "macro_f1": round(base_f1, 4), "detection": round(float(base_det), 4),
             "false_alarm": round(float(base_fpr), 4)},
    "n_detected": int(len(y_det)),
    "fgsm": {f"{eps}|{att}": {k: round(float(v), 4) for k, v in fgsm_table.loc[(eps, att)].items()}
             for eps, att in fgsm_table.index},
    "acc_under_attack": {str(k): round(v, 4) for k, v in acc_under_attack.items()},
    "vuln_eps01": {k: round(float(v), 4) for k, v in vuln["ε=0.1"].items()},
    "most_vulnerable": most, "least_vulnerable": least,
    "untargeted_to_other_attack": round(untargeted_to_other_attack, 4),
    "median_min_eps": round(overall_median_eps, 4), "fooled_within_05": round(fooled_any, 4),
    "transfer": tab(transfer), "defenses": tab(defense_table.drop(columns=["attack crafted on"])),
    "most_median_eps_val": most_eps, "least_median_eps_val": least_eps,
    "weakest_class": weak, "weakest_f1": round(float(f1s[weak]), 4), "weakest_flagged": round(weak_flagged, 4),
}
print(json.dumps(summary, indent=1, ensure_ascii=False))
''', tag="summary")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": []}
nb.metadata["accelerator"] = "None"
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
