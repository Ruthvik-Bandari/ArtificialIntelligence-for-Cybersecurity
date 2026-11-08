"""Build the Module 8 lab notebook (cells defined here; executed with nbconvert or in Colab).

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
# Evasion Attacks on Image Classifiers: FGSM, PGD and C&W Against MNIST and CIFAR-10 Models

**AI for Cybersecurity, Module 8 Lab** · Ruthvik Nath Bandari · Northeastern University

This notebook trains two image classifiers (a simple CNN on MNIST and a transfer-learned ResNet-18 on CIFAR-10), attacks
them with three evasion methods (the Fast Gradient Sign Method, Projected Gradient Descent and the Carlini & Wagner L2
attack), measures how accuracy and confidence collapse, tests whether attacks transfer between architectures, and
evaluates adversarial training as a defense.

**Runtime:** Google Colab with a GPU (*Runtime → Change runtime type → T4 GPU*), then *Runtime → Run all*. About 30–40
minutes on a T4. Both datasets load directly through `tf.keras.datasets`; the pretrained ResNet-18 weights download from PyTorch.

| Deliverable | Where |
|---|---|
| Trained models with documented baseline performance on both datasets | Step 1 |
| FGSM (ε = 0.01, 0.05, 0.1, 0.2, 0.3), PGD with random restarts and C&W adversarial examples, with visualizations | Step 2 |
| Performance degradation: accuracy drop, attack success, misclassification patterns, confidence changes | Step 3.1 |
| Defense: adversarial training, robust vs non-robust comparison, transferability | Steps 3.2–3.3 |
| Security assessment of vulnerabilities and defense effectiveness | Step 3.4 |
""")

md(r"""
## Setup

All randomness is seeded with `SEED = 42`. GPU kernels are not bit-for-bit deterministic, so a re-run can differ in the
last decimal places. Images are kept in pixel space **[0, 1]** throughout. Each model normalizes its own input as its first
layer, so every attack budget ε is measured in pixel units: ε = 0.1 lets each pixel move by 10% of its full range.
""")

code(r'''
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from IPython.display import Markdown, display
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tf.random.set_seed(seed)


set_seed()
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10})
DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
if DEVICE.type == "cpu":
    print("WARNING: no GPU found. Select Runtime -> Change runtime type -> T4 GPU, or the ResNet-18 steps will take hours.")

QUICK = os.environ.get("LAB_QUICK") == "1"     # tiny smoke-test settings for local checks only
CFG = {
    "eps_grid": [0.01, 0.05, 0.1, 0.2, 0.3],   # FGSM / PGD budgets required by the brief (pixel units)
    "n_eval": 1000,                              # test images every attack is run on (same images for all attacks)
    "n_cw": 500,                                 # subset for the slower C&W attack
    "pgd_steps": 20, "pgd_restarts": 3,
    "cw_steps": 100, "cw_search": 5,
    "mnist_epochs": 3, "mlp_epochs": 3, "cifar_epochs": 4, "smallcnn_epochs": 8, "cifar_res": 128,
    "at_epochs_mnist": 3, "at_eps_mnist": 0.3, "at_steps_mnist": 10, "at_frac_mnist": 0.5,
    "at_epochs_cifar": 3, "at_eps_cifar": 8 / 255, "at_steps_cifar": 3, "at_frac_cifar": 1.0,
}
if QUICK:
    CFG.update(n_eval=200, n_cw=60, pgd_steps=5, pgd_restarts=2, cw_steps=20, cw_search=2, mnist_epochs=1, mlp_epochs=1,
               cifar_epochs=1, smallcnn_epochs=1, cifar_res=64, at_epochs_mnist=1, at_epochs_cifar=1)
Path("models").mkdir(exist_ok=True)
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)

VERSIONS = {"python": sys.version.split()[0], "torch": torch.__version__, "torchvision": torchvision.__version__,
            "tensorflow": tf.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__,
            "device": DEVICE.type + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else "")}
print(json.dumps(VERSIONS, indent=1))
print("QUICK mode" if QUICK else "Full settings", CFG)
T0 = time.time()
''')

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Step 1 · Model training and baseline evaluation

### 1.1 Data

MNIST has 70,000 28×28 grey-scale handwritten digits and CIFAR-10 has 60,000 32×32 colour photos in ten classes. Both
come with an official train/test split. The last 5,000 training images of each are held out as a validation set used to
monitor training, and the test set is used only for evaluation. Pixels are scaled to [0, 1]. Each model then standardizes
its input inside its first layer: MNIST with the training-set mean and standard deviation, and CIFAR-10 with the ImageNet
statistics that the pretrained ResNet-18 expects.
""")

code(r'''
(xm_tr, ym_tr), (xm_te, ym_te) = tf.keras.datasets.mnist.load_data()
(xc_tr, yc_tr), (xc_te, yc_te) = tf.keras.datasets.cifar10.load_data()
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MNIST_CLASSES = [str(i) for i in range(10)]


def to_tensor(x):
    x = x.astype("float32") / 255.0
    x = x[:, None] if x.ndim == 3 else x.transpose(0, 3, 1, 2)
    return torch.from_numpy(np.ascontiguousarray(x))


def split(x, y, n_val=5000):
    idx = np.random.default_rng(SEED).permutation(len(x))
    tr, va = idx[:-n_val], idx[-n_val:]
    return x[tr], y[tr], x[va], y[va]


DATA = {}
for name, (xtr, ytr, xte, yte), classes in [("MNIST", (xm_tr, ym_tr, xm_te, ym_te), MNIST_CLASSES),
                                             ("CIFAR-10", (xc_tr, yc_tr, xc_te, yc_te), CIFAR_CLASSES)]:
    X, Xte = to_tensor(xtr), to_tensor(xte)
    Y, Yte = torch.from_numpy(ytr.reshape(-1).astype("int64")), torch.from_numpy(yte.reshape(-1).astype("int64"))
    Xtr, Ytr, Xva, Yva = split(X, Y)
    DATA[name] = dict(Xtr=Xtr, Ytr=Ytr, Xva=Xva, Yva=Yva, Xte=Xte, Yte=Yte, classes=classes)
    print(f"{name:8s} train {tuple(Xtr.shape)}  val {tuple(Xva.shape)}  test {tuple(Xte.shape)}  "
          f"pixel range [{Xtr.min():.0f}, {Xtr.max():.0f}]")

# fixed evaluation subset: the same test images are attacked by every method
EVAL_IDX = {n: torch.from_numpy(np.random.default_rng(SEED).choice(len(d["Xte"]), CFG["n_eval"], replace=False))
            for n, d in DATA.items()}
MNIST_MEAN, MNIST_STD = float(DATA["MNIST"]["Xtr"].mean()), float(DATA["MNIST"]["Xtr"].std())
''')

md(r"""
### 1.2 Architectures

* **Simple CNN (MNIST):** three 3×3 convolution layers (32, 64 and 128 filters) with ReLU and max-pooling, then a
  128-unit dense layer with dropout and a 10-way output.
* **ResNet-18 (CIFAR-10), transfer learning:** the ImageNet-pretrained torchvision ResNet-18 (He et al., 2016) with its
  final layer replaced by a 10-way layer. The 32×32 images are resized inside the model so the pretrained filters see
  objects at a familiar scale, and the whole network is fine-tuned. The attacks still act on the original 32×32 pixels.
  The datasets load through `tf.keras` as the brief specifies. The models use PyTorch, because torchvision ships
  pretrained ResNet-18 weights and Keras does not.
* **Second architectures for transferability:** a multilayer perceptron (MLP) for MNIST and a small CNN trained from
  scratch for CIFAR-10.
""")

code(r'''
class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class Resize(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        return F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)


def simple_cnn():
    return nn.Sequential(
        Normalize([MNIST_MEAN], [MNIST_STD]),
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(128 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.25), nn.Linear(128, 10))


def mnist_mlp():
    return nn.Sequential(Normalize([MNIST_MEAN], [MNIST_STD]), nn.Flatten(),
                         nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))


IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def resnet18_transfer():
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(net.fc.in_features, 10)
    return nn.Sequential(Resize(CFG["cifar_res"]), Normalize(IMAGENET_MEAN, IMAGENET_STD), net)


def cifar_small_cnn():
    block = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                          nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(Normalize([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]),
                         *block(3, 32), *block(32, 64), *block(64, 128),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 4, 10))


def n_params(m):
    return sum(p.numel() for p in m.parameters())
''')

md(r"""
### 1.3 Training

The training loop optionally replaces part of each batch with adversarial examples, which is how adversarial training
in Step 3 reuses it. CIFAR-10 batches are augmented with random flips and random 4-pixel shifts. On a GPU, mixed
precision speeds up training only; every attack runs in full 32-bit precision so that its gradients are exact.
""")

code(r'''
def augment(x):
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = np.random.randint(0, 9, size=2)
    return pad[:, :, i:i + x.shape[2], j:j + x.shape[3]]


@torch.no_grad()
def predict_proba(model, X, bs=500):
    model.eval()
    out = [F.softmax(model(X[i:i + bs].to(DEVICE)).float(), 1).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out)


def train(model, d, epochs, lr, bs=128, opt="adam", aug=False, adv=None, adv_frac=0.5, label=""):
    """Train on d['Xtr']. `adv(model, x, y)` returns adversarial versions of x for adversarial training."""
    model.to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    if opt == "sgd":
        optim = torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
    else:
        optim = torch.optim.Adam(params, lr=lr)
    steps = epochs * ((len(d["Xtr"]) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=lr, total_steps=steps, pct_start=0.25)
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    g = torch.Generator().manual_seed(SEED)
    for ep in range(epochs):
        t, perm, tot = time.time(), torch.randperm(len(d["Xtr"]), generator=g), 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            x, y = d["Xtr"][idx].to(DEVICE), d["Ytr"][idx].to(DEVICE)
            if aug:
                x = augment(x)
            if adv is not None:
                k = int(round(adv_frac * len(x)))
                x = torch.cat([adv(model, x[:k], y[:k]), x[k:]])
            model.train()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            tot += loss.item() * len(idx)
        va = (predict_proba(model, d["Xva"]).argmax(1) == d["Yva"]).float().mean().item()
        print(f"  {label} epoch {ep + 1}/{epochs}: loss {tot / len(perm):.4f}, val acc {va:.4f} ({time.time() - t:.0f}s)")
    model.eval()
    return model


MODELS, ARCH = {}, {}
set_seed()
MODELS["MNIST", "Simple CNN"] = train(simple_cnn(), DATA["MNIST"], CFG["mnist_epochs"], 1e-3, label="MNIST CNN")
MODELS["MNIST", "MLP"] = train(mnist_mlp(), DATA["MNIST"], CFG["mlp_epochs"], 1e-3, label="MNIST MLP")
set_seed()
MODELS["CIFAR-10", "ResNet-18"] = train(resnet18_transfer(), DATA["CIFAR-10"], CFG["cifar_epochs"], 0.02, opt="sgd",
                                        aug=True, label="CIFAR ResNet-18")
MODELS["CIFAR-10", "Small CNN"] = train(cifar_small_cnn(), DATA["CIFAR-10"], CFG["smallcnn_epochs"], 2e-3, aug=True,
                                        label="CIFAR small CNN")
PRIMARY = {"MNIST": "Simple CNN", "CIFAR-10": "ResNet-18"}
SECONDARY = {"MNIST": "MLP", "CIFAR-10": "Small CNN"}
print(f"training done in {(time.time() - T0) / 60:.1f} min")
''')

md(r"""
### 1.4 Baseline performance on the clean test sets

Accuracy and macro-averaged precision, recall and F1 on the full 10,000-image test set of each dataset.
""")

code(r'''
def metrics(model, d):
    p = predict_proba(model, d["Xte"])
    pred = p.argmax(1).numpy()
    prec, rec, f1, _ = precision_recall_fscore_support(d["Yte"].numpy(), pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(d["Yte"].numpy(), pred), "precision": prec, "recall": rec, "F1": f1,
            "mean confidence": p.max(1).values.mean().item()}, pred, p


baseline, PRED, PROBA = {}, {}, {}
for (ds, arch), m in MODELS.items():
    baseline[ds, arch], PRED[ds, arch], PROBA[ds, arch] = metrics(m, DATA[ds])
    ARCH[ds, arch] = {"parameters": n_params(m), "layers": len([l for l in m.modules() if not list(l.children())])}
baseline_table = pd.DataFrame(baseline).T.round(4)
baseline_table.index.names = ["dataset", "model"]
display(baseline_table)
for ds in DATA:
    print(f"\n{ds} · {PRIMARY[ds]}: per-class report")
    print(classification_report(DATA[ds]["Yte"].numpy(), PRED[ds, PRIMARY[ds]], target_names=DATA[ds]["classes"],
                                digits=4))
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, ds in zip(axes, DATA):
    cm = confusion_matrix(DATA[ds]["Yte"].numpy(), PRED[ds, PRIMARY[ds]])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 7},
                xticklabels=DATA[ds]["classes"], yticklabels=DATA[ds]["classes"])
    acc = baseline[ds, PRIMARY[ds]]["accuracy"]
    ax.set(title=f"{ds} · {PRIMARY[ds]} (clean test accuracy {acc:.2%})", xlabel="Predicted", ylabel="True")
    ax.tick_params(axis="x", rotation=45, labelsize=8); ax.tick_params(axis="y", rotation=0, labelsize=8)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_baseline_cm.png", dpi=150); plt.show()
''', tag="fig_baseline_cm")

code(r'''
def show(ax, x, title, color="black"):
    img = x.permute(1, 2, 0).numpy()
    ax.imshow(img.squeeze(), cmap="gray" if img.shape[2] == 1 else None, vmin=0, vmax=1)
    ax.set_title(title, fontsize=8, color=color); ax.axis("off")


fig, axes = plt.subplots(2, 8, figsize=(14, 4.2))
for row, ds in enumerate(DATA):
    d, p = DATA[ds], PROBA[ds, PRIMARY[ds]]
    wrong = np.where(PRED[ds, PRIMARY[ds]] != d["Yte"].numpy())[0][:2]
    right = np.where(PRED[ds, PRIMARY[ds]] == d["Yte"].numpy())[0][:6]
    for ax, i in zip(axes[row], np.concatenate([right, wrong])):
        pred, conf = int(p[i].argmax()), float(p[i].max())
        ok = pred == int(d["Yte"][i])
        show(ax, d["Xte"][i], f"true {d['classes'][d['Yte'][i]]}\npred {d['classes'][pred]} ({conf:.0%})",
             "green" if ok else "red")
fig.suptitle("Sample test predictions with confidence (green = correct, red = wrong)", fontsize=11)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_samples.png", dpi=150); plt.show()
''', tag="fig_samples")

md(r"""
### 1.5 Saving models and documenting architectures

The trained weights are saved to `models/`, and the architecture details and hyperparameters to
`models/architectures.json`, so each model can be rebuilt and reloaded. In Colab these files live in the session's
temporary storage; download them from the *Files* panel to keep them.
""")

code(r'''
arch_doc = {}
for (ds, arch), m in MODELS.items():
    fname = f"models/{ds.lower().replace('-', '')}_{arch.lower().replace(' ', '_').replace('-', '')}.pt"
    torch.save(m.state_dict(), fname)
    arch_doc[f"{ds} / {arch}"] = {"file": fname, "parameters": ARCH[ds, arch]["parameters"],
                                  "structure": str(m).replace("\n", " ")[:400] + " ..."}
arch_doc["training"] = {k: v for k, v in CFG.items() if k.endswith("epochs") or k == "cifar_res"}
Path("models/architectures.json").write_text(json.dumps(arch_doc, indent=1))
display(pd.DataFrame({k: {"parameters": f"{v['parameters']:,}", "file": v["file"]}
                      for k, v in arch_doc.items() if k != "training"}).T)
''')

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Step 2 · Multi-method evasion attacks

All three attacks are white-box: they use the model's gradients. Each one is written out below rather than imported
from a library.

* **FGSM** (Goodfellow et al., 2015) takes one step of size ε in the direction of the sign of the loss gradient:
  x' = clip(x + ε · sign(∇ₓ L(x, y))).
* **PGD** (Madry et al., 2018) repeats smaller signed-gradient steps (step size 2.5·ε / steps) from a random start inside
  the ε-ball and projects back into the ball after each step. With **random restarts**, an image counts as fooled if any
  restart fools it.
* **C&W L2** (Carlini & Wagner, 2017) does not use a fixed ε. It searches for the *smallest* L2 perturbation that changes
  the prediction. It minimises ‖δ‖² + c · max(Z_y − max_{j≠y} Z_j, 0) over a tanh-reparameterised image with Adam, and
  binary-searches the trade-off constant c.

**Attack success rate (ASR)** is the share of evaluation images the model classified correctly before the attack that it
misclassifies afterwards. **Accuracy under attack** is measured on all evaluation images.
""")

code(r'''
def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, steps=None, restarts=None, alpha=None):
    steps, restarts = steps or CFG["pgd_steps"], restarts or CFG["pgd_restarts"]
    alpha = alpha or 2.5 * eps / steps
    best, fooled = x.clone(), torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for r in range(restarts):
        idx = torch.nonzero(~fooled).squeeze(1)     # restarts only re-attack images not yet fooled
        if len(idx) == 0:
            break
        x0, y0 = x[idx], y[idx]
        xa = (x0 + torch.empty_like(x0).uniform_(-eps, eps)).clamp(0, 1)
        for _ in range(steps):
            xa.requires_grad_(True)
            grad, = torch.autograd.grad(F.cross_entropy(model(xa), y0), xa)
            xa = torch.min(torch.max(xa.detach() + alpha * grad.sign(), x0 - eps), x0 + eps).clamp(0, 1)
        with torch.no_grad():
            wrong = model(xa).argmax(1) != y0
        keep = torch.ones_like(wrong) if r == 0 else wrong
        best[idx[keep]] = xa[keep]
        fooled[idx[wrong]] = True
    return best.detach()


def cw_l2(model, x, y, steps=None, search=None, c0=1.0, lr=0.01, kappa=0.0):
    steps, search = steps or CFG["cw_steps"], search or CFG["cw_search"]
    n = len(x)
    lo, hi = torch.zeros(n, device=x.device), torch.full((n,), 1e10, device=x.device)
    c = torch.full((n,), c0, device=x.device)
    best_l2 = torch.full((n,), float("inf"), device=x.device)
    best_adv = x.clone()
    w0 = torch.atanh((x * 2 - 1).clamp(-1 + 1e-6, 1 - 1e-6))
    onehot = F.one_hot(y, 10).bool()
    for _ in range(search):
        w = w0.clone().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)
        success = torch.zeros(n, dtype=torch.bool, device=x.device)
        for _ in range(steps):
            xa = (torch.tanh(w) + 1) / 2
            logits = model(xa)
            real = logits[onehot]
            other = logits.masked_fill(onehot, -1e9).max(1).values
            l2 = ((xa - x) ** 2).flatten(1).sum(1)
            loss = (l2 + c * (real - other + kappa).clamp(min=0)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                ok = logits.argmax(1) != y
                dist = l2.sqrt()
                better = ok & (dist < best_l2)
                best_l2[better], best_adv[better] = dist[better], xa.detach()[better]
                success |= ok
        hi = torch.where(success, torch.minimum(hi, c), hi)
        lo = torch.where(success, lo, torch.maximum(lo, c))
        c = torch.where(hi < 1e9, (lo + hi) / 2, c * 10)
    return best_adv.detach(), best_l2


def run_attack(model, X, Y, fn, bs=250, **kw):
    out = []
    for i in range(0, len(X), bs):
        out.append(fn(model, X[i:i + bs].to(DEVICE), Y[i:i + bs].to(DEVICE), **kw).cpu())
    return torch.cat(out)


def attack_stats(model, X, Xa, Y):
    p0, p1 = predict_proba(model, X), predict_proba(model, Xa)
    clean_ok, adv_pred = p0.argmax(1) == Y, p1.argmax(1)
    return {"accuracy": (adv_pred == Y).float().mean().item(),
            "attack success rate": ((adv_pred != Y) & clean_ok).float().sum().item() / max(clean_ok.sum().item(), 1),
            "mean confidence (predicted class)": p1.max(1).values.mean().item(),
            "mean true-class probability": p1[torch.arange(len(Y)), Y].mean().item(),
            "mean L2 distance": (Xa - X).flatten(1).norm(dim=1).mean().item()}
''')

md(r"""
### 2.1 Generating adversarial examples for both datasets

FGSM and PGD run at every ε in the grid on the same evaluation images (1,000 per dataset). C&W runs on the first 500 of
them. Clean accuracy on these images is the reference point.
""")

code(r'''
ADV, RESULTS, CW = {}, [], {}
for ds in DATA:
    m, d, idx = MODELS[ds, PRIMARY[ds]], DATA[ds], EVAL_IDX[ds]
    X, Y = d["Xte"][idx], d["Yte"][idx]
    t = time.time()
    RESULTS.append({"dataset": ds, "attack": "Clean", "eps": 0.0, **attack_stats(m, X, X, Y)})
    for eps in CFG["eps_grid"]:
        for name, fn in [("FGSM", fgsm), ("PGD", pgd)]:
            set_seed()
            ADV[ds, name, eps] = run_attack(m, X, Y, fn, eps=eps)
            RESULTS.append({"dataset": ds, "attack": name, "eps": eps, **attack_stats(m, X, ADV[ds, name, eps], Y)})
    set_seed()
    n = CFG["n_cw"]
    xs = []
    l2s = []
    for i in range(0, n, 250):
        xa, l2 = cw_l2(m, X[i:min(i + 250, n)].to(DEVICE), Y[i:min(i + 250, n)].to(DEVICE),
                       lr=0.05 if ds == "MNIST" else 0.01)
        xs.append(xa.cpu()); l2s.append(l2.cpu())
    ADV[ds, "C&W", None], CW[ds] = torch.cat(xs), torch.cat(l2s)
    st = attack_stats(m, X[:n], ADV[ds, "C&W", None], Y[:n])
    found = torch.isfinite(CW[ds]) & (predict_proba(m, X[:n]).argmax(1) == Y[:n])   # images fooled by the attack itself
    st["median L2 of successful C&W"] = CW[ds][found].median().item() if found.any() else float("nan")
    st["mean Linf of successful C&W"] = ((ADV[ds, "C&W", None] - X[:n]).flatten(1).abs().max(1).values[found]
                                         .mean().item() if found.any() else float("nan"))
    RESULTS.append({"dataset": ds, "attack": "C&W L2", "eps": np.nan, **st})
    print(f"{ds}: attacks done in {time.time() - t:.0f}s")

results = pd.DataFrame(RESULTS)
display(results.round(4))
''')

md(r"""
### 2.2 Visualizing original, perturbation and adversarial images

Each row attacks the same test image with one method. The middle column is the perturbation, magnified so it is
visible: grey means no change, and lighter or darker pixels show where the attack pushed. Titles give the predicted
class and its confidence.
""")

code(r'''
VIS_EPS = {"MNIST": 0.2, "CIFAR-10": 0.05}


def perturbation_image(delta):
    s = delta.abs().max().clamp(min=1e-8)
    return (0.5 + 0.5 * delta / s).clamp(0, 1)


fig, axes = plt.subplots(6, 3, figsize=(7.2, 13))
for half, ds in enumerate(DATA):
    m, d, idx = MODELS[ds, PRIMARY[ds]], DATA[ds], EVAL_IDX[ds]
    n, eps = CFG["n_cw"], VIS_EPS[ds]
    X, Y = d["Xte"][idx][:n], d["Yte"][idx][:n]
    p_clean = predict_proba(m, X)
    fooled = lambda xa: predict_proba(m, xa).argmax(1) != Y
    # an image the model gets right and that all three attacks fool (fall back to C&W-only if none)
    ok = (p_clean.argmax(1) == Y) & torch.isfinite(CW[ds])
    all3 = ok & fooled(ADV[ds, "FGSM", eps][:n]) & fooled(ADV[ds, "PGD", eps][:n])
    i = int(torch.nonzero(all3 if all3.any() else ok)[0])
    for k, (name, xa) in enumerate([(f"FGSM ε={eps}", ADV[ds, "FGSM", eps][i]), (f"PGD ε={eps}", ADV[ds, "PGD", eps][i]),
                                    ("C&W L2", ADV[ds, "C&W", None][i])]):
        row = 3 * half + k
        pa = predict_proba(m, xa[None])[0]
        show(axes[row, 0], X[i], f"{ds} original:\n{d['classes'][Y[i]]} ({p_clean[i].max():.0%})")
        delta = xa - X[i]
        show(axes[row, 1], perturbation_image(delta), f"{name}, magnified\nL∞ {delta.abs().max():.3f}, L2 {delta.norm():.2f}")
        wrong = pa.argmax() != Y[i]
        show(axes[row, 2], xa, f"adversarial:\n{d['classes'][pa.argmax()]} ({pa.max():.0%})", "red" if wrong else "green")
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_examples.png", dpi=150); plt.show()
''', tag="fig_examples")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Step 3 · Performance analysis and defense evaluation

### 3.1 Performance degradation across attacks and ε
""")

code(r'''
fig, axes = plt.subplots(3, 1, figsize=(7.5, 11))
for ds, ls in zip(DATA, ["-", "--"]):
    sub = results[results.dataset == ds]
    clean = sub[sub.attack == "Clean"]["accuracy"].iloc[0]
    for attack, color in [("FGSM", "#1F5FAD"), ("PGD", "#C0392B")]:
        s = sub[sub.attack == attack]
        axes[0].plot([0] + list(s.eps), [clean] + list(s.accuracy), ls, marker="o", color=color, label=f"{ds} {attack}")
        axes[1].plot(list(s.eps), list(s["attack success rate"]), ls, marker="o", color=color, label=f"{ds} {attack}")
        axes[2].plot([0] + list(s.eps), [sub[sub.attack == "Clean"]["mean confidence (predicted class)"].iloc[0]]
                     + list(s["mean confidence (predicted class)"]), ls, marker="o", color=color, label=f"{ds} {attack}")
axes[0].set(title="Accuracy under attack", xlabel="ε (pixel units)", ylabel="accuracy", ylim=(-0.02, 1.02))
axes[1].set(title="Attack success rate", xlabel="ε (pixel units)", ylabel="share of correct images fooled",
            ylim=(-0.02, 1.02))
axes[2].set(title="Confidence in the (wrong) prediction", xlabel="ε (pixel units)", ylabel="mean max softmax",
            ylim=(-0.02, 1.02))
for ax in axes:
    ax.grid(alpha=0.3)
axes[0].legend()
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_degradation.png", dpi=150); plt.show()

cw_rows = results[results.attack == "C&W L2"].set_index("dataset")
display(cw_rows[["accuracy", "attack success rate", "median L2 of successful C&W", "mean Linf of successful C&W",
                 "mean confidence (predicted class)"]].round(4))
''', tag="fig_degradation")

md(r"""
**Misclassification patterns.** Which class does each attack push images into? The heatmaps count *true class →
adversarial class* for the C&W attack, which finds the nearest wrong class for each image. Off-diagonal hot spots show
which classes sit close together in the model's decision space. The most common PGD flips are printed below the
heatmaps for comparison.
""")

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
PATTERNS, PATTERNS_PGD = {}, {}
for ax, ds in zip(axes, DATA):
    m, d = MODELS[ds, PRIMARY[ds]], DATA[ds]
    Y = d["Yte"][EVAL_IDX[ds]][:CFG["n_cw"]]
    clean_ok = predict_proba(m, d["Xte"][EVAL_IDX[ds]][:CFG["n_cw"]]).argmax(1) == Y
    adv = predict_proba(m, ADV[ds, "C&W", None]).argmax(1)
    keep = clean_ok & (adv != Y)
    cm = confusion_matrix(Y[keep].numpy(), adv[keep].numpy(), labels=range(10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", cbar=False, ax=ax, annot_kws={"size": 7},
                xticklabels=d["classes"], yticklabels=d["classes"])
    ax.set(title=f"{ds}: true class → class after C&W attack", xlabel="Adversarial prediction", ylabel="True class")
    ax.tick_params(axis="x", rotation=45, labelsize=8); ax.tick_params(axis="y", rotation=0, labelsize=8)
    pairs = sorted(((cm[i, j], d["classes"][i], d["classes"][j]) for i in range(10) for j in range(10) if i != j),
                   reverse=True)[:3]
    PATTERNS[ds] = [f"{a} → {b} ({n})" for n, a, b in pairs]
    # the same count for PGD at the visualization budget, over all evaluation images
    Yf, Xf = d["Yte"][EVAL_IDX[ds]], d["Xte"][EVAL_IDX[ds]]
    advp = predict_proba(m, ADV[ds, "PGD", VIS_EPS[ds]]).argmax(1)
    keep = (predict_proba(m, Xf).argmax(1) == Yf) & (advp != Yf)
    cmp_ = confusion_matrix(Yf[keep].numpy(), advp[keep].numpy(), labels=range(10))
    PATTERNS_PGD[ds] = [f"{d['classes'][i]} → {d['classes'][j]} ({cmp_[i, j]})" for _, i, j in
                        sorted(((cmp_[i, j], i, j) for i in range(10) for j in range(10) if i != j), reverse=True)[:3]]
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_patterns.png", dpi=150); plt.show()
print("Most common C&W flips:", json.dumps(PATTERNS, ensure_ascii=False))
print("Most common PGD flips (ε = 0.2 MNIST, 0.05 CIFAR-10):", json.dumps(PATTERNS_PGD, ensure_ascii=False))
''', tag="fig_patterns")

md(r"""
### 3.2 Defense: adversarial training

The defense reuses the Step 2 PGD attack during training (Madry et al., 2018). Each model is fine-tuned from its trained
weights on batches in which images are replaced with PGD adversarial examples crafted on the current model:
* MNIST: ε = 0.3, 10 steps, half of each batch adversarial. The clean half preserves clean accuracy.
* CIFAR-10: ε = 8/255 ≈ 0.031, 3 steps, every image adversarial. CIFAR-10 is much harder to make robust, so it gets the
  full adversarial objective. 8/255 is the standard CIFAR-10 budget: larger than the grid's ε = 0.01 but smaller than
  0.05.

The robust models are then evaluated against
**fresh** white-box FGSM, PGD and C&W attacks computed on the robust models themselves, not reused examples.
""")

code(r'''
ROBUST = {}
for ds, eps, steps, epochs, frac, lr, opt in [
        ("MNIST", CFG["at_eps_mnist"], CFG["at_steps_mnist"], CFG["at_epochs_mnist"], CFG["at_frac_mnist"], 1e-3, "adam"),
        ("CIFAR-10", CFG["at_eps_cifar"], CFG["at_steps_cifar"], CFG["at_epochs_cifar"], CFG["at_frac_cifar"], 0.01, "sgd")]:
    t = time.time()
    model = (simple_cnn() if ds == "MNIST" else resnet18_transfer()).to(DEVICE)
    model.load_state_dict(MODELS[ds, PRIMARY[ds]].state_dict())

    def craft(mdl, x, y, eps=eps, steps=steps):
        mdl.eval()
        xa = pgd(mdl, x, y, eps, steps=steps, restarts=1)
        return xa

    set_seed()
    ROBUST[ds] = train(model, DATA[ds], epochs, lr, opt=opt, aug=(ds == "CIFAR-10"), adv=craft, adv_frac=frac,
                       label=f"{ds} adversarial training")
    torch.save(ROBUST[ds].state_dict(), f"models/{ds.lower().replace('-', '')}_robust.pt")
    print(f"{ds}: adversarial training {time.time() - t:.0f}s")
''')

md(r"""
### 3.3 Robust vs non-robust models, and transferability

The comparison covers clean test performance (full test set) and accuracy under FGSM, PGD and C&W on the same
evaluation images. For CIFAR-10 the table adds ε = 8/255, the budget the robust model was trained for.
""")

code(r'''
CMP, CMP_CW = [], {}
for ds in DATA:
    d, idx = DATA[ds], EVAL_IDX[ds]
    X, Y = d["Xte"][idx], d["Yte"][idx]
    grid = CFG["eps_grid"] + ([CFG["at_eps_cifar"]] if ds == "CIFAR-10" else [])
    for label, m in [("Standard", MODELS[ds, PRIMARY[ds]]), ("Adversarially trained", ROBUST[ds])]:
        clean, _, _ = metrics(m, d)
        row = {"dataset": ds, "model": label, "clean accuracy": clean["accuracy"], "clean F1": clean["F1"]}
        for eps in sorted(grid):
            for name, fn in [("FGSM", fgsm), ("PGD", pgd)]:
                set_seed()
                if label == "Standard" and (ds, name, eps) in ADV:
                    xa = ADV[ds, name, eps]
                else:
                    xa = run_attack(m, X, Y, fn, eps=eps)
                row[f"{name} ε={eps:.3g}"] = attack_stats(m, X, xa, Y)["accuracy"]
        n = CFG["n_cw"]
        if label == "Standard":
            l2 = CW[ds]
        else:
            set_seed()
            l2 = torch.cat([cw_l2(m, X[i:min(i + 250, n)].to(DEVICE), Y[i:min(i + 250, n)].to(DEVICE),
                                  lr=0.05 if ds == "MNIST" else 0.01)[1].cpu() for i in range(0, n, 250)])
        clean_ok = predict_proba(m, X[:n]).argmax(1) == Y[:n]
        found = torch.isfinite(l2) & clean_ok
        row["C&W success"] = found.float().sum().item() / max(clean_ok.sum().item(), 1)
        row["C&W median L2"] = l2[found].median().item() if found.any() else float("nan")
        CMP.append(row)
compare = pd.DataFrame(CMP).set_index(["dataset", "model"])
display(compare.round(4).T)
''')

code(r'''
fig, axes = plt.subplots(2, 1, figsize=(7.5, 9))
for ax, ds in zip(axes, DATA):
    for label, ls in [("Standard", "--"), ("Adversarially trained", "-")]:
        r = compare.loc[(ds, label)]
        for name, color in [("FGSM", "#1F5FAD"), ("PGD", "#C0392B")]:
            cols = sorted([c for c in r.index if c.startswith(name + " ε=")], key=lambda c: float(c.split("=")[1]))
            ax.plot([0] + [float(c.split("=")[1]) for c in cols], [r["clean accuracy"]] + [r[c] for c in cols], ls,
                    marker="o", color=color, label=f"{label} · {name}")
    ax.set(title=f"{ds}: standard vs adversarially trained model", xlabel="ε (pixel units)",
           ylabel="accuracy on evaluation images", ylim=(-0.02, 1.02))
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_defense.png", dpi=150); plt.show()
''', tag="fig_defense")

md(r"""
**Transferability.** Adversarial examples are crafted with PGD on one model (rows) and fed unchanged to the other models
(columns). The second architecture and the robust model never saw these examples or their gradients, so the off-diagonal
cells measure a *black-box* attacker who trains a substitute model. The budgets are ε = 0.2 for MNIST and 8/255 for
CIFAR-10.
""")

code(r'''
TRANSFER_EPS = {"MNIST": 0.2, "CIFAR-10": CFG["at_eps_cifar"]}
fig, axes = plt.subplots(2, 1, figsize=(7.5, 9))
TRANSFER = {}
for ax, ds in zip(axes, DATA):
    d, idx = DATA[ds], EVAL_IDX[ds]
    X, Y = d["Xte"][idx], d["Yte"][idx]
    pool = {PRIMARY[ds]: MODELS[ds, PRIMARY[ds]], SECONDARY[ds]: MODELS[ds, SECONDARY[ds]],
            f"{PRIMARY[ds]} (adv. trained)": ROBUST[ds]}
    mat = pd.DataFrame(index=list(pool), columns=list(pool), dtype=float)
    for src, ms in pool.items():
        set_seed()
        xa = run_attack(ms, X, Y, pgd, eps=TRANSFER_EPS[ds])
        for tgt, mt in pool.items():
            mat.loc[src, tgt] = attack_stats(mt, X, xa, Y)["attack success rate"]
    TRANSFER[ds] = mat
    sns.heatmap(mat, annot=True, fmt=".0%", cmap="Reds", vmin=0, vmax=1, cbar=False, ax=ax, annot_kws={"size": 12})
    ax.set(title=f"{ds}: PGD ε = {TRANSFER_EPS[ds]:.3g}, crafted on row, tested on column",
           xlabel="target model", ylabel="source model")
    ax.tick_params(axis="x", rotation=0, labelsize=10); ax.tick_params(axis="y", rotation=0, labelsize=10)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_transfer.png", dpi=150); plt.show()
''', tag="fig_transfer")

md(r"""
### 3.4 Security assessment

The text below is generated from the results above, so it always matches this run.
""")

code(r'''
r = results.set_index(["dataset", "attack", "eps"])
acc = lambda ds, a, e: r.loc[(ds, a, e), "accuracy"]
asr = lambda ds, a, e: r.loc[(ds, a, e), "attack success rate"]
clean = {ds: r.loc[(ds, "Clean", 0.0), "accuracy"] for ds in DATA}
cmpv = lambda ds, m, c: compare.loc[(ds, m), c]
cw = {ds: results[(results.dataset == ds) & (results.attack == "C&W L2")].iloc[0] for ds in DATA}
std, rob = "Standard", "Adversarially trained"
k8 = f"PGD ε={CFG['at_eps_cifar']:.3g}"
gm_ok = {ds: all(cmpv(ds, rob, f"PGD ε={e:.3g}") <= cmpv(ds, rob, f"FGSM ε={e:.3g}") + 0.01 for e in CFG["eps_grid"])
         for ds in DATA}
tr = {ds: TRANSFER[ds].loc[PRIMARY[ds], SECONDARY[ds]] for ds in DATA}
tr_rob = {ds: TRANSFER[ds].loc[PRIMARY[ds], f"{PRIMARY[ds]} (adv. trained)"] for ds in DATA}
tr_back = {ds: TRANSFER[ds].loc[SECONDARY[ds], PRIMARY[ds]] for ds in DATA}
pgd_ge = all(acc(ds, "PGD", e) <= acc(ds, "FGSM", e) + 0.005 for ds in DATA for e in CFG["eps_grid"])
mnist_harder = acc("MNIST", "PGD", 0.01) > acc("CIFAR-10", "PGD", 0.01) + 0.2
l2_fgsm = {ds: r.loc[(ds, "FGSM", e), "mean L2 distance"] for ds, e in [("MNIST", 0.1), ("CIFAR-10", 0.01)]}

assessment = f"""
**Vulnerabilities.**
* Both models are accurate on clean data: {clean['MNIST']:.1%} on MNIST and {clean['CIFAR-10']:.1%} on CIFAR-10 for the
  evaluation images. Neither is robust.
* On CIFAR-10, a one-step FGSM attack at ε = 0.01 (about 2.5 grey levels per pixel, invisible to a person) already cuts
  ResNet-18 accuracy to {acc('CIFAR-10', 'FGSM', 0.01):.1%}. PGD at the same ε cuts it to {acc('CIFAR-10', 'PGD', 0.01):.1%}.
* {"MNIST needs larger budgets, because its digits are high-contrast strokes on a blank background." if mnist_harder else "MNIST is also vulnerable."}
  PGD at ε = 0.1 leaves {acc('MNIST', 'PGD', 0.1):.1%} accuracy, and at ε = 0.3 {acc('MNIST', 'PGD', 0.3):.1%}.
* {"PGD is at least as strong as FGSM at every ε on both datasets, because iterating finds what one linear step misses." if pgd_ge else "PGD is usually stronger than FGSM, but not at every ε here."}
  The adversarial predictions are also *confident*: at PGD ε = 0.1 the mean confidence in the wrong class is
  {r.loc[('CIFAR-10', 'PGD', 0.1), 'mean confidence (predicted class)']:.0%} on CIFAR-10, so a confidence threshold
  would not flag the attack.
* C&W fooled {cw['MNIST']['attack success rate']:.0%} of correctly classified MNIST images and
  {cw['CIFAR-10']['attack success rate']:.0%} of CIFAR-10 images. The median L2 changes were only
  {cw['MNIST']['median L2 of successful C&W']:.2f} and {cw['CIFAR-10']['median L2 of successful C&W']:.2f}. For
  comparison, FGSM at ε = 0.1 changes an MNIST image by L2 {l2_fgsm['MNIST']:.2f}, and at ε = 0.01 a CIFAR-10 image by
  {l2_fgsm['CIFAR-10']:.2f}.
* C&W moves each image to its nearest wrong class. The most common flips were {', '.join(PATTERNS['MNIST'][:2])} on
  MNIST and {', '.join(PATTERNS['CIFAR-10'][:2])} on CIFAR-10. Under PGD the most common were
  {PATTERNS_PGD['MNIST'][0]} and {PATTERNS_PGD['CIFAR-10'][0]}.

**Transferability.**
* PGD examples crafted on the standard model (ε = 0.2 for MNIST, 8/255 for CIFAR-10) fooled the second architecture
  {tr['MNIST']:.0%} of the time on MNIST and {tr['CIFAR-10']:.0%} on CIFAR-10. In the other direction, examples crafted
  on the second architecture fooled the main model {tr_back['MNIST']:.0%} and {tr_back['CIFAR-10']:.0%} of the time.
  Transfer is partial, but an attacker without access to the deployed model can still succeed a meaningful share of the
  time by attacking a substitute model.
* Examples crafted on the standard model fooled the adversarially trained model {tr_rob['MNIST']:.0%} and
  {tr_rob['CIFAR-10']:.0%} of the time.

**Defense effectiveness.**
* Adversarial training raised MNIST accuracy under PGD at ε = 0.3 from {cmpv('MNIST', std, 'PGD ε=0.3'):.1%} to
  {cmpv('MNIST', rob, 'PGD ε=0.3'):.1%}, with clean accuracy {cmpv('MNIST', std, 'clean accuracy'):.1%} →
  {cmpv('MNIST', rob, 'clean accuracy'):.1%}.
* On CIFAR-10 it raised accuracy under PGD at its training budget of 8/255 from {cmpv('CIFAR-10', std, k8):.1%} to
  {cmpv('CIFAR-10', rob, k8):.1%}. The cost was clean accuracy, which fell from {cmpv('CIFAR-10', std, 'clean accuracy'):.1%}
  to {cmpv('CIFAR-10', rob, 'clean accuracy'):.1%}. Beyond the trained budget the defense fades: at ε = 0.1 the robust
  ResNet-18 keeps {cmpv('CIFAR-10', rob, 'PGD ε=0.1'):.1%}.
* C&W needed a larger median L2 to fool the robust models ({cmpv('MNIST', rob, 'C&W median L2'):.2f} vs
  {cmpv('MNIST', std, 'C&W median L2'):.2f} on MNIST; {cmpv('CIFAR-10', rob, 'C&W median L2'):.2f} vs
  {cmpv('CIFAR-10', std, 'C&W median L2'):.2f} on CIFAR-10). Because C&W has no fixed budget, it still fooled
  {cmpv('MNIST', rob, 'C&W success'):.0%} and {cmpv('CIFAR-10', rob, 'C&W success'):.0%} of the correctly classified
  images.
* Gradient-masking check: on the robust models, multi-step PGD was {"at least as strong as" if all(gm_ok.values()) else "sometimes weaker than"}
  single-step FGSM at every ε, C&W still succeeded, and robust accuracy kept falling as ε grew.
  {"These are the expected signs of real robustness, with no sign of gradient masking." if all(gm_ok.values()) else "PGD being weaker than FGSM is a warning sign of gradient masking."}

**Recommendations.**
* Train against the strongest attack you can afford (PGD), at the budget the threat model calls for.
* Evaluate with several attacks, including C&W and transfer attacks, not only the one used in training.
* Report robust accuracy next to clean accuracy.
* Do not rely on model secrecy or on confidence scores: adversarial examples transfer, and they are confidently wrong.
"""
display(Markdown(assessment))
''', tag="assessment")

code(r'''
def tab(df_):
    return json.loads(df_.round(4).to_json(orient="index"))


summary = {
    "versions": VERSIONS, "quick": QUICK, "config": CFG,
    "n_train": {ds: int(len(d["Xtr"])) for ds, d in DATA.items()},
    "n_val": {ds: int(len(d["Xva"])) for ds, d in DATA.items()},
    "n_test": {ds: int(len(d["Xte"])) for ds, d in DATA.items()},
    "params": {f"{ds} / {a}": int(v["parameters"]) for (ds, a), v in ARCH.items()},
    "baseline": {f"{ds} / {a}": {k: round(float(v), 4) for k, v in m.items()} for (ds, a), m in baseline.items()},
    "attacks": [{k: (None if isinstance(v, float) and np.isnan(v) else (round(v, 4) if isinstance(v, float) else v))
                 for k, v in row.items()} for row in results.to_dict("records")],
    "patterns": PATTERNS, "patterns_pgd": PATTERNS_PGD,
    "compare": {f"{ds} / {m}": {k: round(float(v), 4) for k, v in row.items()} for (ds, m), row in compare.iterrows()},
    "transfer": {ds: tab(m) for ds, m in TRANSFER.items()},
    "transfer_eps": TRANSFER_EPS,
    "gradient_masking_check_passed": gm_ok,
    "runtime_min": round((time.time() - T0) / 60, 1),
}
print(json.dumps(summary, indent=1, ensure_ascii=False))
''', tag="summary")

md(r"""
## References

Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks. *2017 IEEE Symposium on Security
and Privacy*, 39–57. https://doi.org/10.1109/SP.2017.49

Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing adversarial examples. *3rd International
Conference on Learning Representations*. https://arxiv.org/abs/1412.6572

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *2016 IEEE Conference on
Computer Vision and Pattern Recognition*, 770–778. https://doi.org/10.1109/CVPR.2016.90

Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to
adversarial attacks. *6th International Conference on Learning Representations*. https://arxiv.org/abs/1706.06083
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nb.metadata["accelerator"] = "GPU"
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
