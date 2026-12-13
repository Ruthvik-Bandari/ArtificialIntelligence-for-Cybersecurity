"""Build the Capstone 15 notebook (cells defined here; executed with nbconvert or in Google Colab).

Usage:  python build_notebook.py
Output: Bandari_Ruthvik_Nath_Capstone15_Notebook.ipynb
"""
from pathlib import Path

import json

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "Bandari_Ruthvik_Nath_Capstone15_Notebook.ipynb"
# Markdown that states results is filled from the run's own summary.json (written by the notebook's last cell).
# Workflow: build -> execute -> rebuild (markdown only changes) -> copy the executed outputs across.
R = json.loads((HERE / "summary.json").read_text()) if (HERE / "summary.json").exists() else None
if R and "grid_spread" not in R.get("tuning", {}):   # summary from an older version of the notebook
    R = None
P = lambda v, d=1: f"{100 * v:.{d}f}%"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s, tag=None):
    cell = nbf.v4.new_code_cell(s.strip("\n"))
    if tag:
        cell.metadata["tags"] = [tag]
    cells.append(cell)


md(r"""
# Critical Vulnerabilities of AI Systems: FGSM Evasion and Defenses on MNIST

**AAI6680 AI for Cybersecurity, Capstone (Module 15)** · Ruthvik Nath Bandari · Northeastern University ·
Instructor: Mimoza Dimodugno, PhD

## Problem definition

**Problem.** An image classifier that is 99% accurate on clean data can be made to fail by changes to its input that a
person barely notices. In security settings (malware, fraud and medical-image classifiers) an attacker controls the
input, so clean accuracy says little about how the model behaves under attack.

**Goals.**
1. Build and tune a TensorFlow classifier for handwritten digits (MNIST).
2. Attack it with the Fast Gradient Sign Method (FGSM; Goodfellow et al., 2015) and measure the damage across attack
   budgets ε. A stronger iterative attack (PGD; Madry et al., 2018) serves as a check.
3. Defend it with **adversarial training**, and demonstrate a **gradient-masking** defense that only *looks* robust
   (Athalye et al., 2018).
4. Compare pre-defense and post-defense accuracy, precision, recall and F1 under attack. Show confusion matrices and
   error examples.

**Scope.** White-box, untargeted evasion attacks at test time with an L∞ budget, on 28×28 grey-scale images. Poisoning,
model theft and physical-world attacks are discussed in the report, not run here.

**How to run.** Google Colab: *Runtime → Run all* (CPU works, about 30–45 minutes; a T4 GPU is much faster). Locally:
see `README.md` and `requirements.txt`. The last cell prints a JSON summary of every number used in the report and
slides.

| Requirement | Where |
|---|---|
| Problem definition | This cell |
| Data and features, preprocessing | Section 1 |
| Model building: baseline, tuning, improvement | Section 2 |
| Evaluation: precision, recall, F1, confusion matrix, error examples | Sections 3, 4 and 7 |
| FGSM attack implementation | Section 4 |
| Defenses: adversarial training; gradient masking | Sections 5 and 6 |
| Pre- vs post-defense accuracy under attack | Section 7 |
| Ethics: false positives/negatives, privacy | Section 8 |
| Reproducibility: seeds, versions, requirements | Section 0, `requirements.txt`, `README.md` |
""")

md(r"""
## 0. Setup

Every random step uses `SEED = 42`. GPU kernels are not bit-for-bit deterministic, so a GPU re-run can differ in the
last decimal places. All hyperparameters live in `CFG`.
""")

code(r'''
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow's C++ info messages

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

SEED = 42
tf.keras.utils.set_random_seed(SEED)          # seeds Python, NumPy and TensorFlow together
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
T_START = time.time()

CFG = {
    "val_size": 6000,                       # stratified validation split taken from the 60,000 training images
    "batch": 128,
    "grid": [{"filters": f, "dropout": d, "lr": lr}                   # CNN tuning grid: 2 x 2 x 2 = 8 settings
             for f in (16, 32) for d in (0.25, 0.5) for lr in (1e-3, 5e-4)],
    "grid_epochs": 2,                       # short runs to rank the grid
    "max_epochs": 10,                       # final CNN: early stopping on validation loss
    "eps_list": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],   # L-infinity budgets in pixel units ([0, 1] scale)
    "eps_headline": 0.2,                    # budget used for the detailed tables and figures
    "eps_train": 0.3,                       # adversarial-training budget (standard MNIST budget, Madry et al., 2018)
    "fast_alpha": 0.375,                    # fast FGSM training: step after a random start = 1.25 * eps_train (Wong et al., 2020)
    "pgd_train_steps": 3, "pgd_train_alpha": 0.15,   # PGD training (Madry et al., 2018), 3 steps from a random start
    "at_epochs": 6,
    "pgd_steps": 40, "pgd_alpha": 0.01,     # PGD with random start, used to check FGSM-based conclusions
    "pgd_subset": 2000,                     # PGD sweep runs on the first 2,000 test images (full set at the headline ε)
    "mask_T": 100.0,                        # softmax temperature for the gradient-masking demo
}
print(f"Python {platform.python_version()} | TensorFlow {tf.__version__} | NumPy {np.__version__} | "
      f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | matplotlib {matplotlib.__version__}")
print("GPU:", tf.config.list_physical_devices("GPU") or "none (CPU run)")
''')

md(r"""
## 1. Data and features

### 1.1 Loading MNIST

MNIST (LeCun et al., 1998) holds 70,000 hand-written digits: 60,000 for training and 10,000 for testing. The notebook
loads the TensorFlow Datasets copy linked in the assignment (https://www.tensorflow.org/datasets/catalog/mnist). If
TensorFlow Datasets is not installed, it falls back to `tf.keras.datasets.mnist`, which holds the same images.
""")

code(r'''
try:
    import tensorflow_datasets as tfds
    (x_train_full, y_train_full), (x_test, y_test) = tfds.as_numpy(
        tfds.load("mnist", split=["train", "test"], as_supervised=True, batch_size=-1))
    SOURCE = f"tensorflow_datasets {tfds.__version__} (mnist)"
except Exception as err:                       # offline or package missing: same data through Keras
    print("TFDS unavailable, using tf.keras.datasets.mnist:", type(err).__name__)
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train_full, x_test = x_train_full[..., None], x_test[..., None]
    SOURCE = "tf.keras.datasets.mnist"

print("source:", SOURCE)
print("raw shapes:", x_train_full.shape, x_test.shape, "| dtype:", x_train_full.dtype,
      "| pixel range:", x_train_full.min(), "to", x_train_full.max())
''')

md(r"""
### 1.2 Features and preprocessing

**Features.** Each image is 28 × 28 = **784 pixel intensities**, one channel, 0 (black) to 255 (white). There are no
hand-made features. The CNN learns its own features (strokes, loops and edges) from raw pixels. This matters for
security, because the attacker edits exactly these features: every pixel is a dimension the attacker can move.

**Preprocessing plan.**
1. Scale pixels to **[0, 1]** (divide by 255). The attack budget ε is then in pixel units: ε = 0.2 lets each pixel move
   by up to 20% of its full range. Every adversarial image is clipped back to [0, 1] so it stays a valid image.
2. Keep the channel axis (28 × 28 × 1) for the convolutional layers.
3. Split off a **stratified 6,000-image validation set** for tuning and early stopping. The 10,000 test images are used
   only for final evaluation.
4. **No data augmentation.** Augmentation would itself change robustness and blur the comparison between defenses.
""")

code(r'''
def prep(x):
    return x.astype("float32") / 255.0

x_train, x_val, y_train, y_val = train_test_split(
    prep(x_train_full), y_train_full.astype("int64"), test_size=CFG["val_size"],
    stratify=y_train_full, random_state=SEED)
x_test, y_test = prep(x_test), y_test.astype("int64")
print(f"train {x_train.shape} | val {x_val.shape} | test {x_test.shape}")

counts = pd.DataFrame({"train": np.bincount(y_train), "val": np.bincount(y_val), "test": np.bincount(y_test)})
counts.index.name = "digit"
print(counts.T.to_string())
print(f"Largest class / smallest class in train: {counts.train.max() / counts.train.min():.2f}  (close to balanced)")
frac_extreme = np.mean((x_train < 0.05) | (x_train > 0.95))
print(f"Pixels that are near-black or near-white: {frac_extreme:.1%}  (MNIST is almost binary)")
''')

code(r'''
fig = plt.figure(figsize=(11, 5.2))
gs = fig.add_gridspec(3, 10, height_ratios=[1, 1, 1.25], hspace=0.45)
for d in range(10):                                   # one example per digit + the class mean image
    ax = fig.add_subplot(gs[0, d]); ax.imshow(x_train[np.argmax(y_train == d)].squeeze(), cmap="gray"); ax.axis("off")
    ax.set_title(str(d), fontsize=10)
    ax = fig.add_subplot(gs[1, d]); ax.imshow(x_train[y_train == d].mean(0).squeeze(), cmap="magma"); ax.axis("off")
ax = fig.add_subplot(gs[2, :5])
ax.bar(range(10), counts.train, color="#3b6ea5"); ax.set_xticks(range(10)); ax.set_xlabel("digit")
ax.set_ylabel("training images"); ax.set_title("Class balance (training split)", fontsize=10)
ax = fig.add_subplot(gs[2, 5:])
ax.hist(x_train.ravel(), bins=50, color="#3b6ea5", log=True); ax.set_xlabel("pixel value after scaling")
ax.set_ylabel("pixels (log scale)"); ax.set_title("Pixel intensities cluster at 0 and 1", fontsize=10)
fig.suptitle("MNIST: one image per digit (row 1), class mean images (row 2)", fontsize=12)
fig.savefig(FIG / "fig_data.png", dpi=150, bbox_inches="tight"); plt.show()
''', tag="fig_data")

md(r"""
**Reading the figure.** The classes are close to balanced, so accuracy and macro-F1 tell a similar story. The pixel
histogram is the key feature fact for this project: almost all pixels sit at 0 or 1. A pixel that is 0 can only move
up and a pixel that is 1 only down, so after clipping an FGSM step mostly adds a faint grey haze to the black
background. A person still reads the digit easily.
""")

md(r"""
## 2. Model building

### 2.1 Baseline: a multilayer perceptron

The first baseline is the simplest reasonable neural network: flatten the 784 pixels into one hidden layer of 128 ReLU
units. Every model outputs **logits** (raw scores) and uses cross-entropy computed from logits, which is numerically
stable and gives the attack clean gradients.
""")

code(r'''
LOSS = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

def compile_model(m, lr=1e-3):
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=LOSS, metrics=["accuracy"])
    return m

def build_mlp():
    return compile_model(tf.keras.Sequential([
        tf.keras.Input((28, 28, 1)), tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dense(10)], name="mlp"))

def build_cnn(filters=32, dropout=0.25, name="cnn", lr=1e-3):
    """Two 3x3 conv layers -> max-pool -> dense 128 -> 10 logits, dropout after pooling and after the dense layer."""
    return compile_model(tf.keras.Sequential([
        tf.keras.Input((28, 28, 1)),
        tf.keras.layers.Conv2D(filters, 3, activation="relu"),
        tf.keras.layers.Conv2D(2 * filters, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(), tf.keras.layers.Dropout(dropout), tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(10)], name=name), lr=lr)

def predict(model, x):
    return np.argmax(model.predict(x, batch_size=1000, verbose=0), axis=1)

def accuracy(model, x, y):
    return float(np.mean(predict(model, x) == y))

t = time.time()
mlp = build_mlp()
mlp.fit(x_train, y_train, batch_size=CFG["batch"], epochs=5, validation_data=(x_val, y_val), verbose=0)
MLP_VAL = accuracy(mlp, x_val, y_val)
print(f"MLP baseline: validation accuracy {MLP_VAL:.4f} ({mlp.count_params():,} parameters, {time.time() - t:.0f}s)")
''')

md(r"""
### 2.2 Tuning a convolutional network

A CNN suits images better because its filters share weights across positions. Two hyperparameters are tuned on the
validation set with a grid of eight settings: the number of filters (16 or 32 in the first layer, twice that in the
second), the dropout rate (0.25 or 0.5) and the Adam learning rate (0.001 or 0.0005). Each setting trains for 2 epochs,
which is enough to rank them. Then the winner is trained to convergence with early stopping on validation loss. The test
set is not touched during tuning.
""")

code(r'''
rows = []
for g in CFG["grid"]:
    tf.keras.utils.set_random_seed(SEED)
    m = build_cnn(g["filters"], g["dropout"], lr=g["lr"])
    h = m.fit(x_train, y_train, batch_size=CFG["batch"], epochs=CFG["grid_epochs"],
              validation_data=(x_val, y_val), verbose=0)
    rows.append({**g, "params": m.count_params(), "val_acc": h.history["val_accuracy"][-1],
                 "val_loss": h.history["val_loss"][-1]})
GRID = pd.DataFrame(rows).sort_values("val_acc", ascending=False).reset_index(drop=True)
print(GRID.round(4).to_string(index=False))
BEST = {"filters": int(GRID.filters[0]), "dropout": float(GRID.dropout[0]), "lr": float(GRID.lr[0])}
GRID_SPREAD = float(GRID.val_acc.max() - GRID.val_acc.min())
print("chosen:", BEST, f"| spread between best and worst setting: {100 * GRID_SPREAD:.2f} points "
      f"({GRID_SPREAD * len(y_val):.0f} of {len(y_val):,} validation images)")
''')

code(r'''
tf.keras.utils.set_random_seed(SEED)
baseline = build_cnn(BEST["filters"], BEST["dropout"], name="baseline_cnn", lr=BEST["lr"])
t = time.time()
hist = baseline.fit(x_train, y_train, batch_size=CFG["batch"], epochs=CFG["max_epochs"],
                    validation_data=(x_val, y_val), verbose=0,
                    callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                                restore_best_weights=True)])
BASE_VAL = accuracy(baseline, x_val, y_val)
print(f"trained {len(hist.history['loss'])} epochs in {time.time() - t:.0f}s; "
      f"best epoch by validation loss: {int(np.argmin(hist.history['val_loss'])) + 1}")
print(f"validation accuracy: MLP {MLP_VAL:.4f} -> tuned CNN {BASE_VAL:.4f} "
      f"(validation errors cut by {1 - (1 - BASE_VAL) / (1 - MLP_VAL):.0%})")
''')

md(r"""
**What improved and why.** The CNN's convolutions see local strokes wherever they appear in the image, while the MLP has
to learn every position separately.""" + (f""" In this run the tuned CNN reached {P(R['tuning']['val_acc'], 2)} validation
accuracy against the MLP's {P(R['tuning']['mlp_val_acc'], 2)}, removing {1 - (1 - R['tuning']['val_acc']) / (1 - R['tuning']['mlp_val_acc']):.0%}
of its validation errors. That architecture change is the real improvement. Inside the grid, the best and worst settings
differed by only {100 * R['tuning']['grid_spread']:.2f} points ({R['tuning']['grid_spread'] * 6000:.0f} of 6,000 images), so
the choice of {R['tuning']['chosen']} is a reasonable pick rather than a decisive one: on MNIST this CNN is not sensitive
to these settings.""" if R else "") + """ Early stopping keeps the epoch with the lowest validation loss, so the final model
is not over-fitted. This tuned CNN is the **baseline** that is attacked and then defended below.
""")

md(r"""
## 3. Clean evaluation of the baseline

Accuracy alone hides which digits fail. Per-class precision, recall and F1 and a confusion matrix show it. In a security
model a false negative is a missed attack and a false positive is a false alarm. Here each digit plays the role of a
class whose misses we want to see.
""")

code(r'''
def metrics(model, x, y):
    p = predict(model, x)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, p), "macro_precision": pr, "macro_recall": rc, "macro_f1": f1}, p

BASE_CLEAN, pred_clean = metrics(baseline, x_test, y_test)
print({k: round(v, 4) for k, v in BASE_CLEAN.items()})
print(classification_report(y_test, pred_clean, digits=4))

wrong = np.where(pred_clean != y_test)[0]
print(f"{len(wrong)} of {len(y_test):,} clean test images are misclassified")
fig, axes = plt.subplots(1, 10, figsize=(11, 1.8))
for ax, i in zip(axes, wrong[:10]):
    ax.imshow(x_test[i].squeeze(), cmap="gray"); ax.axis("off")
    ax.set_title(f"true {y_test[i]}\npred {pred_clean[i]}", fontsize=9)
fig.suptitle("Clean error examples: the baseline's genuine mistakes", fontsize=11, y=1.12)
fig.savefig(FIG / "fig_clean_errors.png", dpi=150, bbox_inches="tight"); plt.show()
''')

md(r"""
The clean mistakes are mostly digits a person might also hesitate over: unusual strokes, or a 4 that looks like a 9.
This is the baseline's honest error. The attacks below create errors on images that are *not* ambiguous.
""")

md(r"""
## 4. The FGSM evasion attack

FGSM (Goodfellow et al., 2015) takes one step in the direction that increases the model's loss the fastest, under an
L∞ budget ε:

$$x_{adv} = \mathrm{clip}_{[0,1]}\big(x + \varepsilon \cdot \mathrm{sign}(\nabla_x \, L(f(x), y))\big)$$

The attacker needs the gradient of the loss with respect to the **input** (white-box access). `tf.GradientTape`
records the forward pass and returns that gradient. The sign keeps only each pixel's direction, so every pixel moves by
exactly ε (unless clipping stops it).

**PGD** (projected gradient descent; Madry et al., 2018) repeats smaller FGSM-style steps (40 steps of 0.01 here) from a
random start, and projects back into the ε-ball after each step. It is the standard check that a model which survives
FGSM is really robust, not just resistant to one weak attack.
""")

code(r'''
@tf.function
def fgsm(model, x, y, eps):
    """One-step FGSM on a batch: move each pixel by eps in the sign of the loss gradient, then clip to [0, 1]."""
    with tf.GradientTape() as tape:
        tape.watch(x)
        loss = LOSS(y, model(x, training=False))
    grad = tape.gradient(loss, x)
    return tf.clip_by_value(x + eps * tf.sign(grad), 0.0, 1.0)

@tf.function
def pgd(model, x, y, eps):
    """PGD (L-infinity) with a uniform random start, CFG['pgd_steps'] steps of size CFG['pgd_alpha']."""
    x_adv = tf.clip_by_value(x + tf.random.uniform(tf.shape(x), -eps, eps), 0.0, 1.0)
    for _ in tf.range(CFG["pgd_steps"]):
        with tf.GradientTape() as tape:
            tape.watch(x_adv)
            loss = LOSS(y, model(x_adv, training=False))
        x_adv = x_adv + CFG["pgd_alpha"] * tf.sign(tape.gradient(loss, x_adv))
        x_adv = tf.clip_by_value(tf.clip_by_value(x_adv, x - eps, x + eps), 0.0, 1.0)   # project, then keep valid
    return x_adv

def attack(fn, model, x, y, eps, batch=1000):
    """Run an attack function over a whole array in batches (white-box: gradients of `model` itself)."""
    if eps == 0:
        return x.copy()
    return np.concatenate([fn(model, tf.constant(x[i:i + batch]), tf.constant(y[i:i + batch]),
                              tf.constant(eps, tf.float32)).numpy() for i in range(0, len(x), batch)])

EPS = CFG["eps_headline"]
t = time.time()
x_fgsm_base = attack(fgsm, baseline, x_test, y_test, EPS)
print(f"FGSM on 10,000 test images: {time.time() - t:.1f}s; max |perturbation| = "
      f"{np.abs(x_fgsm_base - x_test).max():.3f} (budget {EPS})")
BASE_FGSM, pred_fgsm_base = metrics(baseline, x_fgsm_base, y_test)
print(f"baseline accuracy: clean {BASE_CLEAN['accuracy']:.4f} -> FGSM ε = {EPS}: {BASE_FGSM['accuracy']:.4f}")
print(classification_report(y_test, pred_fgsm_base, digits=4))
''')

code(r'''
BASE_FGSM_CURVE = []
for e in CFG["eps_list"]:
    BASE_FGSM_CURVE.append(accuracy(baseline, attack(fgsm, baseline, x_test, y_test, e), y_test))
    print(f"ε = {e:<5} baseline FGSM accuracy {BASE_FGSM_CURVE[-1]:.4f}")

n_pgd = CFG["pgd_subset"]
t = time.time()
BASE_PGD = accuracy(baseline, attack(pgd, baseline, x_test, y_test, EPS), y_test)
print(f"PGD-{CFG['pgd_steps']} ε = {EPS} on all 10,000 test images: baseline accuracy {BASE_PGD:.4f} "
      f"({time.time() - t:.0f}s)")
''')

md(r"""
The sweep shows accuracy falling steadily as ε grows. PGD at the headline budget is the stronger test: it spends 40
small steps where FGSM spends one. The next figure shows what the attack looks like: for one digit of each class, the
clean image, the perturbation and the adversarial image the baseline gets wrong.
""")

code(r'''
idx = [int(np.argmax((y_test == d) & (pred_clean == y_test) & (pred_fgsm_base != y_test))) for d in range(10)]
fig, axes = plt.subplots(3, 10, figsize=(11, 3.9))
for c, i in enumerate(idx):
    delta = x_fgsm_base[i] - x_test[i]
    axes[0, c].imshow(x_test[i].squeeze(), cmap="gray", vmin=0, vmax=1)
    axes[0, c].set_title(f"clean: {pred_clean[i]}", fontsize=9)
    axes[1, c].imshow(delta.squeeze(), cmap="RdBu_r", vmin=-EPS, vmax=EPS)
    axes[2, c].imshow(x_fgsm_base[i].squeeze(), cmap="gray", vmin=0, vmax=1)
    axes[2, c].set_title(f"FGSM: {pred_fgsm_base[i]}", fontsize=9, color="#b2182b")
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
for r, lab in enumerate(["clean", "perturbation", "adversarial"]):
    axes[r, 0].set_ylabel(lab, fontsize=9)
fig.suptitle(f"FGSM error examples (ε = {EPS}): correctly classified digits the attack flips", fontsize=11)
fig.savefig(FIG / "fig_fgsm_examples.png", dpi=150, bbox_inches="tight"); plt.show()

flips = pd.Series([f"{a}→{b}" for a, b in zip(y_test, pred_fgsm_base) if a != b]).value_counts().head(5)
print("Most common FGSM flips (true→predicted):", ", ".join(f"{k} ({v})" for k, v in flips.items()))
''', tag="fig_fgsm_examples")

md(r"""
**Reading the figure.** The middle row is the attack: a ±ε pattern spread over the whole image, red where pixels got
brighter and blue where they got darker. Every digit in the bottom row is still easy for a person to read, yet the
baseline changes its answer. PGD is far stronger than one FGSM step on the same budget. That gap is why robustness
claims must be tested with more than FGSM.
""")

md(r"""
## 5. Defense 1: adversarial training

Adversarial training (Goodfellow et al., 2015; Madry et al., 2018) puts attacks into training: the model learns from
adversarial images as well as clean ones. Two versions are trained, with the same architecture, tuned hyperparameters
and seed as the baseline, so the defense is the only difference:

* **Fast FGSM training** (Wong et al., 2020): each batch gets a uniform random start inside the ε-ball, then **one**
  FGSM step of 1.25 ε, projected back into the ball. It costs about one extra gradient per batch.
* **PGD training** (Madry et al., 2018): the same random start, then **three** steps of 0.15, each projected back into
  the ball. It costs about three extra gradients per batch.

In both, the adversarial images are crafted **on the fly** against the model's *current* weights, and the model trains
on each clean batch together with its adversarial copy (50% / 50%), which keeps clean accuracy high. (Wong et al. and
Madry et al. train on adversarial images only, and Madry et al. use 40 PGD steps for MNIST; the 50/50 mix and 3 steps
are this notebook's cheaper variants.) The training
budget is ε = 0.3, the standard MNIST budget (Madry et al., 2018), so all test budgets up to 0.3 are covered.

Validation accuracy under PGD is logged every epoch. It is the alarm for **catastrophic overfitting** (Wong et al.,
2020): a model that learns to beat the one-step attack it is trained on while its robustness to iterative attacks
collapses.
""")

code(r'''
E_TR = CFG["eps_train"]

def adversarial_training(name, steps, alpha):
    """Train a fresh tuned CNN on 50% clean + 50% adversarial batches; the attack runs against the current weights."""
    tf.keras.utils.set_random_seed(SEED)
    model = build_cnn(BEST["filters"], BEST["dropout"], name=name)
    opt = tf.keras.optimizers.Adam(BEST["lr"])

    @tf.function
    def train_step(x, y):
        x_adv = tf.clip_by_value(x + tf.random.uniform(tf.shape(x), -E_TR, E_TR), 0.0, 1.0)     # random start
        for _ in range(steps):                                                                 # FGSM / PGD steps
            with tf.GradientTape() as tape:
                tape.watch(x_adv)
                loss = LOSS(y, model(x_adv, training=False))
            x_adv = x_adv + alpha * tf.sign(tape.gradient(loss, x_adv))
            x_adv = tf.clip_by_value(tf.clip_by_value(x_adv, x - E_TR, x + E_TR), 0.0, 1.0)    # project + valid
        xb, yb = tf.concat([x, x_adv], 0), tf.concat([y, y], 0)                                # 50% clean, 50% adv
        with tf.GradientTape() as tape:
            loss = LOSS(yb, model(xb, training=True))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(len(x_train), seed=SEED).batch(CFG["batch"])
    log = []
    for ep in range(CFG["at_epochs"]):
        t = time.time()
        losses = [float(train_step(xb, yb)) for xb, yb in ds]
        sub = slice(0, 1000)
        row = {"model": name, "epoch": ep + 1, "loss": round(float(np.mean(losses)), 4),
               "val_clean": accuracy(model, x_val, y_val),
               "val_FGSM_0.3": accuracy(model, attack(fgsm, model, x_val[sub], y_val[sub], E_TR), y_val[sub]),
               "val_PGD_0.3": accuracy(model, attack(pgd, model, x_val[sub], y_val[sub], E_TR), y_val[sub]),
               "seconds": round(time.time() - t)}
        log.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return model, log

print("Fast FGSM training (1 step of 1.25 ε after a random start)")
fast_at, LOG_FAST = adversarial_training("fast_fgsm_at", 1, CFG["fast_alpha"])
print("\nPGD training (3 steps of 0.15 after a random start)")
robust, LOG_PGD = adversarial_training("pgd_at", CFG["pgd_train_steps"], CFG["pgd_train_alpha"])
AT_LOG = pd.DataFrame(LOG_FAST + LOG_PGD)
''')

code(r'''
FAST = {"clean": accuracy(fast_at, x_test, y_test)}
for e in (EPS, 0.3):
    FAST[f"fgsm_{e}"] = accuracy(fast_at, attack(fgsm, fast_at, x_test, y_test, e), y_test)
    FAST[f"pgd_{e}"] = accuracy(fast_at, attack(pgd, fast_at, x_test[:n_pgd], y_test[:n_pgd], e), y_test[:n_pgd])
print(pd.Series(FAST, name="fast FGSM-trained model (FGSM on 10,000, PGD on the first 2,000 test images)").round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, (nm, g) in zip(axes, AT_LOG.groupby("model", sort=False)):
    ax.plot(g.epoch, g["val_clean"], "o-", color="#7f7f7f", label="clean")
    ax.plot(g.epoch, g["val_FGSM_0.3"], "o-", color="#d6a400", label="FGSM ε = 0.3")
    ax.plot(g.epoch, g["val_PGD_0.3"], "o-", color="#2166ac", label="PGD-40 ε = 0.3")
    ax.set_title({"fast_fgsm_at": "Fast FGSM training", "pgd_at": "PGD-3 training"}[nm]); ax.set_xlabel("epoch")
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
axes[0].set_ylabel("validation accuracy (1,000 images)"); axes[1].legend(fontsize=8, loc="lower right")
fig.suptitle("Robustness during adversarial training", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "fig_training.png", dpi=150, bbox_inches="tight"); plt.show()
''', tag="fig_training")

md(r"""
**Reading the curves.** For each training method the figure tracks clean, FGSM and PGD accuracy on 1,000 validation
images after every epoch. The question is whether FGSM and PGD accuracy rise *together*. If FGSM accuracy climbs while
PGD accuracy stays near zero, the model has learned to defeat the one-step attack, not to classify the neighbourhood of
each digit correctly. That is the signature of catastrophic overfitting (Wong et al., 2020).
""")

code(r'''
# "robust to FGSM only": FGSM accuracy at the training budget is at least 50 points above PGD accuracy
collapsed = FAST["fgsm_0.3"] - FAST["pgd_0.3"] > 0.5
print("Reading the training curves")
print(f"- Fast FGSM training: at ε = 0.3, FGSM accuracy {FAST['fgsm_0.3']:.1%} but PGD accuracy {FAST['pgd_0.3']:.1%}"
      f" (at ε = {EPS}: {FAST[f'fgsm_{EPS}']:.1%} vs {FAST[f'pgd_{EPS}']:.1%}). "
      + ("It was robust to FGSM only, the signature of catastrophic overfitting: validation PGD accuracy at ε = 0.3 "
         f"never rose above {max(r['val_PGD_0.3'] for r in LOG_FAST):.1%} in any epoch, so FGSM accuracy alone "
         "would have overstated its robustness."
         if collapsed else "Its FGSM and PGD accuracy stayed close: no sign of catastrophic overfitting in this run."))
print(f"- PGD-3 training: validation PGD ε = 0.3 accuracy reached {LOG_PGD[-1]['val_PGD_0.3']:.1%} after "
      f"{CFG['at_epochs']} epochs; it is used as the defended model from here on.")
''')

md(r"""
## 6. Defense 2: gradient masking (and why it is not a defense)

Gradient masking hides or breaks the gradient the attacker relies on, without making the model any more correct
(Papernot et al., 2017; Athalye et al., 2018). Defensive distillation (Papernot et al., 2016) is the best-known example:
a model trained at a high softmax temperature outputs probabilities so saturated that, in floating point, the gradient
of the loss is exactly zero.

The demo reproduces that effect **without retraining**. The "masked" model returns `softmax(T · logits)` with T = 100,
on top of the unchanged baseline. Its predictions (the arg-max) are identical to the baseline's, so its true robustness
is identical too. Three attacks are compared:

1. **naive FGSM**, through the masked model's probability output with the standard clipped cross-entropy
   (what a tool such as Keras computes from probabilities);
2. **FGSM on the logits**, which an adaptive attacker uses once they see the zero gradients;
3. **transfer attack**: FGSM images crafted on the separately trained MLP and then fed to the masked model (black-box;
   no gradients of the target needed).
""")

code(r'''
T = CFG["mask_T"]

def masked_probs(x):
    return tf.nn.softmax(T * baseline(x, training=False))

@tf.function
def naive_fgsm_masked(model, x, y, eps):
    """FGSM through the saturated probabilities, with the usual clip to [1e-7, 1] before the log."""
    with tf.GradientTape() as tape:
        tape.watch(x)
        p_true = tf.gather(masked_probs(x), y, batch_dims=1)
        loss = -tf.math.log(tf.clip_by_value(p_true, 1e-7, 1.0))
    grad = tape.gradient(loss, x)
    return tf.clip_by_value(x + eps * tf.sign(grad), 0.0, 1.0)

def masked_accuracy(x):
    return float(np.mean(np.argmax(np.concatenate([masked_probs(x[i:i + 1000]).numpy()
                                                   for i in range(0, len(x), 1000)]), 1) == y_test))

@tf.function
def naive_grad(x, y):
    with tf.GradientTape() as tape:
        tape.watch(x)
        loss = -tf.math.log(tf.clip_by_value(tf.gather(masked_probs(x), y, batch_dims=1), 1e-7, 1.0))
    return tape.gradient(loss, x)

ZERO_GRAD = float(np.mean(np.concatenate([
    np.all(naive_grad(tf.constant(x_test[i:i + 1000]), tf.constant(y_test[i:i + 1000])).numpy() == 0, axis=(1, 2, 3))
    for i in range(0, len(x_test), 1000)])))
x_naive = attack(naive_fgsm_masked, None, x_test, y_test, EPS)
UNCHANGED = float(np.mean(np.all(x_naive == x_test, axis=(1, 2, 3))))
x_transfer = attack(fgsm, mlp, x_test, y_test, EPS)
MASK = {"clean": masked_accuracy(x_test),
        "fgsm_naive": masked_accuracy(x_naive),
        "fgsm_logits": masked_accuracy(attack(fgsm, baseline, x_test, y_test, EPS)),
        "transfer_from_mlp": masked_accuracy(x_transfer)}
print(f"test images whose input gradient is exactly zero: {ZERO_GRAD:.1%}; left unchanged by naive FGSM: {UNCHANGED:.1%}")
print(pd.Series(MASK, name=f"masked model accuracy, ε = {EPS}").round(4).to_string())
''')

md(r"""
**What this shows.** Naive FGSM leaves almost every image untouched, because the gradient is exactly zero, so the
masked model *looks* robust. Its real accuracy under the same budget is shown by the logit attack. That number equals
the baseline's FGSM accuracy **by construction**: the masked model is the baseline plus a monotone output layer, so it
makes the same predictions on the same images. The transfer attack lowers accuracy without any gradient access to the
target at all. This is the pattern Athalye et al. (2018) found in 7 of 9
defenses published at ICLR 2018: hiding gradients defeats one attack implementation, not the attacker. The sanity
checks in Section 7 (PGD weaker than FGSM? accuracy near 0 at a huge ε?) are how this failure is caught.
""")

md(r"""
## 7. Pre-defense vs post-defense evaluation

From here on, "adv-trained" means the **PGD-trained** model from Section 5. The first cell computes every headline
number: FGSM on all 10,000 test images at each ε, PGD-40 on all images at ε = 0.2 and on the first 2,000 at ε = 0.1,
0.2 and 0.3, and the sanity check (PGD at ε = 0.5 should drive accuracy close to zero; if it did not, the model would be
masking gradients rather than being robust). Each model is always attacked through its own gradients.
""")

code(r'''
ROB_CLEAN, pred_clean_rob = metrics(robust, x_test, y_test)
x_fgsm_rob = attack(fgsm, robust, x_test, y_test, EPS)
ROB_FGSM, pred_fgsm_rob = metrics(robust, x_fgsm_rob, y_test)
ROB_FGSM_CURVE = [accuracy(robust, attack(fgsm, robust, x_test, y_test, e), y_test) for e in CFG["eps_list"]]
t = time.time()
ROB_PGD = accuracy(robust, attack(pgd, robust, x_test, y_test, EPS), y_test)
print(f"PGD on the robust model: {time.time() - t:.0f}s")

# PGD sweep on a fixed subset (first 2,000 test images) for both models, plus the ε = 0.5 sanity check
xs, ys = x_test[:n_pgd], y_test[:n_pgd]
PGD_EPS = [0.1, 0.2, 0.3]
PGD_CURVE = {name: [accuracy(m, attack(pgd, m, xs, ys, e), ys) for e in PGD_EPS]
             for name, m in (("baseline", baseline), ("adv_trained", robust))}
SANITY = accuracy(robust, attack(pgd, robust, xs[:1000], ys[:1000], 0.5), ys[:1000])

rows = []
for e, b, r in zip(CFG["eps_list"], BASE_FGSM_CURVE, ROB_FGSM_CURVE):
    rows.append({"ε": e, "baseline FGSM": b, "adv-trained FGSM": r, "gain (points)": 100 * (r - b)})
CMP = pd.DataFrame(rows)
print("FGSM accuracy on all 10,000 test images (each model attacked with its own gradients):")
print(CMP.round(4).to_string(index=False))
print(f"\nPGD-{CFG['pgd_steps']} accuracy on the first {n_pgd:,} test images:")
print(pd.DataFrame(PGD_CURVE, index=[f"ε = {e}" for e in PGD_EPS]).round(4).to_string())
print(f"\nSanity check: PGD at ε = 0.5 (half the pixel range) leaves the robust model {SANITY:.1%} accuracy "
      f"(near 0 is expected; a high value would point to gradient masking)")

HEAD = pd.DataFrame({
    "baseline": [BASE_CLEAN["accuracy"], BASE_CLEAN["macro_f1"], BASE_FGSM["accuracy"], BASE_FGSM["macro_f1"], BASE_PGD],
    "adv-trained": [ROB_CLEAN["accuracy"], ROB_CLEAN["macro_f1"], ROB_FGSM["accuracy"], ROB_FGSM["macro_f1"], ROB_PGD],
    "masked (looks)": [MASK["clean"], np.nan, MASK["fgsm_naive"], np.nan, np.nan],
    "masked (real)": [MASK["clean"], np.nan, MASK["fgsm_logits"], np.nan, np.nan]},
    index=["clean accuracy", "clean macro-F1", f"FGSM ε={EPS} accuracy", f"FGSM ε={EPS} macro-F1",
           f"PGD-{CFG['pgd_steps']} ε={EPS} accuracy"])
print("\nHeadline comparison, 10,000 test images:")
print(HEAD.round(4).to_string())
''')

md(r"""
**Per-class precision, recall and F1 under attack.** Accuracy can hide a defense that protects most classes and abandons
one. The report below and the per-class F1 comparison show whether every digit is protected.
""")

code(r'''
print(f"Adversarially trained model under FGSM ε = {EPS}:")
print(classification_report(y_test, pred_fgsm_rob, digits=4))
per_class = pd.DataFrame({
    "baseline F1 (FGSM)": precision_recall_fscore_support(y_test, pred_fgsm_base, average=None, zero_division=0)[2],
    "adv-trained F1 (FGSM)": precision_recall_fscore_support(y_test, pred_fgsm_rob, average=None, zero_division=0)[2]})
per_class.index.name = "digit"
print(per_class.round(3).T.to_string())
''')

md(r"""
**Accuracy under attack.** Left: accuracy against ε for both models, under FGSM (solid) and PGD-40 (dashed), plus the
fast FGSM-trained model under PGD (dotted). Right: the gradient-masked model under the three attacks from Section 6.
""")

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(CFG["eps_list"], BASE_FGSM_CURVE, "o-", color="#b2182b", label="baseline, FGSM")
ax.plot(CFG["eps_list"], ROB_FGSM_CURVE, "o-", color="#2166ac", label="adv-trained, FGSM")
ax.plot(PGD_EPS, PGD_CURVE["baseline"], "s--", color="#b2182b", alpha=0.7, label=f"baseline, PGD-{CFG['pgd_steps']}")
ax.plot(PGD_EPS, PGD_CURVE["adv_trained"], "s--", color="#2166ac", alpha=0.7, label=f"adv-trained, PGD-{CFG['pgd_steps']}")
ax.plot([EPS, 0.3], [FAST[f"pgd_{EPS}"], FAST["pgd_0.3"]], "^:", color="#1b7837", label=f"fast FGSM-trained, PGD-{CFG['pgd_steps']}")
ax.set_xlabel("attack budget ε (pixel units)"); ax.set_ylabel("test accuracy"); ax.set_ylim(0, 1.02)
ax.set_title("Accuracy under attack"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
ax = axes[1]
names = ["clean", "naive FGSM\n(looks robust)", "FGSM on logits\n(adaptive)", "transfer\nfrom MLP"]
vals = [MASK["clean"], MASK["fgsm_naive"], MASK["fgsm_logits"], MASK["transfer_from_mlp"]]
bars = ax.bar(names, vals, color=["#7f7f7f", "#d6a400", "#b2182b", "#b2182b"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.1%}", ha="center", fontsize=9)
ax.set_ylim(0, 1.1); ax.set_ylabel("test accuracy"); ax.set_title(f"Gradient-masked model, ε = {EPS}")
fig.tight_layout(); fig.savefig(FIG / "fig_robustness.png", dpi=150, bbox_inches="tight"); plt.show()
''', tag="fig_robustness")

md(r"""
**Confusion matrices.** Rows are true digits, columns are predictions; off-diagonal cells are errors. Under attack the
baseline's errors pile into a few columns (the attack pushes many digits toward the same wrong classes), while the
defended model's matrix stays close to diagonal.
""")

code(r'''
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (title, pred) in zip(axes, [("Baseline, clean", pred_clean), (f"Baseline, FGSM ε = {EPS}", pred_fgsm_base),
                                    (f"Adv-trained, FGSM ε = {EPS}", pred_fgsm_rob)]):
    cm = confusion_matrix(y_test, pred, labels=range(10))
    ax.imshow(cm, cmap="Blues", norm=matplotlib.colors.LogNorm(vmin=1, vmax=cm.max()))
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5,
                        color="white" if cm[i, j] > cm.max() / 8 else "black")
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{title}\naccuracy {np.trace(cm) / cm.sum():.1%}", fontsize=10)
fig.suptitle("Confusion matrices (log colour scale; counts printed)", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "fig_confusion.png", dpi=150, bbox_inches="tight"); plt.show()
''', tag="fig_confusion")

md(r"""
**Error examples after the defense.** Images the defended model classifies correctly when clean but gets wrong under
FGSM. Many are thin, broken or unusually written digits, where a small change is enough to cross a class boundary.
""")

code(r'''
still = np.where((pred_fgsm_rob != y_test) & (pred_clean_rob == y_test))[0]
print(f"{len(still)} images the adversarially trained model gets right when clean but wrong under FGSM ε = {EPS}")
fig, axes = plt.subplots(2, 8, figsize=(11, 3.2))
for c, i in enumerate(still[:8]):
    axes[0, c].imshow(x_test[i].squeeze(), cmap="gray", vmin=0, vmax=1)
    axes[0, c].set_title(f"true {y_test[i]}", fontsize=9)
    axes[1, c].imshow(x_fgsm_rob[i].squeeze(), cmap="gray", vmin=0, vmax=1)
    axes[1, c].set_title(f"pred {pred_fgsm_rob[i]}", fontsize=9, color="#b2182b")
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle("Error examples that survive the defense (top: clean, bottom: FGSM)", fontsize=11)
fig.savefig(FIG / "fig_robust_errors.png", dpi=150, bbox_inches="tight"); plt.show()
''', tag="fig_robust_errors")

code(r'''
b_fgsm, r_fgsm, b_pgd, r_pgd = BASE_FGSM["accuracy"], ROB_FGSM["accuracy"], BASE_PGD, ROB_PGD
print("Reading the results")
print(f"- Clean cost of the defense: accuracy {BASE_CLEAN['accuracy']:.2%} -> {ROB_CLEAN['accuracy']:.2%} "
      f"({100 * (ROB_CLEAN['accuracy'] - BASE_CLEAN['accuracy']):+.2f} points).")
print(f"- FGSM ε = {EPS}: {b_fgsm:.1%} -> {r_fgsm:.1%}; macro-F1 {BASE_FGSM['macro_f1']:.3f} -> {ROB_FGSM['macro_f1']:.3f}.")
print(f"- PGD-{CFG['pgd_steps']} ε = {EPS}: {b_pgd:.1%} -> {r_pgd:.1%}. "
      + ("PGD is stronger than FGSM on the defended model, as it should be; "
         if r_pgd < r_fgsm else "PGD is NOT stronger than FGSM: check for gradient masking; ")
      + f"the gap ({100 * (r_fgsm - r_pgd):.1f} points) is robustness that FGSM alone overstates.")
e3 = PGD_EPS.index(0.3)
print(f"- At the training budget ε = 0.3: FGSM accuracy {ROB_FGSM_CURVE[CFG['eps_list'].index(0.3)]:.1%}, PGD "
      f"accuracy {PGD_CURVE['adv_trained'][e3]:.1%} (the fast FGSM-trained model: {FAST['pgd_0.3']:.1%}).")
print(f"- Gradient masking: naive FGSM leaves the masked model at {MASK['fgsm_naive']:.1%}; FGSM on its logits drops "
      f"it to {MASK['fgsm_logits']:.1%}, the undefended baseline's accuracy (identical by construction).")
''')

md(r"""
## 8. Ethics: errors, privacy and responsible use

**False positives and false negatives.** On MNIST a mistake is a wrong digit. In the systems this lab stands in for, the
two error types have different costs. An evasion attack is designed to create **false negatives**: malware scored
benign, a fraudulent payment approved, a tumour missed. A defense that also raises **false positives** sends analysts
chasing false alarms and blocks legitimate users, and alert fatigue then hides the real attacks. Here adversarial
training changed clean accuracy only slightly (Section 7).""" + (f""" In this run clean accuracy went from
{P(R['clean']['baseline'], 2)} to {P(R['clean']['adv_trained'], 2)}, while under FGSM the baseline's recall for the digit
{min(range(10), key=lambda d: R['recall_fgsm_baseline'][d])} fell to {min(R['recall_fgsm_baseline']):.1%}: almost every one of
those digits became a false negative.""" if R and "recall_fgsm_baseline" in R else "") + r""" In other domains the clean-accuracy cost of robustness can
be larger (Tsipras et al., 2019), so the operating threshold should be re-tuned after adding a defense, and both error
rates reported, not just accuracy.

**Privacy.** Robust training is not free for privacy. Song et al. (2019) showed that adversarially trained models leak
more about whether a record was in their training data (membership inference), because they fit each training point's
neighbourhood more tightly. For medical or financial data, that risk has to be assessed alongside robustness. Options
include differential privacy in training (Module 11) and limiting the confidence scores an API returns.

**Dual use and disclosure.** The same code that tests a model can attack one. Testing should run only on systems one is
authorized to test, and found weaknesses should be disclosed responsibly. Results should state the threat model, so a
"robust" claim is not read as robust to everything.

**Mitigations used or recommended.** Evaluate with adaptive and iterative attacks, not one attack. Report per-class
error rates (Section 7), so a defense that protects most classes but abandons one is visible. Pair robust models with
monitoring and human review for high-stakes decisions.
""")

code(r'''
SUMMARY = {
    "data_source": SOURCE,
    "split": {"train": int(len(x_train)), "val": int(len(x_val)), "test": int(len(x_test))},
    "eps_headline": EPS,
    "eps_list": CFG["eps_list"],
    "eps_train": CFG["eps_train"],
    "clean": {"baseline": BASE_CLEAN["accuracy"], "adv_trained": ROB_CLEAN["accuracy"], "mlp_val": MLP_VAL},
    "macro_f1_clean": {"baseline": BASE_CLEAN["macro_f1"], "adv_trained": ROB_CLEAN["macro_f1"]},
    "macro_f1_fgsm": {"baseline": BASE_FGSM["macro_f1"], "adv_trained": ROB_FGSM["macro_f1"]},
    "fgsm": {"baseline": BASE_FGSM_CURVE, "adv_trained": ROB_FGSM_CURVE},
    "fgsm_headline": {"baseline": BASE_FGSM["accuracy"], "adv_trained": ROB_FGSM["accuracy"]},
    "pgd": {"eps": EPS, "steps": CFG["pgd_steps"], "baseline": BASE_PGD, "adv_trained": ROB_PGD,
            "sweep_eps": PGD_EPS, "sweep_n": n_pgd, "sweep": PGD_CURVE, "sanity_eps05_adv_trained": SANITY},
    "masking": {"eps": EPS, "T": T, "clean": MASK["clean"], "fgsm_naive": MASK["fgsm_naive"],
                "fgsm_logits": MASK["fgsm_logits"], "transfer_from_mlp": MASK["transfer_from_mlp"],
                "zero_grad_share": ZERO_GRAD, "unchanged_share": UNCHANGED},
    "tuning": {"chosen": f"{BEST['filters']}/{2 * BEST['filters']} filters, dropout {BEST['dropout']}, learning rate {BEST['lr']:g}",
               "grid": GRID.round(4).to_dict("records"), "val_acc": BASE_VAL, "grid_spread": GRID_SPREAD,
               "mlp_val_acc": MLP_VAL, "epochs_trained": len(hist.history["loss"])},
    "at_log": AT_LOG.round(4).to_dict("records"),
    "fast_fgsm_at": {**FAST, "catastrophic_overfitting": bool(collapsed)},
    "at_method": f"PGD-{CFG['pgd_train_steps']} training, step {CFG['pgd_train_alpha']}, eps {CFG['eps_train']}, 50% clean + 50% adversarial, {CFG['at_epochs']} epochs",
    "errors": {"clean_baseline": int((pred_clean != y_test).sum()),
               "fgsm_baseline": int((pred_fgsm_base != y_test).sum()),
               "fgsm_adv_trained": int((pred_fgsm_rob != y_test).sum()),
               "top_flips_baseline": flips.to_dict()},
    "per_class_f1_fgsm": per_class.to_dict("list"),
    "macro_pr_fgsm": {"baseline": [BASE_FGSM["macro_precision"], BASE_FGSM["macro_recall"]],
                      "adv_trained": [ROB_FGSM["macro_precision"], ROB_FGSM["macro_recall"]]},
    "macro_pr_clean": {"baseline": [BASE_CLEAN["macro_precision"], BASE_CLEAN["macro_recall"]],
                       "adv_trained": [ROB_CLEAN["macro_precision"], ROB_CLEAN["macro_recall"]]},
    "recall_fgsm_baseline": precision_recall_fscore_support(y_test, pred_fgsm_base, average=None, zero_division=0)[1].tolist(),
    "versions": {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__,
                 "scikit_learn": sklearn.__version__, "pandas": pd.__version__},
    "runtime_min": round((time.time() - T_START) / 60, 1),
}
Path("summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
print(json.dumps(SUMMARY, indent=1, default=float))
''', tag="summary")

md(r"""
## References

Athalye, A., Carlini, N., & Wagner, D. (2018). Obfuscated gradients give a false sense of security: Circumventing
defenses to adversarial examples. In *Proceedings of the 35th International Conference on Machine Learning* (Vol. 80,
pp. 274–283). PMLR. https://proceedings.mlr.press/v80/athalye18a.html

Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing adversarial examples. *3rd International
Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1412.6572

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition.
*Proceedings of the IEEE, 86*(11), 2278–2324. https://doi.org/10.1109/5.726791

Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to
adversarial attacks. *6th International Conference on Learning Representations (ICLR 2018)*.
https://arxiv.org/abs/1706.06083

Papernot, N., McDaniel, P., Goodfellow, I., Jha, S., Celik, Z. B., & Swami, A. (2017). Practical black-box attacks
against machine learning. In *Proceedings of the 2017 ACM on Asia Conference on Computer and Communications Security*
(pp. 506–519). ACM. https://doi.org/10.1145/3052973.3053009

Papernot, N., McDaniel, P., Wu, X., Jha, S., & Swami, A. (2016). Distillation as a defense to adversarial perturbations
against deep neural networks. In *2016 IEEE Symposium on Security and Privacy* (pp. 582–597). IEEE.
https://doi.org/10.1109/SP.2016.41

Song, L., Shokri, R., & Mittal, P. (2019). Privacy risks of securing machine learning models against adversarial
examples. In *Proceedings of the 2019 ACM SIGSAC Conference on Computer and Communications Security* (pp. 241–257).
ACM. https://doi.org/10.1145/3319535.3354211

Tsipras, D., Santurkar, S., Engstrom, L., Turner, A., & Madry, A. (2019). Robustness may be at odds with accuracy. *7th
International Conference on Learning Representations (ICLR 2019)*. https://arxiv.org/abs/1805.12152

Wong, E., Rice, L., & Kolter, J. Z. (2020). Fast is better than free: Revisiting adversarial training. *8th
International Conference on Learning Representations (ICLR 2020)*. https://arxiv.org/abs/2001.03994
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nb.metadata["colab"] = {"provenance": []}
nbf.write(nb, OUT)
print("wrote", OUT)
