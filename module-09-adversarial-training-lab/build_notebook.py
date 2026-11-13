"""Build the Module 9 lab notebook (cells defined here; executed with nbconvert or in Colab).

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
# Adversarial Training Against FGSM Attacks on Fashion-MNIST

**AI for Cybersecurity, Module 9 Lab** · Ruthvik Nath Bandari · Northeastern University

This notebook trains a baseline convolutional neural network (CNN) on Fashion-MNIST, attacks it with the Fast Gradient
Sign Method (FGSM), and then defends it with adversarial training: every training batch mixes 50% clean images with 50%
FGSM images generated on the fly against the current model. Both models are then evaluated on clean and adversarial
test data across four attack strengths.

**Runtime:** Google Colab, *Runtime → Run all*. A GPU (*Runtime → Change runtime type → T4 GPU*) makes it faster, but
it also runs on CPU. The dataset loads through `tf.keras.datasets.fashion_mnist`, which serves the same Zalando Research
data as the Kaggle copy (https://www.kaggle.com/datasets/zalando-research/fashionmnist).

| Deliverable | Where |
|---|---|
| Baseline CNN, clean evaluation (accuracy and classification report) | Steps 1.1–1.3 |
| FGSM attack at ε = 0.1 on training data, and the baseline's accuracy drop on adversarial test data | Steps 1.4–1.5 |
| Adversarial training pipeline: FGSM on the fly, 50% clean + 50% adversarial per batch, 10 epochs | Steps 2.1–2.2 |
| Clean and adversarial accuracy tracked during training; baseline vs robust training curves | Step 2.3 |
| Both models on clean and adversarial test data, ε = 0.05, 0.1, 0.15 and 0.2 | Steps 3.1–3.2 |
| Comparison chart, adversarial examples with both models' predictions | Steps 3.3–3.4 |
| Robustness report: defense improvements and trade-offs | Step 3.5 |
""")

md(r"""
## Setup

Randomness is seeded with `SEED = 42`. GPU kernels are not bit-for-bit deterministic, so a re-run on a GPU can differ
in the last decimal places. Pixels are scaled to **[0, 1]**, so the attack budget ε is in pixel units: ε = 0.1 lets
each pixel move by up to 10% of its full range.
""")

code(r'''
import json
import platform
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import tensorflow as tf
from IPython.display import Markdown, display
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

SEED = 42
tf.keras.utils.set_random_seed(SEED)
T0 = time.time()

CFG = {
    "eps_train": 0.1,                    # FGSM budget used in Step 1 and for adversarial training
    "eps_grid": [0.05, 0.1, 0.15, 0.2],  # attack strengths for the Step 3 robustness test
    "epochs": 10,
    "batch_size": 128,
    "learning_rate": 1e-3,
    "n_val": 5000,
    "pgd_steps": 20,                     # PGD is used only as a check that the robustness is not gradient masking
}
gpus = tf.config.list_physical_devices("GPU")
VERSIONS = {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__,
            "scikit-learn": sklearn.__version__, "device": "GPU" if gpus else "CPU"}
print(json.dumps(VERSIONS, indent=1))
''')

md(r"""
## Step 1 · Baseline model training and attack generation

### 1.1 Loading and normalizing Fashion-MNIST

Fashion-MNIST (Xiao et al., 2017) has 70,000 28×28 grey-scale images of clothing in 10 classes: 60,000 for training and
10,000 for testing. Pixel values are divided by 255 to scale them to [0, 1], and a channel axis is added for the
convolution layers. The last 5,000 training images are held out as a validation set used to monitor training. The test
set is used only for the final evaluation.
""")

code(r'''
(x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def prep(x):
    return (x.astype("float32") / 255.0)[..., None]

x_train_full, x_test = prep(x_train_full), prep(x_test)
y_train_full, y_test = y_train_full.astype("int64"), y_test.astype("int64")
x_train, y_train = x_train_full[:-CFG["n_val"]], y_train_full[:-CFG["n_val"]]
x_val, y_val = x_train_full[-CFG["n_val"]:], y_train_full[-CFG["n_val"]:]

print(f"train {x_train.shape}  val {x_val.shape}  test {x_test.shape}")
print(f"pixel range [{x_train.min():.1f}, {x_train.max():.1f}]")
print("test images per class:", np.bincount(y_test).tolist())

fig, axes = plt.subplots(2, 10, figsize=(13, 3.2))
for c in range(10):
    for r in range(2):
        ax = axes[r, c]
        ax.imshow(x_train[np.where(y_train == c)[0][r], ..., 0], cmap="gray")
        ax.axis("off")
        if r == 0:
            ax.set_title(CLASSES[c], fontsize=9)
plt.suptitle("Two training images from each Fashion-MNIST class")
plt.tight_layout()
plt.show()
''')

md(r"""
### 1.2 Baseline CNN

The architecture is the one specified in the brief: Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Dense(128) → Dense(10).
Both convolutions use 3×3 kernels with ReLU, the pooling layers halve the resolution, and a Flatten layer joins the
convolutional and dense parts. The final Dense(10) layer outputs logits. The softmax is applied inside the loss
(`from_logits=True`) and when reading probabilities. The robust model in Step 2 is built by the same function.

The baseline is trained for 10 epochs with Adam. After every epoch a callback also measures its accuracy on FGSM
validation images (ε = 0.1), so its training curves can be compared with the robust model's in Step 2.3.
""")

code(r'''
LOSS = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)


def build_cnn(name):
    return tf.keras.Sequential([
        tf.keras.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10),
    ], name=name)


@tf.function
def fgsm(model, x, y, eps):
    """Fast Gradient Sign Method (Goodfellow et al., 2015): one signed-gradient step of size eps."""
    with tf.GradientTape() as tape:
        tape.watch(x)
        loss = LOSS(y, model(x, training=False))
    grad = tape.gradient(loss, x)
    return tf.clip_by_value(x + eps * tf.sign(grad), 0.0, 1.0)


def attack(model, x, y, eps, batch=1000):
    """FGSM on a whole array, in batches, against `model` itself (white-box)."""
    eps = tf.constant(eps, tf.float32)
    return np.concatenate([fgsm(model, tf.constant(x[i:i + batch]), tf.constant(y[i:i + batch]), eps).numpy()
                           for i in range(0, len(x), batch)])


def predict_proba(model, x):
    return tf.nn.softmax(model.predict(x, batch_size=1000, verbose=0)).numpy()


def accuracy(model, x, y):
    return float((predict_proba(model, x).argmax(1) == y).mean())


baseline = build_cnn("baseline_cnn")
baseline.summary()
''')

code(r'''
class AdversarialMonitor(tf.keras.callbacks.Callback):
    """After each epoch, record validation accuracy on FGSM images crafted against the current weights."""

    def on_epoch_end(self, epoch, logs=None):
        x_adv = attack(self.model, x_val, y_val, CFG["eps_train"])
        logs["val_adv_accuracy"] = accuracy(self.model, x_adv, y_val)
        print(f"  epoch {epoch + 1}: val clean acc {logs['val_accuracy']:.4f}, "
              f"val FGSM acc (ε = {CFG['eps_train']}) {logs['val_adv_accuracy']:.4f}")


tf.keras.utils.set_random_seed(SEED)
baseline = build_cnn("baseline_cnn")
baseline.compile(optimizer=tf.keras.optimizers.Adam(CFG["learning_rate"]), loss=LOSS, metrics=["accuracy"])
t = time.time()
hist = baseline.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=CFG["epochs"],
                    batch_size=CFG["batch_size"], callbacks=[AdversarialMonitor()], verbose=2)
BASE_TIME = time.time() - t
HIST = {"Baseline": {"loss": hist.history["loss"], "train clean acc": hist.history["accuracy"],
                     "val clean acc": hist.history["val_accuracy"], "val FGSM acc": hist.history["val_adv_accuracy"]}}
print(f"baseline training: {BASE_TIME:.0f}s ({BASE_TIME / CFG['epochs']:.1f}s per epoch)")
''')

md(r"""
### 1.3 Baseline performance on the clean test set

Accuracy, macro-averaged precision, recall and F1, mean confidence in the predicted class, and the per-class
classification report on all 10,000 test images.
""")

code(r'''
def metrics(model, x, y, x_clean=None):
    """Accuracy, macro P/R/F1, mean confidence, mean true-class probability and (for attacks) attack success rate."""
    p = predict_proba(model, x)
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    out = {"accuracy": float((pred == y).mean()), "precision": float(pr), "recall": float(rc), "F1": float(f1),
           "mean confidence": float(p.max(1).mean()), "mean true-class probability": float(p[np.arange(len(y)), y].mean())}
    if x_clean is not None:
        correct = predict_proba(model, x_clean).argmax(1) == y
        out["attack success rate"] = float((pred[correct] != y[correct]).mean())
    return out, pred


BASE_CLEAN, pred_clean = metrics(baseline, x_test, y_test)
print(pd.Series(BASE_CLEAN).round(4).to_string())
print()
print(classification_report(y_test, pred_clean, target_names=CLASSES, digits=4))
''')

md(r"""
### 1.4 FGSM attack at ε = 0.1 on the training data

FGSM (Goodfellow et al., 2015) moves every pixel by ε in the direction that increases the model's loss:

x′ = clip(x + ε · sign(∇ₓ L(f(x), y)), 0, 1)

It needs one gradient computation per image, which is why it is cheap enough to run inside every training step in
Step 2. Here it is applied to all 55,000 training images using the baseline's own gradients (a white-box attack).
""")

code(r'''
t = time.time()
x_train_adv = attack(baseline, x_train, y_train, CFG["eps_train"])
print(f"generated {len(x_train_adv):,} FGSM training images in {time.time() - t:.1f}s")
print(f"max |x' - x| = {np.abs(x_train_adv - x_train).max():.3f}   (ε = {CFG['eps_train']})")
TRAIN_ACC = {"clean": accuracy(baseline, x_train, y_train), "FGSM": accuracy(baseline, x_train_adv, y_train)}
print(f"baseline accuracy on training images: clean {TRAIN_ACC['clean']:.4f} -> FGSM {TRAIN_ACC['FGSM']:.4f}")
''')

md(r"""
### 1.5 Baseline vulnerability on adversarial test data

The same attack is applied to the 10,000 test images. **Attack success rate (ASR)** is the share of test images the
model classified correctly before the attack that it misclassifies afterwards.
""")

code(r'''
x_test_adv_base = attack(baseline, x_test, y_test, CFG["eps_train"])
BASE_ADV, pred_adv = metrics(baseline, x_test_adv_base, y_test, x_clean=x_test)
vuln = pd.DataFrame({"clean test": BASE_CLEAN, f"FGSM ε = {CFG['eps_train']}": BASE_ADV}).round(4)
vuln.loc["accuracy drop (points)"] = [None, round(100 * (BASE_CLEAN["accuracy"] - BASE_ADV["accuracy"]), 2)]
display(vuln)
print(classification_report(y_test, pred_adv, target_names=CLASSES, digits=4, zero_division=0))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, pred, title in ((axes[0], pred_clean, "clean test images"), (axes[1], pred_adv, f"FGSM test images (ε = {CFG['eps_train']})")):
    sns.heatmap(confusion_matrix(y_test, pred), ax=ax, cmap="Blues", cbar=False, annot=True, fmt="d",
                annot_kws={"size": 7}, xticklabels=CLASSES, yticklabels=CLASSES)
    ax.set_title(f"Baseline CNN on {title}")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
plt.tight_layout()
plt.show()

cm_adv = confusion_matrix(y_test, pred_adv)
np.fill_diagonal(cm_adv, 0)
FLIPS = [f"{CLASSES[i]} → {CLASSES[j]} ({cm_adv[i, j]})" for i, j in
         zip(*np.unravel_index(np.argsort(cm_adv, axis=None)[::-1][:4], cm_adv.shape))]
print("Most common misclassifications under FGSM:", "; ".join(FLIPS))
''', tag="fig_vulnerability")

md(r"""
## Step 2 · Adversarial training implementation

### 2.1 The adversarial training pipeline

For every batch of 128 training images the pipeline:
1. crafts FGSM examples (ε = 0.1) **on the fly** against the model's *current* weights, so the attacks keep up with
   the model as it learns;
2. builds a **mixed batch** of the 128 clean images and their 128 adversarial versions, so exactly 50% of each batch is
   clean and 50% adversarial;
3. takes one optimizer step on the mean loss of the mixed batch. This equals the objective of Goodfellow et al. (2015)
   with weight α = 0.5: 0.5 · L(x, y) + 0.5 · L(x′, y).

The brief's "50% clean and 50% adversarial per batch" is implemented by pairing each clean image with its own
adversarial version, so every update sees 128 clean and 128 FGSM images (256 in total). The alternative, replacing half of
a 128-image batch with adversarial images, would show each clean image's adversarial version only half the time; pairing
gives the exact α = 0.5 objective and keeps the clean and adversarial halves matched image for image.
The clean half keeps the model accurate on normal inputs; the adversarial half teaches it to resist perturbations.
The robust model uses the same architecture, optimizer, learning rate, batch size and 10 epochs as the baseline, and
starts from the same random initialization, so the only difference is the training data.
""")

code(r'''
def train_adversarially(model, epochs, eps):
    opt = tf.keras.optimizers.Adam(CFG["learning_rate"])
    eps_t = tf.constant(eps, tf.float32)

    @tf.function
    def train_step(xb, yb):
        x_adv = fgsm(model, xb, yb, eps_t)                      # 1. FGSM on the fly, current weights
        x_mix = tf.concat([xb, x_adv], axis=0)                  # 2. 50% clean + 50% adversarial
        y_mix = tf.concat([yb, yb], axis=0)
        with tf.GradientTape() as tape:
            logits = model(x_mix, training=True)
            loss = LOSS(y_mix, logits)                          # 3. mean loss over the mixed batch
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        hit = tf.cast(tf.argmax(logits, 1) == y_mix, tf.float32)
        n = tf.shape(xb)[0]
        return loss, tf.reduce_mean(hit[:n]), tf.reduce_mean(hit[n:]), tf.shape(x_mix)[0]

    hist = {k: [] for k in ("loss", "train clean acc", "train FGSM acc", "val clean acc", "val FGSM acc")}
    ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    for epoch in range(epochs):
        t = time.time()
        sums = np.zeros(3)
        n_batches, first_mix = 0, None
        for xb, yb in ds.shuffle(len(x_train), seed=SEED + epoch).batch(CFG["batch_size"]):
            loss, acc_clean, acc_adv, mix_size = train_step(xb, yb)
            sums += [float(loss), float(acc_clean), float(acc_adv)]
            n_batches += 1
            first_mix = first_mix or int(mix_size)
        x_val_adv = attack(model, x_val, y_val, eps)
        for k, v in zip(("loss", "train clean acc", "train FGSM acc"), sums / n_batches):
            hist[k].append(float(v))
        hist["val clean acc"].append(accuracy(model, x_val, y_val))
        hist["val FGSM acc"].append(accuracy(model, x_val_adv, y_val))
        print(f"  epoch {epoch + 1}/{epochs}: loss {hist['loss'][-1]:.4f} | train clean {hist['train clean acc'][-1]:.4f}, "
              f"train FGSM {hist['train FGSM acc'][-1]:.4f} | val clean {hist['val clean acc'][-1]:.4f}, "
              f"val FGSM {hist['val FGSM acc'][-1]:.4f} | mixed batch {first_mix // 2} clean + {first_mix // 2} FGSM "
              f"({time.time() - t:.0f}s)")
    return hist
''')

md(r"""
### 2.2 Training the robust model for 10 epochs

Each line reports the mean loss over the epoch, the accuracy on the clean and adversarial halves of the training
batches, and the clean and FGSM accuracy on the 5,000 validation images (FGSM crafted against the current weights).
""")

code(r'''
tf.keras.utils.set_random_seed(SEED)
robust = build_cnn("robust_cnn")                     # same architecture and same initial weights as the baseline
t = time.time()
HIST["Adversarially trained"] = train_adversarially(robust, CFG["epochs"], CFG["eps_train"])
ROBUST_TIME = time.time() - t
print(f"adversarial training: {ROBUST_TIME:.0f}s ({ROBUST_TIME / CFG['epochs']:.1f}s per epoch), "
      f"{ROBUST_TIME / BASE_TIME:.1f}× the baseline's training time")
''')

md(r"""
### 2.3 Training curves: baseline versus adversarially trained

Both models' clean and FGSM validation accuracy after every epoch. The baseline's FGSM accuracy comes from the
callback in Step 1.2, so both curves are measured the same way.
""")

code(r'''
ep = np.arange(1, CFG["epochs"] + 1)
fig, axes = plt.subplots(3, 1, figsize=(7.5, 10), sharex=True)
style = {"Baseline": ("tab:blue", "--"), "Adversarially trained": ("tab:red", "-")}
for name, h in HIST.items():
    c, ls = style[name]
    axes[0].plot(ep, h["val clean acc"], ls, color=c, marker="o", label=name)
    axes[1].plot(ep, h["val FGSM acc"], ls, color=c, marker="o", label=name)
    axes[2].plot(ep, h["loss"], ls, color=c, marker="o", label=name)
axes[0].set_ylabel("clean val accuracy")
axes[1].set_ylabel(f"FGSM val accuracy (ε = {CFG['eps_train']})")
axes[2].set_ylabel("training loss")
axes[2].set_xlabel("epoch")
axes[1].set_ylim(0, 1)
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend()
axes[2].text(0.02, 0.04, "robust model's loss is over mixed clean + adversarial batches", transform=axes[2].transAxes,
             fontsize=8, color="0.35")
plt.suptitle("Validation accuracy and training loss per epoch")
plt.tight_layout()
plt.show()
display(pd.DataFrame({f"{n}: {k}": v for n, h in HIST.items() for k, v in h.items()
                      if k in ("val clean acc", "val FGSM acc")}, index=ep).round(4))
''', tag="fig_curves")

md(r"""
### 2.4 Saving the models and training histories

Both models are saved in Keras format with their per-epoch training histories, so they can be reloaded without
retraining. In Colab these files live in the session's temporary storage; download them from the *Files* panel to keep
them.
""")

code(r'''
import pathlib

MODELS = pathlib.Path("models")
MODELS.mkdir(exist_ok=True)
baseline.save(MODELS / "baseline_cnn.keras")
robust.save(MODELS / "robust_cnn.keras")
(MODELS / "training_history.json").write_text(json.dumps(HIST, indent=1))
print(sorted(p.name for p in MODELS.iterdir()))
''')

md(r"""
## Step 3 · Defense evaluation and robustness analysis

### 3.1 Both models on clean and adversarial test data

All 10,000 test images. The FGSM examples for each model are crafted against **that model's own** weights, so the
robust model faces a fresh white-box attack, not the baseline's examples.
""")

code(r'''
MODELS_ = {"Baseline": baseline, "Adversarially trained": robust}
rows = {}
for name, m in MODELS_.items():
    rows[(name, "clean")], _ = metrics(m, x_test, y_test)
    rows[(name, f"FGSM ε = {CFG['eps_train']}")], _ = metrics(m, attack(m, x_test, y_test, CFG["eps_train"]), y_test, x_clean=x_test)
EVAL = pd.DataFrame(rows).T
display(EVAL.round(4))

x_test_adv_rob = attack(robust, x_test, y_test, CFG["eps_train"])
pred_rob_adv = predict_proba(robust, x_test_adv_rob).argmax(1)
pred_base_adv = predict_proba(baseline, x_test_adv_base).argmax(1)
PER_CLASS = pd.DataFrame({
    "baseline clean": [(pred_clean[y_test == c] == c).mean() for c in range(10)],
    "baseline FGSM": [(pred_base_adv[y_test == c] == c).mean() for c in range(10)],
    "robust clean": [(predict_proba(robust, x_test[y_test == c]).argmax(1) == c).mean() for c in range(10)],
    "robust FGSM": [(pred_rob_adv[y_test == c] == c).mean() for c in range(10)],
}, index=CLASSES)
print(f"Per-class accuracy, clean and under FGSM ε = {CFG['eps_train']}:")
display(PER_CLASS.round(3))
pred_rob_clean = predict_proba(robust, x_test).argmax(1)
print("Adversarially trained model, clean test images:")
print(classification_report(y_test, pred_rob_clean, target_names=CLASSES, digits=4, zero_division=0))
print(f"Adversarially trained model, FGSM test images (ε = {CFG['eps_train']}, crafted against the robust model):")
print(classification_report(y_test, pred_rob_adv, target_names=CLASSES, digits=4, zero_division=0))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, pred, title in ((axes[0], pred_rob_clean, "clean test images"),
                        (axes[1], pred_rob_adv, f"FGSM test images (ε = {CFG['eps_train']})")):
    sns.heatmap(confusion_matrix(y_test, pred), ax=ax, cmap="Reds", cbar=False, annot=True, fmt="d",
                annot_kws={"size": 7}, xticklabels=CLASSES, yticklabels=CLASSES)
    ax.set_title(f"Adversarially trained CNN on {title}")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
plt.tight_layout()
plt.show()
''')

md(r"""
### 3.2 Robustness across attack strengths

FGSM at ε = 0.05, 0.1, 0.15 and 0.2 against each model. The robust model was trained only at ε = 0.1, so the larger
budgets test how far its protection extends.

**Robustness check.** A model trained on FGSM can sometimes resist FGSM only because its loss surface becomes too bumpy
for a single gradient step to follow (gradient masking; Tramèr et al., 2018), and not because it is truly robust. As a
check, each model is also attacked with projected gradient descent (PGD; Madry et al., 2018), which takes 20 smaller
steps from a random start inside the same ε budget. Two results would point to gradient masking: accuracy that is
*higher* against a stronger FGSM attack than against a weaker one, and a large gap between FGSM and PGD accuracy at the
same ε. The share of the robustness that survives PGD is the part that is real.
""")

code(r'''
@tf.function
def pgd_batch(model, x, y, eps, steps):
    alpha = 2.5 * eps / tf.cast(steps, tf.float32)
    x_adv = tf.clip_by_value(x + tf.random.uniform(tf.shape(x), -eps, eps, seed=SEED), 0.0, 1.0)
    for _ in tf.range(steps):
        with tf.GradientTape() as tape:
            tape.watch(x_adv)
            loss = LOSS(y, model(x_adv, training=False))
        x_adv = x_adv + alpha * tf.sign(tape.gradient(loss, x_adv))
        x_adv = tf.clip_by_value(tf.clip_by_value(x_adv, x - eps, x + eps), 0.0, 1.0)
    return x_adv


def pgd(model, x, y, eps, batch=1000):
    return np.concatenate([pgd_batch(model, tf.constant(x[i:i + batch]), tf.constant(y[i:i + batch]),
                                     tf.constant(eps, tf.float32), tf.constant(CFG["pgd_steps"]) ).numpy()
                           for i in range(0, len(x), batch)])


records = []
for name, m in MODELS_.items():
    clean, _ = metrics(m, x_test, y_test)
    records.append({"model": name, "attack": "Clean", "eps": 0.0, **clean, "attack success rate": 0.0})
    for eps in CFG["eps_grid"]:
        for att, fn in (("FGSM", attack), ("PGD", pgd)):
            r, _ = metrics(m, fn(m, x_test, y_test, eps), y_test, x_clean=x_test)
            records.append({"model": name, "attack": att, "eps": eps, **r})
SWEEP = pd.DataFrame(records)
display(SWEEP.pivot_table(index=["attack", "eps"], columns="model", values=["accuracy", "F1", "attack success rate"],
                          sort=False).round(4))
''')

md(r"""
### 3.3 Performance comparison: baseline versus robust model

Top: accuracy at every attack strength (solid FGSM, dotted PGD). Bottom: clean accuracy next to FGSM accuracy at each
ε, side by side for the two models.
""")

code(r'''
fig, axes = plt.subplots(2, 1, figsize=(7.5, 9.5))
grid = [0.0] + CFG["eps_grid"]
for name, (c, _) in style.items():
    s = SWEEP[SWEEP.model == name]
    clean = s[s.attack == "Clean"].accuracy.iloc[0]
    for att, ls in (("FGSM", "-"), ("PGD", ":")):
        axes[0].plot(grid, [clean] + s[s.attack == att].accuracy.tolist(), ls, color=c, marker="o", label=f"{name}, {att}")
axes[0].set_xlabel("ε (maximum change per pixel)")
axes[0].set_ylabel("test accuracy")
axes[0].set_xticks(grid)
axes[0].set_ylim(0, 1)
axes[0].axvline(CFG["eps_train"], color="0.6", lw=1)
axes[0].text(CFG["eps_train"] + 0.003, 0.03, "training ε", color="0.4", fontsize=8)
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)
axes[0].set_title("Accuracy as the attack strength grows")

labels = ["clean"] + [f"FGSM\nε = {e}" for e in CFG["eps_grid"]]
w = 0.38
for k, (name, (c, _)) in enumerate(style.items()):
    s = SWEEP[(SWEEP.model == name) & (SWEEP.attack != "PGD")].accuracy.to_numpy()
    bars = axes[1].bar(np.arange(len(labels)) + (k - 0.5) * w, s, w, color=c, alpha=0.85, label=name)
    axes[1].bar_label(bars, labels=[f"{100 * v:.0f}" for v in s], fontsize=8, padding=2)
axes[1].set_xticks(np.arange(len(labels)), labels)
axes[1].set_ylabel("test accuracy")
axes[1].set_ylim(0, 1.08)
axes[1].legend(fontsize=8, loc="upper right")
axes[1].set_title("Clean versus adversarial accuracy (bar labels in %)")
plt.tight_layout()
plt.show()
''', tag="fig_robustness")

md(r"""
### 3.4 Visualizing adversarial examples and both models' predictions

Each row is one test image. Column 1 is the original with both models' predictions. Column 2 is the FGSM image
crafted against the baseline (ε = 0.1) with the baseline's prediction; column 3 is the FGSM image crafted against the
robust model with the robust model's prediction. Green titles are correct and red ones wrong. The four images, from
four different classes, are ones that both models classify correctly when clean, that fool the baseline, and that the
robust model still classifies correctly under its own attack, which is the case the defense is meant to fix. The line
printed below the figure shows how often that case occurs.
""")

code(r'''
p_base_clean = predict_proba(baseline, x_test)
p_rob_clean = predict_proba(robust, x_test)
p_base_adv = predict_proba(baseline, x_test_adv_base)
p_rob_adv = predict_proba(robust, x_test_adv_rob)
fooled_base = (p_base_clean.argmax(1) == y_test) & (p_rob_clean.argmax(1) == y_test) & (p_base_adv.argmax(1) != y_test)
ok = fooled_base & (p_rob_adv.argmax(1) == y_test)
rng = np.random.default_rng(SEED)
idx = []
for c in rng.permutation(10):                      # one image per class, from different classes
    cand = np.where(ok & (y_test == c))[0]
    if len(cand):
        idx.append(int(rng.choice(cand)))
    if len(idx) == 4:
        break

fig, axes = plt.subplots(len(idx), 3, figsize=(8, 2.75 * len(idx)), squeeze=False)
col_titles = ["original", "FGSM vs baseline", "FGSM vs robust"]
for j, i in enumerate(idx):
    panels = [(x_test[i], f"true: {CLASSES[y_test[i]]}\nB: {CLASSES[p_base_clean[i].argmax()]} {p_base_clean[i].max():.0%}\n"
                          f"R: {CLASSES[p_rob_clean[i].argmax()]} {p_rob_clean[i].max():.0%}", "black"),
              (x_test_adv_base[i], f"baseline: {CLASSES[p_base_adv[i].argmax()]}\n{p_base_adv[i].max():.0%}",
               "green" if p_base_adv[i].argmax() == y_test[i] else "red"),
              (x_test_adv_rob[i], f"robust: {CLASSES[p_rob_adv[i].argmax()]}\n{p_rob_adv[i].max():.0%}",
               "green" if p_rob_adv[i].argmax() == y_test[i] else "red")]
    for r, (img, title, col) in enumerate(panels):
        ax = axes[j, r]
        ax.imshow(img[..., 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11, color=col)
        ax.set_xticks([])
        ax.set_yticks([])
        if j == 0:
            ax.set_xlabel(col_titles[r], fontsize=11, labelpad=6)
            ax.xaxis.set_label_position("top")
plt.suptitle(f"FGSM images (ε = {CFG['eps_train']}); B = baseline, R = robust; confidence in %", fontsize=12)
plt.tight_layout()
plt.show()
SAVED = {"fooled_baseline": int(fooled_base.sum()), "robust_still_correct": int(ok.sum())}
print(f"Of {SAVED['fooled_baseline']:,} test images that both models classify correctly and FGSM turns against the baseline, "
      f"the robust model still classifies {SAVED['robust_still_correct']:,} ({SAVED['robust_still_correct'] / SAVED['fooled_baseline']:.1%}) "
      "correctly under its own FGSM attack.")
''', tag="fig_examples")

md(r"""
### 3.5 Robustness report

The text below is generated from the results above, so it always matches this run.
""")

code(r'''
def g(model, attack_, eps, key="accuracy"):
    s = SWEEP[(SWEEP.model == model) & (SWEEP.attack == attack_) & (np.isclose(SWEEP.eps, eps))]
    return float(s[key].iloc[0])


B, R = "Baseline", "Adversarially trained"
e0 = CFG["eps_train"]
clean_b, clean_r = g(B, "Clean", 0), g(R, "Clean", 0)
gain = {e: g(R, "FGSM", e) - g(B, "FGSM", e) for e in CFG["eps_grid"]}
pgd_gain = {e: g(R, "PGD", e) - g(B, "PGD", e) for e in CFG["eps_grid"]}
EG = CFG["eps_grid"]
non_mono = [(a, b) for i, a in enumerate(EG) for b in EG[i + 1:] if g(R, "FGSM", b) > g(R, "FGSM", a) + 0.01]
fgsm_pgd_gap = g(R, "FGSM", e0) - g(R, "PGD", e0)
leak = [c for c in CLASSES if PER_CLASS.loc[c, "robust FGSM"] > PER_CLASS.loc[c, "robust clean"] + 0.005]
masking = bool(non_mono) or fgsm_pgd_gap > 0.3
best_r = max(CFG["eps_grid"], key=lambda e: gain[e])
worst_class = PER_CLASS["robust FGSM"].idxmin()
trade = clean_b - clean_r
cost = ROBUST_TIME / BASE_TIME

report = f"""
**Baseline vulnerability.** The baseline CNN reached {clean_b:.1%} clean test accuracy (macro-F1 {BASE_CLEAN['F1']:.3f}).
FGSM at ε = {e0} cut it to {g(B, 'FGSM', e0):.1%}, a drop of {100 * (clean_b - g(B, 'FGSM', e0)):.1f} points, and fooled
{g(B, 'FGSM', e0, 'attack success rate'):.1%} of the images it had classified correctly. Its mean confidence on the
adversarial images was still {BASE_ADV['mean confidence']:.1%}, so the wrong answers looked trustworthy. The most common
flips were {FLIPS[0]} and {FLIPS[1]}, which are visually similar classes.

**Defense improvement.** Adversarial training with 50% clean and 50% on-the-fly FGSM images raised FGSM accuracy at the
training budget ε = {e0} from {g(B, 'FGSM', e0):.1%} to {g(R, 'FGSM', e0):.1%}
(+{100 * gain[e0]:.1f} points). Across the grid, FGSM accuracy rose by
{", ".join(f"{100 * gain[e]:+.1f} points at ε = {e}" for e in CFG['eps_grid'])}. The largest gain was at ε = {best_r}.
At ε = {CFG['eps_grid'][-1]}, twice the training budget, the robust model still kept {g(R, 'FGSM', CFG['eps_grid'][-1]):.1%}
against {g(B, 'FGSM', CFG['eps_grid'][-1]):.1%} for the baseline.

**Robustness check.** Under the stronger 20-step PGD attack, the robust model kept
{", ".join(f"{g(R, 'PGD', e):.1%} at ε = {e}" for e in EG)}, against
{", ".join(f"{g(B, 'PGD', e):.1%}" for e in EG)} for the baseline{", so it is more robust than the baseline at every ε, but far less than FGSM suggests" if all(g(R, 'PGD', e) >= g(B, 'PGD', e) for e in EG) else ", so under PGD it is not consistently more robust than the baseline"}.
{(f"Part of the FGSM gain is gradient masking. The robust model was more accurate against FGSM at ε = {non_mono[0][1]} ({g(R, 'FGSM', non_mono[0][1]):.1%}) than at the weaker ε = {non_mono[0][0]} ({g(R, 'FGSM', non_mono[0][0]):.1%}), which a truly robust model would not be, and " if non_mono else "The robust model's FGSM accuracy fell steadily as ε grew, but ") + f"PGD at the training budget ε = {e0} lowered its accuracy from {g(R, 'FGSM', e0):.1%} to {g(R, 'PGD', e0):.1%}. " + ("This is the known weakness of training on single-step attacks: the model learns to bend its loss surface near the data so that one linear FGSM step stops working, while iterative attacks still succeed (Tramèr et al., 2018). FGSM training without a random start is prone to this sudden loss of robustness, called catastrophic overfitting (Wong et al., 2020)." if masking else "FGSM therefore overstates the protection against a determined attacker.")}
{(f"For {' and '.join(leak) if len(leak) < 3 else ', '.join(leak[:-1]) + ' and ' + leak[-1]}, the robust model was even more accurate on FGSM images than on clean ones, a sign of label leaking: FGSM built from the true label can carry information about that label (Kurakin et al., 2017)." if leak else "")}

**Trade-offs.** Clean accuracy {"fell" if trade > 0 else "changed"} from {clean_b:.1%} to {clean_r:.1%}
({"a drop of " if trade > 0 else "a gain of "}{abs(100 * trade):.1f} points). {"That cost is small here" if trade < 0.02 else "That is the usual price of adversarial training"}; robustness and clean accuracy can pull against each other (Tsipras et al., 2019). {(f"Training took {cost:.1f}× as long as the baseline ({ROBUST_TIME / CFG['epochs']:.1f}s versus {BASE_TIME / CFG['epochs']:.1f}s per epoch), because each step computes an extra gradient for the attack and trains on a double-size batch." if cost >= 1.1 else f"Total training time was about the same as the baseline's ({ROBUST_TIME / CFG['epochs']:.1f}s versus {BASE_TIME / CFG['epochs']:.1f}s per epoch, {cost:.1f}×). Both totals include one-off compilation in the first epoch, which hides the extra work of each adversarial step: an extra gradient for the attack and a double-size batch.")} The weakest class for the robust model
under attack was {worst_class} ({PER_CLASS.loc[worst_class, 'robust FGSM']:.1%}).

**Recommendations.** FGSM adversarial training is a cheap and effective defense against FGSM-level attackers, but
it should not be trusted against stronger ones. Where the threat model includes iterative attacks, train with PGD
(Madry et al., 2018) or with FGSM from a random start (Wong et al., 2020) at the budget the threat model calls for; always evaluate with an iterative attack and not only
the training attack; report robust accuracy next to clean accuracy; and do not treat a confident prediction as a safe one.
"""
display(Markdown(report))
''', tag="assessment")

md(r"""
### Machine-readable summary

The cell below prints every result above as JSON. The PDF report is generated from this output, so its numbers match
this run exactly.
""")

code(r'''
summary = {
    "versions": VERSIONS,
    "config": CFG,
    "n_train": int(len(x_train)), "n_val": int(len(x_val)), "n_test": int(len(x_test)),
    "params": int(baseline.count_params()),
    "baseline_clean": {k: round(v, 6) for k, v in BASE_CLEAN.items()},
    "baseline_fgsm_test": {k: round(v, 6) for k, v in BASE_ADV.items()},
    "train_acc_baseline": {k: round(v, 6) for k, v in TRAIN_ACC.items()},
    "flips": FLIPS,
    "eval": {f"{a} / {b}": {k: round(float(v), 6) for k, v in r.items()} for (a, b), r in EVAL.iterrows()},
    "sweep": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in SWEEP.to_dict("records")],
    "history": {n: {k: [round(x, 6) for x in v] for k, v in h.items()} for n, h in HIST.items()},
    "per_class": {c: {k: round(float(v), 6) for k, v in r.items()} for c, r in PER_CLASS.iterrows()},
    "time_s": {"baseline": round(BASE_TIME, 1), "adversarial": round(ROBUST_TIME, 1)},
    "gradient_masking_warning": bool(masking),
    "fgsm_pgd_gap": round(fgsm_pgd_gap, 6),
    "non_monotonic_fgsm": non_mono,
    "label_leak_classes": leak,
    "examples_saved": SAVED,
    "runtime_min": round((time.time() - T0) / 60, 1),
}
print(json.dumps(summary, indent=1, ensure_ascii=False))
''', tag="summary")

md(r"""
## References

Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing adversarial examples. *3rd International
Conference on Learning Representations*. https://arxiv.org/abs/1412.6572

Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to
adversarial attacks. *6th International Conference on Learning Representations*. https://arxiv.org/abs/1706.06083

Tramèr, F., Kurakin, A., Papernot, N., Goodfellow, I., Boneh, D., & McDaniel, P. (2018). Ensemble adversarial training:
Attacks and defenses. *6th International Conference on Learning Representations*. https://arxiv.org/abs/1705.07204

Kurakin, A., Goodfellow, I., & Bengio, S. (2017). Adversarial machine learning at scale. *5th International Conference
on Learning Representations*. https://arxiv.org/abs/1611.01236

Tsipras, D., Santurkar, S., Engstrom, L., Turner, A., & Madry, A. (2019). Robustness may be at odds with accuracy.
*7th International Conference on Learning Representations*. https://arxiv.org/abs/1805.12152

Wong, E., Rice, L., & Kolter, J. Z. (2020). Fast is better than free: Revisiting adversarial training. *8th International
Conference on Learning Representations*. https://arxiv.org/abs/2001.03994

Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: A novel image dataset for benchmarking machine learning
algorithms* (arXiv:1708.07747). arXiv. https://arxiv.org/abs/1708.07747
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nb.metadata["accelerator"] = "GPU"
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
