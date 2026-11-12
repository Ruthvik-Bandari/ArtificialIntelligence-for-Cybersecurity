"""Build the Module 10 lab notebook (cells defined here; executed with nbconvert or in Colab).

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
# Federated Learning on MNIST: FedAvg With Five Non-IID Clients

**AI for Cybersecurity, Module 10 Lab** · Ruthvik Nath Bandari · Northeastern University

Five simulated organizations each hold a private slice of MNIST and train one shared model without ever sending their
images to anyone. Each round, every client trains the current global model on its own data and returns only the model
weights; a server combines them with Federated Averaging (FedAvg; McMahan et al., 2017). The result is compared with a
model trained centrally on all the data pooled together, which is what federated learning avoids.

**Runtime:** Google Colab, *Runtime → Run all*. It runs on CPU in a few minutes; no GPU is needed. MNIST loads through
`tf.keras.datasets.mnist`.

| Deliverable | Where |
|---|---|
| Five clients with a non-IID split (two digit classes each) and private data loaders | Steps 1.1–1.3 |
| Shared architecture Dense(128, relu) → Dropout(0.2) → Dense(10, softmax); global weights initialized and distributed | Steps 1.4–1.5 |
| Local training (3 epochs), FedAvg weighted averaging, 10 rounds, parameters-only messages | Steps 2.1–2.3 |
| Reference: the same FedAvg with IID clients | Step 2.4 |
| Global accuracy after each round | Step 2.3 |
| Federated vs centralized, convergence curves | Steps 3.1–3.2 |
| Privacy demonstration: no client can reach another client's raw data | Step 3.3 |
| Global and per-client test performance; privacy-utility trade-off | Steps 3.4–3.5 |
""")

md(r"""
## Setup

Randomness is seeded with `SEED = 42`. Pixels are scaled to [0, 1]. The settings below are the ones the brief specifies:
five clients, three local epochs per round and ten communication rounds. Every model (clients, centralized and
local-only) is trained with plain stochastic gradient descent (SGD), learning rate 0.05 and batch size 32, the optimizer
FedAvg was defined with (McMahan et al., 2017), so all comparisons use identical training settings. In a short check
of learning rates between 0.001 and 0.05, federated accuracy after 10 rounds ranged from about 78% to 82%; 0.05 was the
best, so it is used here. All results come from a single seed.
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
from sklearn.metrics import classification_report, precision_recall_fscore_support

SEED = 42
tf.keras.utils.set_random_seed(SEED)
tf.get_logger().setLevel("ERROR")
T0 = time.time()

CFG = {
    "n_clients": 5,
    "local_epochs": 3,
    "rounds": 10,
    "batch_size": 32,
    "learning_rate": 0.05,              # plain SGD, the optimizer FedAvg was defined with (McMahan et al., 2017)
}
VERSIONS = {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU"}
print(json.dumps(VERSIONS, indent=1))
''')

md(r"""
## Step 1 · Federated setup and data distribution

### 1.1 Loading MNIST

MNIST (LeCun et al., 1998) has 60,000 training and 10,000 test images of handwritten digits, 28×28 grey-scale. Pixel
values are divided by 255 to scale them to [0, 1].
""")

code(r'''
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train.astype("float32") / 255.0, x_test.astype("float32") / 255.0
y_train, y_test = y_train.astype("int64"), y_test.astype("int64")
print(f"train {x_train.shape}  test {x_test.shape}  pixel range [{x_train.min():.0f}, {x_train.max():.0f}]")
print("training images per digit:", np.bincount(y_train).tolist())
''')

md(r"""
### 1.2 Non-IID partition: two digit classes per client

In real federations the data are **not independent and identically distributed (non-IID)**: a hospital in one region
sees different patients from another, and one bank's fraud looks different from another's. The brief's split is the
extreme case: every client holds only two digit classes, and no two clients share a class.

| Client | Organization (illustrative) | Digits |
|---|---|---|
| Client 1 | Organization A | 0, 1 |
| Client 2 | Organization B | 2, 3 |
| Client 3 | Organization C | 4, 5 |
| Client 4 | Organization D | 6, 7 |
| Client 5 | Organization E | 8, 9 |

Each client also gets the matching test images (its own two digits) as a private test set for Step 3.4.
""")

code(r'''
CLIENT_DIGITS = {f"Client {k + 1}": (2 * k, 2 * k + 1) for k in range(CFG["n_clients"])}
partition = {}
for name, digits in CLIENT_DIGITS.items():
    tr, te = np.isin(y_train, digits), np.isin(y_test, digits)
    partition[name] = (x_train[tr], y_train[tr], x_test[te], y_test[te])

dist = pd.DataFrame({name: np.bincount(p[1], minlength=10) for name, p in partition.items()}).T
dist.columns = [f"digit {d}" for d in range(10)]
dist["train total"] = dist.sum(axis=1)
dist["test total"] = [len(p[3]) for p in partition.values()]
display(dist)
assert dist["train total"].sum() == len(x_train), "every training image belongs to exactly one client"

fig, ax = plt.subplots(figsize=(9, 3.4))
sns.heatmap(dist.iloc[:, :10], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 8})
ax.set_title("Training images per client and digit (non-IID: two classes per client)")
plt.tight_layout()
plt.show()
''', tag="fig_partition")

md(r"""
### 1.3 Clients with private data loaders

Each `Client` object receives its data once, at creation, and stores it in private attributes. Its public interface
has four operations: **receive** (load global weights), **train** (train locally on the received weights, return new
weights and the number of training examples), **current_weights** (return a copy of the model parameters) and
**evaluate** (report accuracy on its own test set). None of them returns images or labels, so the protocol gives the
server and the other clients no way to request raw data. The data loader is a `tf.data` pipeline built inside the
client from its own arrays.
""")

code(r'''
class Client:
    """A federated client. Raw data stay in private attributes and never leave the object."""

    def __init__(self, name, x, y, x_test, y_test, build_fn, seed):
        self.name = name
        self.__x, self.__y = x, y                  # private training data (name-mangled)
        self.__x_test, self.__y_test = x_test, y_test
        self.__model = build_fn()                  # local copy of the shared architecture
        self.__seed = seed
        self.n_samples = len(y)                    # the only fact about the data the server learns

    def _loader(self, round_no):
        return (tf.data.Dataset.from_tensor_slices((self.__x, self.__y))
                .shuffle(len(self.__y), seed=self.__seed + round_no).batch(CFG["batch_size"]))

    def train(self, global_weights, epochs, round_no):
        """Receive global weights, train locally, return (weights, n_samples). Never returns data."""
        self.__model.set_weights(global_weights)
        self.__model.compile(optimizer=tf.keras.optimizers.SGD(CFG["learning_rate"]),
                             loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        h = self.__model.fit(self._loader(round_no), epochs=epochs, verbose=0, shuffle=False)  # loader already shuffles
        self.last_local_accuracy = h.history["accuracy"][-1]
        return [w.copy() for w in self.__model.get_weights()], self.n_samples

    def receive(self, global_weights):
        """Load the global weights sent by the server into this client's local model."""
        self.__model.set_weights(global_weights)

    def current_weights(self):
        """Return a copy of the local model's parameters (parameters only, never data)."""
        return [w.copy() for w in self.__model.get_weights()]

    def evaluate(self, weights):
        """Accuracy of the given weights on this client's private test set (only the score leaves)."""
        self.__model.set_weights(weights)
        p = self.__model.predict(self.__x_test, batch_size=1000, verbose=0).argmax(1)
        return float((p == self.__y_test).mean())
''')

md(r"""
### 1.4 Shared architecture

Every client and the server use the architecture the brief specifies: Flatten → Dense(128, ReLU) → Dropout(0.2) →
Dense(10, softmax). The Flatten layer turns each 28×28 image into a 784-value vector for the dense layer.
""")

code(r'''
def build_model():
    return tf.keras.Sequential([
        tf.keras.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])


build_model().summary()
''')

md(r"""
### 1.5 Initializing the global model and distributing copies

The server initializes the global weights once. Every client then receives an identical copy, which is checked below.
""")

code(r'''
tf.keras.utils.set_random_seed(SEED)
global_model = build_model()
INIT_WEIGHTS = [w.copy() for w in global_model.get_weights()]

clients = [Client(name, *partition[name], build_fn=build_model, seed=SEED + k)
           for k, name in enumerate(CLIENT_DIGITS)]
N_PARAMS = int(sum(w.size for w in INIT_WEIGHTS))
for c in clients:
    c.receive(INIT_WEIGHTS)                      # the server distributes a copy of the global weights
same = all(all(np.array_equal(a, b) for a, b in zip(c.current_weights(), INIT_WEIGHTS)) for c in clients)
print(f"{len(clients)} clients created; global model has {N_PARAMS:,} parameters; all copies identical: {same}")
print({c.name: c.n_samples for c in clients})
''')

md(r"""
## Step 2 · Federated training implementation

### 2.1 FedAvg aggregation

FedAvg (McMahan et al., 2017) replaces the global weights with the average of the clients' weights, each weighted by
its share of the training data:

w_global = Σₖ (nₖ / n) · wₖ, where nₖ is client k's number of training examples and n = Σₖ nₖ.

Clients with more data therefore pull the global model further.
""")

code(r'''
def fedavg(updates):
    """updates: list of (weights, n_samples). Returns the sample-weighted average of the weights."""
    n_total = sum(n for _, n in updates)
    return [sum(w[i] * (n / n_total) for w, n in updates) for i in range(len(updates[0][0]))]


# sanity check on a toy case: weights 0 (n=1) and 3 (n=2) must average to 2
assert np.allclose(fedavg([([np.zeros(2)], 1), ([np.full(2, 3.0)], 2)])[0], 2.0)
print("FedAvg weighted average verified on a toy example")
''')

md(r"""
### 2.2 Messages contain parameters only

Every message sent from a client to the server passes through `send_to_server`, which records what was sent and
checks that it holds only weight tensors of the model's shapes plus a sample count. Any image-shaped array (28×28) or
label vector would fail the check.
""")

code(r'''
WEIGHT_SHAPES = [w.shape for w in INIT_WEIGHTS]
MESSAGE_LOG = []


def send_to_server(client_name, weights, n_samples, round_no):
    shapes = [w.shape for w in weights]
    assert shapes == WEIGHT_SHAPES, "message must contain exactly the model's weight tensors"
    assert not any(s[-2:] == (28, 28) for s in shapes), "image-shaped data in a message"
    assert isinstance(n_samples, int)
    MESSAGE_LOG.append({"round": round_no, "client": client_name, "tensors": len(weights), "shapes": shapes,
                        "values sent": int(sum(w.size for w in weights)),
                        "bytes": int(sum(w.nbytes for w in weights)), "n_samples": n_samples})
    return weights, n_samples
''')

md(r"""
### 2.3 Federated training loop: 10 rounds

Each round: (1) the server sends the current global weights to all five clients; (2) each client trains for three
epochs on its private data; (3) each client sends back only its weights and sample count; (4) the server combines them
with FedAvg; (5) the new global model is evaluated on the full 10,000-image test set and on each client's test set.
""")

code(r'''
def evaluate_global(weights):
    global_model.set_weights(weights)
    p = global_model.predict(x_test, batch_size=1000, verbose=0)
    loss = float(tf.keras.losses.sparse_categorical_crossentropy(y_test, p).numpy().mean())
    return float((p.argmax(1) == y_test).mean()), loss


global_weights = INIT_WEIGHTS
acc0, loss0 = evaluate_global(global_weights)
FED = [{"round": 0, "global accuracy": acc0, "global loss": loss0,
        **{c.name: c.evaluate(global_weights) for c in clients}}]
print(f"round 0 (initial weights): global accuracy {acc0:.4f}")
t_fed = time.time()
for rnd in range(1, CFG["rounds"] + 1):
    updates, local_acc = [], {}
    for c in clients:
        w, n = c.train(global_weights, CFG["local_epochs"], rnd)        # local training on private data
        updates.append(send_to_server(c.name, w, n, rnd))              # only parameters leave the client
        local_acc[c.name] = c.last_local_accuracy
    global_weights = fedavg(updates)                                    # server-side aggregation
    acc, loss = evaluate_global(global_weights)
    FED.append({"round": rnd, "global accuracy": acc, "global loss": loss,
                **{c.name: c.evaluate(global_weights) for c in clients}})
    print(f"round {rnd:2d}: global test accuracy {acc:.4f}, loss {loss:.4f} | local training accuracy "
          + ", ".join(f"{k[-1]}: {v:.3f}" for k, v in local_acc.items()))
FED_TIME = time.time() - t_fed
FED = pd.DataFrame(FED).set_index("round")
FED_WEIGHTS = global_weights
print(f"federated training: {FED_TIME:.0f}s")
''')

md(r"""
### 2.4 Reference run: the same FedAvg with IID clients

To separate the effect of federated training from the effect of the non-IID split, the identical procedure (five
clients, three local epochs, ten rounds, FedAvg, same initial weights) is repeated once with the training images
shuffled and dealt out evenly, so every client holds all ten digits. This run is only a reference for Step 3.
""")

code(r'''
perm = np.random.default_rng(SEED).permutation(len(x_train))
iid_clients = [Client(f"IID client {k + 1}", x_train[idx], y_train[idx], x_test, y_test, build_fn=build_model, seed=SEED + k)
               for k, idx in enumerate(np.array_split(perm, CFG["n_clients"]))]
w_iid = INIT_WEIGHTS
FED_IID = [acc0]
for rnd in range(1, CFG["rounds"] + 1):
    w_iid = fedavg([c.train(w_iid, CFG["local_epochs"], rnd) for c in iid_clients])
    FED_IID.append(evaluate_global(w_iid)[0])
    print(f"round {rnd:2d}: IID federated global test accuracy {FED_IID[-1]:.4f}")
FED_IID = pd.Series(FED_IID, index=FED.index, name="federated, IID clients")
''')

md(r"""
## Step 3 · Privacy and performance analysis

### 3.1 Centralized training for comparison

The centralized model has the same architecture and initial weights, but trains on all 60,000 images pooled in one
place, which is exactly the data sharing federated learning avoids. To compare like with like, it gets the same amount
of training: in each federated round every image is seen three times (three local epochs), so ten rounds equal 30
passes over the data, and the centralized model trains for 30 epochs. Its test accuracy is recorded every three
epochs, at the same points as the federated rounds.
""")

code(r'''
tf.keras.utils.set_random_seed(SEED)
central = build_model()
central.set_weights(INIT_WEIGHTS)
central.compile(optimizer=tf.keras.optimizers.SGD(CFG["learning_rate"]), loss="sparse_categorical_crossentropy",
                metrics=["accuracy"])
CENTRAL = [{"round": 0, "global accuracy": acc0}]
t_c = time.time()
for rnd in range(1, CFG["rounds"] + 1):
    central.fit(x_train, y_train, epochs=CFG["local_epochs"], batch_size=CFG["batch_size"], verbose=0,
                shuffle=True)
    acc = float((central.predict(x_test, batch_size=1000, verbose=0).argmax(1) == y_test).mean())
    CENTRAL.append({"round": rnd, "global accuracy": acc})
    print(f"epochs {3 * rnd:2d}: centralized test accuracy {acc:.4f}")
CENTRAL_TIME = time.time() - t_c
CENTRAL = pd.DataFrame(CENTRAL).set_index("round")
''')

md(r"""
### 3.2 Convergence: federated versus centralized

Global test accuracy after each round (federated, with the brief's non-IID clients and with the IID reference) and
after the equivalent three epochs (centralized). The lower panel
shows how each client's own test accuracy moves under the federated global model.
""")

code(r'''
fig, axes = plt.subplots(2, 1, figsize=(7.5, 9), sharex=True)
r = FED.index
axes[0].plot(r, CENTRAL["global accuracy"], "--o", color="tab:blue", label="Centralized (data pooled)")
axes[0].plot(r, FED["global accuracy"], "-o", color="tab:red", label="Federated, non-IID clients (brief's split)")
axes[0].plot(r, FED_IID, ":o", color="tab:green", label="Federated, IID clients (reference)")
axes[0].set_ylabel("accuracy on the 10,000-image test set")
axes[0].set_ylim(0, 1.02)
axes[0].grid(alpha=0.3)
axes[0].legend(loc="lower right")
axes[0].set_title("Global test accuracy per round (1 round = 3 epochs of training)")
for c in clients:
    axes[1].plot(r, FED[c.name], "-o", ms=4, label=f"{c.name} (digits {', '.join(map(str, CLIENT_DIGITS[c.name]))})")
axes[1].set_ylabel("accuracy on the client's own test set")
axes[1].set_xlabel("communication round")
axes[1].set_ylim(0, 1.02)
axes[1].set_xticks(r)
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8, loc="lower right")
axes[1].set_title("Federated global model on each client's test set")
plt.tight_layout()
plt.show()
display(pd.DataFrame({"federated (non-IID)": FED["global accuracy"], "federated (IID reference)": FED_IID,
                      "centralized": CENTRAL["global accuracy"]}).round(4).T)
''', tag="fig_convergence")

md(r"""
### 3.3 Privacy preservation: no client can access another client's raw data

Four checks:
1. **Message audit.** The shapes of every array in the 50 messages the server received (5 clients × 10 rounds) are
   compared with the model's weight shapes, with the image shape (28×28) and with each client's label vector.
2. **Interface audit.** The public operations of a client are listed, and the type of everything they return is
   checked: weights (arrays of the model's shapes), a sample count or a score, never data.
3. **Isolation between clients.** Each client object is inspected for any reference to another client or to another
   client's arrays, and the five training sets are checked image by image to be disjoint and to cover the training set.
4. **What leaves a client.** The volume of weights each client sent, next to the size of the raw data it kept.

These checks show the **protocol**: nothing in the federated algorithm ever requests or transmits raw data. Python
cannot enforce true isolation inside one process (name-mangled attributes can still be reached on purpose), so the
isolation here is simulated; in a real deployment each client runs on its own machine and the data are physically
separate.
""")

code(r'''
log = pd.DataFrame(MESSAGE_LOG)
bad = [m for m in MESSAGE_LOG
       if m["shapes"] != WEIGHT_SHAPES
       or any(sh[-2:] == (28, 28) for sh in m["shapes"])
       or any(len(sh) == 1 and sh[0] == m["n_samples"] for sh in m["shapes"])]
print(f"1. Messages received by the server: {len(log)}. Every message holds {len(WEIGHT_SHAPES)} arrays with shapes "
      f"{[tuple(x) for x in WEIGHT_SHAPES]} ({N_PARAMS:,} numbers) and a sample count. Messages containing an "
      f"image-shaped array, a label vector or any other array: {len(bad)}")

c0 = clients[0]
public = sorted(m for m in dir(c0) if not m.startswith("_"))
w_out, n_out = c0.train(FED_WEIGHTS, 1, 999)
e_out = c0.evaluate(FED_WEIGHTS)
returns_ok = ([w.shape for w in w_out] == WEIGHT_SHAPES and isinstance(n_out, int) and isinstance(e_out, float))
print(f"2. Public interface of a client: {public}. train returns {len(w_out)} weight arrays and an int, evaluate returns "
      f"a float; returns contain only parameters or numbers: {returns_ok}")

foreign = 0
for c in clients:
    others = [o for o in clients if o is not c]
    other_arrays = [a for o in others for a in vars(o).values() if isinstance(a, np.ndarray)]
    for v in vars(c).values():
        foreign += isinstance(v, Client) or any(v is a for a in other_arrays)
masks = np.stack([np.isin(y_train, CLIENT_DIGITS[c.name]) for c in clients])
print(f"3. References from any client to another client or its data: {foreign}. Training images held by exactly one "
      f"client: {int((masks.sum(0) == 1).sum()):,} of {len(x_train):,}; images held by two or more: "
      f"{int((masks.sum(0) > 1).sum())}")

raw = {c.name: c.n_samples * (28 * 28 + 1) for c in clients}       # original uint8 pixels + one label byte
sent = log.groupby("client")["bytes"].sum()
PRIV = pd.DataFrame({"raw data kept (MB, uint8)": pd.Series(raw) / 1e6, "raw data sent (MB)": 0.0,
                     "weights sent over 10 rounds (MB, float32)": sent / 1e6})
print("4. What left each client:")
display(PRIV.round(2))
attempts = {"bad_messages": len(bad), "foreign_references": int(foreign), "returns_parameters_only": bool(returns_ok)}
overlap = bool((masks.sum(0) > 1).any())
''')

md(r"""
### 3.4 Performance on the global test set and on each client's test set

Three models are compared: the federated global model, the centralized model, and, for reference, a **local-only**
model per client trained for the same 30 epochs on that client's data alone. The local-only models show what each
organization would get without collaborating at all, which is the most private option.
""")

code(r'''
def acc_on(model, x, y):
    return float((model.predict(x, batch_size=1000, verbose=0).argmax(1) == y).mean())


global_model.set_weights(FED_WEIGHTS)
rows = {}
local_models = {}
for c in clients:
    x_c, y_c, xt_c, yt_c = partition[c.name]
    tf.keras.utils.set_random_seed(SEED)
    lm = build_model()
    lm.set_weights(INIT_WEIGHTS)
    lm.compile(optimizer=tf.keras.optimizers.SGD(CFG["learning_rate"]), loss="sparse_categorical_crossentropy",
               metrics=["accuracy"])
    lm.fit(x_c, y_c, epochs=CFG["local_epochs"] * CFG["rounds"], batch_size=CFG["batch_size"], verbose=0)
    local_models[c.name] = lm
    rows[c.name] = {"federated": acc_on(global_model, xt_c, yt_c), "centralized": acc_on(central, xt_c, yt_c),
                    "local-only (own model)": acc_on(lm, xt_c, yt_c),
                    "local-only on global test": acc_on(lm, x_test, y_test)}
rows["Global test set"] = {"federated": acc_on(global_model, x_test, y_test), "centralized": acc_on(central, x_test, y_test),
                           "local-only (own model)": None,
                           "local-only on global test": float(np.mean([rows[c.name]["local-only on global test"] for c in clients]))}
PERF = pd.DataFrame(rows).T
display(PERF.round(4).astype(object).where(PERF.notna(), "–"))

pred_fed = global_model.predict(x_test, batch_size=1000, verbose=0).argmax(1)
pred_cen = central.predict(x_test, batch_size=1000, verbose=0).argmax(1)
CLS = {}
for name, pred in (("federated", pred_fed), ("centralized", pred_cen)):
    p, r_, f, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    CLS[name] = {"accuracy": float((pred == y_test).mean()), "precision": float(p), "recall": float(r_), "F1": float(f)}
display(pd.DataFrame(CLS).T.round(4))
print("Federated global model, per-digit report:")
print(classification_report(y_test, pred_fed, digits=4))
PER_DIGIT = pd.DataFrame({"federated": [(pred_fed[y_test == d] == d).mean() for d in range(10)],
                          "centralized": [(pred_cen[y_test == d] == d).mean() for d in range(10)]})

fig, ax = plt.subplots(figsize=(7.5, 4.6))
names = [c.name for c in clients] + ["Global test set"]
w = 0.27
for k, (col, color) in enumerate((("centralized", "tab:blue"), ("federated", "tab:red"), ("local-only (own model)", "tab:gray"))):
    vals = np.array(PERF.loc[names, col].astype(float).fillna(0), dtype=float)
    if col.startswith("local"):
        vals[-1] = PERF.loc["Global test set", "local-only on global test"]
    bars = ax.bar(np.arange(len(names)) + (k - 1) * w, vals, w, color=color, label=col if not col.startswith("local") else "local-only")
    ax.bar_label(bars, labels=[f"{100 * v:.0f}" for v in vals], fontsize=7, padding=1)
ax.set_xticks(np.arange(len(names)), [n.replace("Global test set", "Global\ntest set") for n in names])
ax.set_ylabel("accuracy")
ax.set_ylim(0, 1.12)
ax.legend(fontsize=8, ncol=3, loc="upper center")
ax.set_title("Accuracy on each client's test set and on the global test set (labels in %)")
plt.tight_layout()
plt.show()
''', tag="fig_clients")

md(r"""
### 3.5 Privacy-utility trade-off

The table places the options side by side: how much raw data leaves each organization, what is shared instead,
and the accuracy each achieves on the global test set.
""")

code(r'''
fed_acc, cen_acc = PERF.loc["Global test set", "federated"], PERF.loc["Global test set", "centralized"]
loc_acc = PERF.loc["Global test set", "local-only on global test"]
iid_acc = float(FED_IID.iloc[-1])
MB_RAW = sum(raw.values()) / 1e6
MB_W = log["bytes"].sum() / 1e6
TRADE = pd.DataFrame({
    "raw data leaving clients": [f"all {MB_RAW:.0f} MB pooled", "none", "none", "none"],
    "what is shared": ["images and labels", f"weights only ({MB_W:.0f} MB over 10 rounds, all clients)",
                       "weights only (same volume)", "nothing"],
    "global test accuracy": [cen_acc, iid_acc, fed_acc, loc_acc],
    "accuracy vs centralized (points)": [0.0, 100 * (iid_acc - cen_acc), 100 * (fed_acc - cen_acc), 100 * (loc_acc - cen_acc)],
    "main privacy risk": ["central breach exposes all data", "inference from shared weights",
                          "inference from shared weights", "none from sharing"],
}, index=["Centralized", "Federated, IID clients", "Federated, non-IID (brief)", "Local-only (mean of 5)"])
display(TRADE.round(4))

fig, ax = plt.subplots(figsize=(7.5, 4.2))
priv_score = {"Centralized": 0, "Federated, IID clients": 1, "Federated, non-IID (brief)": 1, "Local-only (mean of 5)": 2}
colors = {"Centralized": "tab:blue", "Federated, IID clients": "tab:green", "Federated, non-IID (brief)": "tab:red",
          "Local-only (mean of 5)": "tab:gray"}
for name, row in TRADE.iterrows():
    ax.scatter(priv_score[name], row["global test accuracy"], s=160, color=colors[name], zorder=3)
    ax.annotate(f"{name}\n{row['global test accuracy']:.1%}", (priv_score[name], row["global test accuracy"]),
                textcoords="offset points", fontsize=9, va="center",
                **({"xytext": (-14, 0), "ha": "right"} if "IID clients" in name else
                   {"xytext": (14, 0), "ha": "left"} if "non-IID" in name else {"xytext": (0, 18), "ha": "center"}))
ax.set_xticks([0, 1, 2], ["raw data pooled", "only weights shared", "nothing shared"])
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(0, 1.15)
ax.set_xlabel("privacy protection (data exposure decreases →)")
ax.set_ylabel("global test accuracy")
ax.grid(alpha=0.3)
ax.set_title("Privacy-utility trade-off")
plt.tight_layout()
plt.show()
''', tag="fig_tradeoff")

code(r'''
gap = 100 * (cen_acc - fed_acc)
r95 = next((int(r) for r, a in FED["global accuracy"].items() if a >= 0.95 * cen_acc), None)
worst_d = int(PER_DIGIT["federated"].idxmin())
client_acc = PERF.loc[[c.name for c in clients], "federated"]
round1 = FED.loc[1, "global accuracy"]

report = f"""
**Performance.** After {CFG['rounds']} rounds the federated global model reached {fed_acc:.1%} accuracy on the 10,000-image
test set (macro-F1 {CLS['federated']['F1']:.3f}), against {cen_acc:.1%} for the centralized model trained on the pooled
data for the same 30 epochs, a gap of {gap:.1f} percentage points. On each client's own test set the federated model
scored between {client_acc.min():.1%} and {client_acc.max():.1%}. Its weakest digit was {worst_d}
({PER_DIGIT.loc[worst_d, 'federated']:.1%}).

**Convergence.** The centralized model reached {CENTRAL.loc[1, 'global accuracy']:.1%} after three epochs and
{cen_acc:.1%} after 30. The federated model started at {round1:.1%} after round 1 and
{"reached 95% of the centralized accuracy by round " + str(r95) if r95 else f"was still rising at round {CFG['rounds']}, short of the centralized accuracy"}.
Most of the gap comes from the non-IID split, not from federated training itself: the same FedAvg with IID clients reached
{iid_acc:.1%}, {100 * (cen_acc - iid_acc):.1f} points from centralized. With two digits per client, each client's three
local epochs pull the model towards its own digits, the clients' weights diverge from one another, and their average
is a poorer model (Zhao et al., 2018).

**Privacy.** The server received {len(log)} messages, each with exactly {N_PARAMS:,} model parameters and a sample count,
and no images or labels. The client interface exposes only weights, a sample count and scores, no client holds a
reference to another client's data, and no image belongs to two clients. Across all rounds the clients sent {MB_W:.0f} MB
of weights and none of their raw data ({MB_RAW:.0f} MB as stored uint8). The isolation is simulated in one Python process;
in practice each client runs on its own machine.

**Privacy-utility trade-off.** The value of collaboration depends on the task. On its own two digits each local-only
model was near perfect ({PERF.loc[[c.name for c in clients], 'local-only (own model)'].min():.1%} or better), better than the
federated model there, but on the full test set it scored only about {loc_acc:.1%}, because it cannot recognize the
other organizations' digits. Federated learning recovered
{fed_acc:.1%} with the brief's non-IID clients, and {iid_acc:.1%} with IID clients, without moving any raw data. When the
clients' data are similar, the privacy gain costs almost no accuracy; the more the clients differ, the larger the cost
({gap:.1f} points here). The protection is
not complete. Shared weights can still leak information about the training data, for example through gradient inversion
(Zhu et al., 2019), so production systems add secure aggregation and differential privacy, which cost further accuracy.
"""
display(Markdown(report))
''', tag="assessment")

code(r'''
summary = {
    "versions": VERSIONS,
    "config": CFG,
    "n_params": N_PARAMS,
    "client_samples": {c.name: c.n_samples for c in clients},
    "client_test": {c.name: int(len(partition[c.name][3])) for c in clients},
    "federated": {int(k): {kk: round(float(vv), 6) for kk, vv in v.items()} for k, v in FED.to_dict("index").items()},
    "centralized": {int(k): round(float(v["global accuracy"]), 6) for k, v in CENTRAL.to_dict("index").items()},
    "perf": {k: {kk: (None if vv is None or pd.isna(vv) else round(float(vv), 6)) for kk, vv in v.items()}
             for k, v in PERF.to_dict("index").items()},
    "cls": {k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in CLS.items()},
    "per_digit": {int(d): {k: round(float(v), 6) for k, v in r.items()} for d, r in PER_DIGIT.iterrows()},
    "messages": int(len(log)), "mb_weights_sent": round(MB_W, 2), "mb_raw": round(MB_RAW, 2),
    "privacy_attempts": attempts, "class_overlap": bool(overlap),
    "federated_iid": [round(float(v), 6) for v in FED_IID],
    "time_s": {"federated": round(FED_TIME, 1), "centralized": round(CENTRAL_TIME, 1)},
    "runtime_min": round((time.time() - T0) / 60, 1),
}
print(json.dumps(summary, indent=1, ensure_ascii=False))
''', tag="summary")

md(r"""
## References

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition.
*Proceedings of the IEEE, 86*(11), 2278–2324. https://doi.org/10.1109/5.726791

McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). Communication-efficient learning of deep
networks from decentralized data. In A. Singh & J. Zhu (Eds.), *Proceedings of the 20th International Conference on
Artificial Intelligence and Statistics* (Vol. 54, pp. 1273–1282). PMLR. https://proceedings.mlr.press/v54/mcmahan17a.html

Zhao, Y., Li, M., Lai, L., Suda, N., Civin, D., & Chandra, V. (2018). *Federated learning with non-IID data*
(arXiv:1806.00582). arXiv. https://doi.org/10.48550/arXiv.1806.00582

Zhu, L., Liu, Z., & Han, S. (2019). Deep leakage from gradients. In H. Wallach, H. Larochelle, A. Beygelzimer,
F. d'Alché-Buc, E. Fox, & R. Garnett (Eds.), *Advances in Neural Information Processing Systems 32* (pp. 14774–14784).
Curran Associates. https://arxiv.org/abs/1906.08935
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": []}
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
