"""Build the Module 12 lab notebook (cells defined here; executed with nbconvert or in Colab).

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
# Federated Learning Across Five Organizations: FedAvg With Secure Aggregation on Non-IID MNIST

**AI for Cybersecurity, Module 12 Lab** · Ruthvik Nath Bandari · Northeastern University

Hospitals, banks and phone makers often want one shared model but cannot hand their records to each other. Federated
learning lets each party train on its own data and send back only model weights; a server merges them with Federated
Averaging (FedAvg; McMahan et al., 2017). This notebook simulates five such organizations on MNIST and adds one step real
deployments use: **secure aggregation** (Bonawitz et al., 2017), so the server sees only the *sum* of the clients'
updates, never one client's update on its own.

**Runtime:** Google Colab, *Runtime → Run all*. CPU is enough; it takes several minutes. MNIST loads with
`tf.keras.datasets.mnist.load_data()`.

| Brief item | Where |
|---|---|
| Five clients, non-IID split (Client 1 digits 0–1, Client 2 digits 2–3, …) | 1.1–1.2 |
| Client data loaders with privacy constraints (no raw-data sharing) | 1.3 |
| Identical architecture Dense(128, relu) → Dropout(0.2) → Dense(10, softmax); global weights initialized and distributed | 1.4 |
| Local training, 3 epochs per round | 2.1 |
| FedAvg weighted average | 2.2 |
| Parameters-only messages (with secure aggregation) | 2.3 |
| 10 rounds; global accuracy tracked each round | 2.4 |
| Federated vs centralized; convergence curves | 3.1–3.2 |
| Data isolation demonstrated | 3.3 |
| Global and per-client test sets | 3.4 |
| Privacy-utility trade-off | 3.5 |
""")

md(r"""
## Setup

Seed 42. All networks train with plain SGD (learning rate 0.05, batch 32), the optimizer FedAvg was introduced with, so
federated, centralized and local-only models differ only in *where* the data are. Results come from one seed.
""")

code(r'''
import hashlib, json, platform, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from dataclasses import dataclass
from IPython.display import Markdown, display
from sklearn.metrics import classification_report, f1_score

T0 = time.time()
SEED = 42
tf.keras.utils.set_random_seed(SEED)
tf.get_logger().setLevel("ERROR")
CFG = {"clients": 5, "rounds": 10, "local_epochs": 3, "batch": 32, "lr": 0.05}
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
VERSIONS = {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__}
print(VERSIONS, CFG)
''')

md(r"""
## Step 1 · Federated setup and data distribution

### 1.1 Loading MNIST

60,000 training and 10,000 test images of handwritten digits (LeCun et al., 1998), 28×28 grey-scale, scaled to [0, 1].
""")

code(r'''
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train.astype("float32") / 255.0, x_test.astype("float32") / 255.0
print("train", x_train.shape, "test", x_test.shape)
print("training images per digit:", np.bincount(y_train).tolist())
''')

md(r"""
### 1.2 Non-IID split: each organization sees two digits

The brief's split is the hardest kind of non-IID data: every client holds two digit classes and no class is shared. It
mimics organizations whose data differ completely, such as two banks serving different markets. Each client also keeps
the test images of its own digits as a private test set.
""")

code(r'''
DIGITS = {f"Client {k + 1}": (2 * k, 2 * k + 1) for k in range(CFG["clients"])}
split = {}
for name, digs in DIGITS.items():
    tr, te = np.isin(y_train, digs), np.isin(y_test, digs)
    split[name] = {"train_idx": np.flatnonzero(tr), "test_idx": np.flatnonzero(te)}
SPLIT_TABLE = pd.DataFrame({n: {"digits": f"{d[0]}, {d[1]}", "train images": len(split[n]["train_idx"]),
                                "test images": len(split[n]["test_idx"])} for n, d in DIGITS.items()}).T
display(SPLIT_TABLE)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
bottom = np.zeros(CFG["clients"])
for d in range(10):
    counts = np.array([np.sum(y_train[split[n]["train_idx"]] == d) for n in DIGITS])
    ax.bar(list(DIGITS), counts, bottom=bottom, label=str(d))
    bottom += counts
ax.set_ylabel("training images")
ax.set_title("Digits held by each client (non-IID)")
ax.set_ylim(0, 16000)
ax.legend(title="digit", ncol=10, fontsize=8, loc="upper center")
plt.tight_layout()
plt.show()
''')

md(r"""
### 1.3 Clients with private data loaders

Each `Client` receives its images once and keeps them in name-mangled private attributes. Its only public operation is
`local_update(global_weights)`, which trains a local copy and returns a `ClientUpdate`: model parameters and a sample
count. A client has no reference to the server's other clients, and nothing in the interface returns images or labels.
The data loader is a `tf.data` pipeline built from the client's own arrays.
""")

code(r'''
@dataclass(frozen=True)
class ClientUpdate:
    client: str
    weights: list        # model parameters only
    n_samples: int


def build_model():
    return tf.keras.Sequential([
        tf.keras.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10, activation="softmax")])


def compile_model(m):
    m.compile(optimizer=tf.keras.optimizers.SGD(CFG["lr"]), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


class Client:
    def __init__(self, name, x, y, x_te, y_te, seed):
        self.name = name
        self.__x, self.__y, self.__x_te, self.__y_te = x, y, x_te, y_te   # private: never returned
        self.__model = compile_model(build_model())
        self.__seed = seed
        self.n_samples = int(len(y))

    def __loader(self):
        ds = tf.data.Dataset.from_tensor_slices((self.__x, self.__y))
        return ds.shuffle(len(self.__y), seed=self.__seed).batch(CFG["batch"])

    def local_update(self, global_weights, epochs):
        self.__model.set_weights(global_weights)
        self.__model.fit(self.__loader(), epochs=epochs, verbose=0, shuffle=False)   # loader already shuffles
        return ClientUpdate(self.name, [w.copy() for w in self.__model.get_weights()], self.n_samples)

    def evaluate(self, weights):
        """Accuracy of given weights on this client's own test digits (a single number leaves the client)."""
        self.__model.set_weights(weights)
        return float(self.__model.evaluate(self.__x_te, self.__y_te, verbose=0)[1])


clients = [Client(n, x_train[s["train_idx"]], y_train[s["train_idx"]], x_test[s["test_idx"]], y_test[s["test_idx"]],
                  seed=SEED + k) for k, (n, s) in enumerate(split.items())]
print([c.name for c in clients], [c.n_samples for c in clients])
''')

md(r"""
### 1.4 Shared architecture and global initialization

Every client and the server use Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(10, softmax). The server creates one set
of initial weights and every client starts the first round from an identical copy.
""")

code(r'''
global_model = compile_model(build_model())
global_model.summary()
W0 = [w.copy() for w in global_model.get_weights()]
N_PARAMS = int(sum(w.size for w in W0))
print(f"{N_PARAMS:,} parameters. Each round the server sends this list of {len(W0)} arrays to every client; "
      "after round 1 the notebook checks that every client received the same copy.")
''')

md(r"""
## Step 2 · Federated training

### 2.1–2.2 Local training and FedAvg

Each round, every client trains for three epochs on its own data. FedAvg then replaces the global weights by the
average of the client weights, weighted by each client's share of the data:

w ← Σₖ (nₖ / n) · wₖ
""")

code(r'''
def fedavg(updates):
    n = sum(u.n_samples for u in updates)
    return [sum(u.weights[i] * (u.n_samples / n) for u in updates) for i in range(len(updates[0].weights))]


toy = [ClientUpdate("a", [np.array([1.0])], 1), ClientUpdate("b", [np.array([4.0])], 3)]
assert np.isclose(fedavg(toy)[0][0], 3.25)
print("FedAvg check: (1·1 + 4·3) / 4 = 3.25 ✓")
''')

md(r"""
### 2.3 Parameters only, protected by secure aggregation

Even weights can leak training data (Zhu et al., 2019), so the server should not see any single client's update.
Secure aggregation (Bonawitz et al., 2017) achieves this with **pairwise masks**: every pair of clients (i, j) agrees on a
random mask; client i adds it and client j subtracts it. Each masked message looks like noise, but the masks cancel in
the sum, so the server recovers Σ nₖwₖ exactly. This simplified version shows the masking arithmetic; the real protocol
also handles key agreement and clients that drop out.

The server below receives only masked messages. As a check, the plain FedAvg of the unmasked updates is computed in
the same round and compared with the secure result.
""")

code(r'''
MASK_SCALE = 1e6   # far larger than any n_k·w_k, so a masked message is dominated by noise


def mask_updates(updates, round_no):
    """Each client sends n_k·w_k plus pairwise masks that cancel across clients."""
    names = [u.client for u in updates]
    masked = []
    for i, u in enumerate(updates):
        msg = [u.n_samples * w.astype("float64") for w in u.weights]
        for j in range(len(updates)):
            if i == j:
                continue
            a, b = sorted((i, j))
            rng = np.random.default_rng([SEED, round_no, a, b])   # simulation; the real protocol derives this by key agreement
            for t, w in enumerate(msg):
                m = rng.normal(0, MASK_SCALE, w.shape)
                msg[t] = w + m if i == a else w - m
        masked.append({"client": names[i], "masked": msg, "n_samples": u.n_samples})
    return masked


def secure_aggregate(masked):
    n = sum(m["n_samples"] for m in masked)
    return [(sum(m["masked"][t] for m in masked) / n).astype("float32") for t in range(len(masked[0]["masked"]))]
''')

md(r"""
### 2.4 Federated training loop: 10 rounds

Each round: (1) the server sends the global weights; (2) each client trains three epochs locally; (3) each client sends
a masked parameter message; (4) the server sums them into the new global model; (5) the global model is scored on the
full test set and each client reports its accuracy on its own test digits.
""")

code(r'''
SERVER_INBOX = []           # everything the server ever receives


def run_federated(client_list, rounds, secure=True, label="non-IID", noise=0.0):
    weights = [w.copy() for w in W0]
    global_model.set_weights(weights)
    hist = [{"round": 0, "global accuracy": float(global_model.evaluate(x_test, y_test, verbose=0)[1])}]
    max_gap = 0.0
    for r in range(1, rounds + 1):
        t = time.time()
        updates = [c.local_update(weights, CFG["local_epochs"]) for c in client_list]
        if r == 1 and label == "non-IID" and noise == 0:
            print("  round 1: every client started from the same global weights:",
                  all(np.array_equal(a, b) for a, b in zip(weights, W0)))
        if secure:
            masked = mask_updates(updates, r)
            if label == "non-IID":
                SERVER_INBOX.extend(masked)
            new = secure_aggregate(masked)
            max_gap = max(max_gap, max(float(np.abs(a - b).max()) for a, b in zip(new, fedavg(updates))))
        else:
            new = fedavg(updates)
        if noise > 0:                                  # Gaussian noise on the aggregate (DP-style, no formal ε)
            rng_n = np.random.default_rng([SEED, 7, r])
            new = [w + rng_n.normal(0, noise, w.shape).astype("float32") for w in new]
        weights = new
        global_model.set_weights(weights)
        loss, acc = global_model.evaluate(x_test, y_test, verbose=0)
        row = {"round": r, "global accuracy": float(acc), "global loss": float(loss)}
        if label == "non-IID" and noise == 0:
            row.update({c.name: c.evaluate(weights) for c in client_list})
        hist.append(row)
        print(f"[{label}] round {r:2d}: global accuracy {acc:.4f}  ({time.time() - t:.0f}s)")
    return pd.DataFrame(hist).set_index("round"), weights, max_gap


t = time.time()
FED, W_FED, SECAGG_GAP = run_federated(clients, CFG["rounds"], secure=True)
FED_TIME = time.time() - t
print(f"\nfederated training {FED_TIME:.0f}s; largest difference between secure and plain FedAvg weights: {SECAGG_GAP:.1e}")
''')

md(r"""
### 2.5 Reference: the same procedure with IID clients

To separate the cost of federation from the cost of non-IID data, the identical procedure is repeated once with the
training images shuffled and dealt evenly, so every client holds all ten digits.
""")

code(r'''
perm = np.random.default_rng(SEED).permutation(len(y_train))
iid_clients = [Client(f"IID {k + 1}", x_train[p], y_train[p], x_test[:1], y_test[:1], seed=SEED + 10 + k)
               for k, p in enumerate(np.array_split(perm, CFG["clients"]))]
FED_IID, _, _ = run_federated(iid_clients, CFG["rounds"], secure=True, label="IID")
''')

md(r"""
## Step 3 · Privacy and performance analysis

### 3.1 Centralized training for comparison

One model with the same architecture and starting weights trains on all 60,000 images pooled, the data sharing that
federated learning avoids. Ten rounds of three local epochs equal 30 passes over the data, so it trains 30 epochs and is
scored every 3 epochs.
""")

code(r'''
central = compile_model(build_model())
central.set_weights(W0)
CENTRAL = [{"round": 0, "global accuracy": FED.loc[0, "global accuracy"]}]
t = time.time()
for r in range(1, CFG["rounds"] + 1):
    central.fit(x_train, y_train, epochs=CFG["local_epochs"], batch_size=CFG["batch"], verbose=0)
    CENTRAL.append({"round": r, "global accuracy": float(central.evaluate(x_test, y_test, verbose=0)[1])})
    print(f"epochs {3 * r:2d}: centralized accuracy {CENTRAL[-1]['global accuracy']:.4f}")
CENTRAL = pd.DataFrame(CENTRAL).set_index("round")
CENTRAL_TIME = time.time() - t
''')

md(r"""
### 3.2 Convergence
""")

code(r'''
CONV = pd.DataFrame({"federated, non-IID (brief)": FED["global accuracy"],
                     "federated, IID reference": FED_IID["global accuracy"],
                     "centralized (data pooled)": CENTRAL["global accuracy"]})
fig, ax = plt.subplots(figsize=(7.6, 4.8))
for col, st in zip(CONV, ["o-", "s--", "^-"]):
    ax.plot(CONV.index, CONV[col], st, label=col)
ax.set_xlabel("communication round (centralized: every 3 epochs)")
ax.set_ylabel("test accuracy (10,000 images)")
ax.set_ylim(0, 1.02)
ax.set_xticks(CONV.index)
ax.set_title("Global test accuracy per round")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
display(CONV.T.round(4))
''', tag="fig_convergence")

md(r"""
### 3.3 Privacy: no client can reach another client's raw data

Four checks:
1. **Server inbox.** Every message the server received is inspected: only masked parameter arrays of the model's
   shapes and a sample count, nothing image- or label-shaped.
2. **What the server could learn from one message.** A masked message is compared with the client's true update; with
   secure aggregation the correlation should be near zero.
3. **Interface audit.** No public operation of a client returns images or labels. Python privacy is a convention
   (name-mangled attributes can be reached on purpose), so this check shows interface-level isolation only; real
   isolation comes from separate processes or machines.
4. **Disjoint data.** Every training image belongs to exactly one client.
""")

code(r'''
shapes = [w.shape for w in W0]
bad = [m for m in SERVER_INBOX if [a.shape for a in m["masked"]] != shapes or set(m) != {"client", "masked", "n_samples"}]
image_like = sum(1 for m in SERVER_INBOX for a in m["masked"] if a.shape[-2:] == (28, 28))
print(f"1. Server inbox: {len(SERVER_INBOX)} messages, each {N_PARAMS:,} masked parameters + a sample count; "
      f"non-conforming: {len(bad)}; image-shaped arrays: {image_like}")

# 2. one fresh update, masked and unmasked
probe = [c.local_update(W_FED, 1) for c in clients]
probe_masked = mask_updates(probe, 999)
true0 = np.concatenate([(probe[0].n_samples * w).ravel() for w in probe[0].weights])
seen0 = np.concatenate([w.ravel() for w in probe_masked[0]["masked"]])
CORR = float(np.corrcoef(true0, seen0)[0, 1])
SUM_GAP = float(max(np.abs(a - b).max() for a, b in zip(secure_aggregate(probe_masked), fedavg(probe))))
print(f"2. Correlation between Client 1's true update and what the server sees: {CORR:+.4f}; "
      f"sum of masked messages vs plain FedAvg: max difference {SUM_GAP:.1e}")

# 3. access attempts
attempts = {}
for attr in ["x", "_x", "__x", "data", "images", "y", "_Client__x"]:
    try:
        getattr(clients[1], attr)
        attempts[attr] = "READ"
    except AttributeError:
        attempts[attr] = "blocked"
public = sorted(a for a in dir(clients[0]) if not a.startswith("_"))
print(f"3. Attribute probes on Client 2: {attempts}; public interface: {public}. The name-mangled attribute "
      "is readable inside one Python process, so this isolation is simulated.")

# 4. disjointness
owner = np.zeros(len(y_train), int)
for s in split.values():
    owner[s["train_idx"]] += 1
print(f"4. Training images held by exactly one client: {(owner == 1).sum():,} of {len(y_train):,}")
fig, ax = plt.subplots(figsize=(7.6, 3.8))
ax.scatter(true0[:3000], seen0[:3000], s=4, alpha=0.4)
ax.set_xlabel("true value nₖ·wₖ (client side), first 3,000 parameters")
ax.set_ylabel("value the server receives")
ax.set_title(f"Masked message vs true update: correlation {CORR:+.3f}")
plt.tight_layout()
plt.show()
PRIVACY = {"messages": len(SERVER_INBOX), "nonconforming": len(bad), "image_like": image_like, "corr": CORR,
           "sum_gap": SUM_GAP, "public": public, "disjoint": int((owner == 1).sum())}
''', tag="fig_secagg")

md(r"""
### 3.4 Global and per-client test performance

Three kinds of model on the full test set and on each client's own digits: the federated global model, the centralized
model and a **local-only** model per client trained 30 epochs on its own data (the most private option: no
collaboration at all).
""")

code(r'''
W_CEN = central.get_weights()
local_w = {}
for c in clients:
    m = compile_model(build_model())
    m.set_weights(W0)
    xs, ys = x_train[split[c.name]["train_idx"]], y_train[split[c.name]["train_idx"]]
    m.fit(xs, ys, epochs=CFG["rounds"] * CFG["local_epochs"], batch_size=CFG["batch"], verbose=0)
    local_w[c.name] = m.get_weights()


def acc_global(w):
    global_model.set_weights(w)
    return float(global_model.evaluate(x_test, y_test, verbose=0)[1])


PERF = pd.DataFrame({c.name: {"federated": c.evaluate(W_FED), "centralized": c.evaluate(W_CEN),
                              "local-only (own model)": c.evaluate(local_w[c.name]),
                              "local-only on full test set": acc_global(local_w[c.name])} for c in clients}).T
PERF.loc["Full test set"] = [acc_global(W_FED), acc_global(W_CEN), np.nan,
                             PERF["local-only on full test set"].mean()]
display(PERF.round(4))
global_model.set_weights(W_FED)
pred = global_model.predict(x_test, verbose=0).argmax(1)
MACRO_F1 = float(f1_score(y_test, pred, average="macro"))
PER_DIGIT = (pred == y_test).astype(float)
PER_DIGIT = pd.Series([PER_DIGIT[y_test == d].mean() for d in range(10)], index=range(10))
print(classification_report(y_test, pred, digits=4))
x = np.arange(len(PERF))
fig, ax = plt.subplots(figsize=(7.6, 4.8))
for k, (col, c) in enumerate(zip(["federated", "centralized", "local-only (own model)"], ["#1b9e77", "#444444", "#d95f02"])):
    vals = np.array(PERF[col].fillna(0).to_numpy(dtype=float))
    if col.startswith("local"):
        vals[-1] = PERF.loc["Full test set", "local-only on full test set"]
    ax.bar(x + (k - 1) * 0.27, vals, 0.27, label=col if not col.startswith("local") else
           "local-only (own digits; full test set: mean of 5)", color=c)
ax.set_xticks(x)
ax.set_xticklabels(PERF.index, fontsize=10)
ax.set_ylabel("test accuracy")
ax.set_ylim(0, 1.3)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_title("Accuracy on each client's digits and on the full test set")
ax.legend(fontsize=9, loc="upper center", ncol=2)
plt.tight_layout()
plt.show()
''', tag="fig_clients")

md(r"""
### 3.5 Privacy-utility trade-off

Secure aggregation hides individual updates at no accuracy cost, but it does not protect the final model. The usual
extra step is to add noise to the aggregate, as differential privacy does. To measure that trade-off, the federated
run is repeated with Gaussian noise of increasing standard deviation added to the global weights each round. This shows
the direction of the trade-off; it is not calibrated to a formal ε.
""")

code(r'''
MB = lambda arrs: sum(a.nbytes for a in arrs) / 1e6
raw_mb = (x_train.size + y_train.size) / 1e6          # stored as uint8 originally: 1 byte per value
TRADE = pd.DataFrame({
    "Centralized": {"raw data leaves clients": "all", "server sees": "every image and label",
                    "test accuracy": CENTRAL["global accuracy"].iloc[-1], "privacy level": 0},
    "FedAvg, plain": {"raw data leaves clients": "none", "server sees": "each client's weights",
                      "test accuracy": FED["global accuracy"].iloc[-1], "privacy level": 1},
    "FedAvg + secure aggregation": {"raw data leaves clients": "none", "server sees": "only the sum of weights",
                                    "test accuracy": FED["global accuracy"].iloc[-1], "privacy level": 2},
    "Local-only": {"raw data leaves clients": "none", "server sees": "nothing",
                   "test accuracy": PERF.loc["Full test set", "local-only on full test set"], "privacy level": 3}}).T
display(TRADE.drop(columns="privacy level"))
NOISE_LEVELS = [0.0, 0.003, 0.01, 0.03]
NOISE_ACC = {0.0: FED["global accuracy"].iloc[-1]}
for sd in NOISE_LEVELS[1:]:
    h, _, _ = run_federated(clients, CFG["rounds"], secure=True, label=f"noise {sd}", noise=sd)
    NOISE_ACC[sd] = h["global accuracy"].iloc[-1]
display(pd.Series(NOISE_ACC, name="final test accuracy").rename_axis("noise SD on the global weights").to_frame().round(4))
print(f"Raw training data: {raw_mb:.0f} MB; parameters sent per client per round: {MB(W0):.2f} MB")
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.6, 9.0))
ax.plot(TRADE["privacy level"], TRADE["test accuracy"].astype(float), "o-", color="#7570b3", ms=9)
ax.scatter([1, 2], [FED_IID["global accuracy"].iloc[-1]] * 2, marker="s", color="#1b9e77", s=60,
           label="same FedAvg with IID clients")
for _, r in TRADE.iterrows():
    ax.annotate(f"{r.name}\n{float(r['test accuracy']):.1%}", (r["privacy level"], float(r["test accuracy"])),
                textcoords="offset points", xytext=(-30 if r["privacy level"] == 3 else 0,
                                                    -34 if r["privacy level"] in (1, 2) else 12), ha="center",
                fontsize=9)
ax.set_xticks(range(4))
ax.set_xticklabels(["data pooled", "weights shared", "only sums shared", "nothing shared"])
ax.set_xlabel("privacy protection (increasing →)")
ax.set_ylabel("test accuracy")
ax.set_ylim(0, 1.15)
ax.set_xlim(-0.4, 3.4)
ax.set_title("Accuracy versus privacy protection")
ax.legend(loc="lower left")
ax2.plot(range(len(NOISE_LEVELS)), [NOISE_ACC[v] for v in NOISE_LEVELS], "o-", color="#d95f02", ms=8)
for i, v in enumerate(NOISE_LEVELS):
    ax2.annotate(f"{NOISE_ACC[v]:.1%}", (i, NOISE_ACC[v]), textcoords="offset points", xytext=(0, 10), ha="center")
ax2.set_xticks(range(len(NOISE_LEVELS)))
ax2.set_xticklabels([f"{v:g}" for v in NOISE_LEVELS])
ax2.set_xlabel("noise SD added to the global weights each round (more noise = more privacy)")
ax2.set_ylabel("test accuracy")
ax2.set_ylim(0, 1.05)
ax2.set_title("FedAvg + secure aggregation with added noise")
plt.tight_layout()
plt.show()
''', tag="fig_tradeoff")

md(r"""
### 3.6 Assessment

Generated from the results above, so it always matches this run.
""")

code(r'''
fed, iid, cen = FED["global accuracy"].iloc[-1], FED_IID["global accuracy"].iloc[-1], CENTRAL["global accuracy"].iloc[-1]
loc = PERF.loc["Full test set", "local-only on full test set"]
cl = PERF.drop(index="Full test set")["federated"]
worst_digit = int(PER_DIGIT.idxmin())
rising = FED["global accuracy"].iloc[-1] > FED["global accuracy"].iloc[-2]
loc_own = PERF["local-only (own model)"].dropna().min()
noisy = NOISE_LEVELS[-1]
pct = lambda v: f"{100 * v:.1f}%"
report = f"""
**Performance.** After {CFG['rounds']} rounds, FedAvg reached {pct(fed)} on the 10,000-image test set (macro-F1
{MACRO_F1:.3f}), against {pct(cen)} for centralized training on pooled data, a gap of {100 * (cen - fed):.1f} points.
{"Its accuracy was still rising in the last round." if rising else "Its accuracy had levelled off by the last round."}
With IID clients the same procedure reached {pct(iid)}, {100 * (cen - iid):.1f} points from centralized, so
{"most" if (cen - iid) < (cen - fed) / 2 else "part"} of the gap comes from the non-IID split, not from federation itself:
each client's three local epochs pull the model toward its own two digits and the averaged model is weaker. On their own
digits, clients scored {pct(cl.min())} ({cl.idxmin()}) to {pct(cl.max())} ({cl.idxmax()}); the weakest digit overall was
{worst_digit} ({pct(PER_DIGIT[worst_digit])}).

**Privacy.** The server received {PRIVACY['messages']} messages ({CFG['clients']} clients × {CFG['rounds']} rounds), all
masked parameter arrays with a sample count; {"none broke that format or was image-shaped" if PRIVACY['nonconforming'] + PRIVACY['image_like'] == 0 else f"{PRIVACY['nonconforming'] + PRIVACY['image_like']} did not conform"}.
A single masked message had correlation {CORR:+.3f} with the client's real update, so it gives the server no usable view
of that update, yet the masked sum matched plain FedAvg to within {f"{SECAGG_GAP:.0e}" if SECAGG_GAP else "rounding error"},
so secure aggregation cost no accuracy. The client's public interface ({", ".join(PRIVACY['public'])}) has no data
accessor, and all {PRIVACY['disjoint']:,} training images belonged to exactly one client. Within one Python process the
private attributes can still be reached deliberately, so this isolation is simulated; real deployments rely on
separate machines.

**Privacy-utility trade-off.** Pooling data gave {pct(cen)} but exposes every record to one server. Local-only models
scored at least {pct(loc_own)} on their own digits yet averaged {pct(loc)} on the full test set. Federated learning recovered
{pct(fed)} without moving raw data, and secure aggregation added protection for free. The remaining cost depends on how
different the organizations' data are: {100 * (cen - iid):.1f} points with similar data, {100 * (cen - fed):.1f} with the
brief's extreme split. Secure aggregation hides individual updates but not the final model; adding noise to the aggregate
protects it further at a measurable price: accuracy went {", ".join(f"{pct(NOISE_ACC[v])} at noise {v:g}" for v in NOISE_LEVELS)}.
"""
display(Markdown(report))
''', tag="assessment")

md("### Machine-readable summary (the PDF report is built from this)")

code(r'''
r6 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 6)
summary = {
    "versions": VERSIONS, "config": CFG, "n_params": N_PARAMS,
    "split": {n: {"digits": DIGITS[n], "train": int(len(s["train_idx"])), "test": int(len(s["test_idx"]))}
              for n, s in split.items()},
    "fed": [r6(v) for v in FED["global accuracy"]], "iid": [r6(v) for v in FED_IID["global accuracy"]],
    "central": [r6(v) for v in CENTRAL["global accuracy"]],
    "perf": {k: {kk: r6(vv) for kk, vv in v.items()} for k, v in PERF.to_dict("index").items()},
    "macro_f1": r6(MACRO_F1), "per_digit": {int(k): r6(v) for k, v in PER_DIGIT.items()},
    "privacy": {k: (v if k in ("sum_gap", "corr") or not isinstance(v, float) else r6(v)) for k, v in PRIVACY.items()},
    "secagg_gap": SECAGG_GAP, "local_own_min": r6(PERF["local-only (own model)"].dropna().min()),
    "mb_params": r6(MB(W0)), "noise": {f"{k:g}": r6(v) for k, v in NOISE_ACC.items()}, "time_s": {"federated": round(FED_TIME, 1), "central": round(CENTRAL_TIME, 1)},
    "runtime_min": round((time.time() - T0) / 60, 1),
}
print(json.dumps(summary, indent=1))
''', tag="summary")

md(r"""
## References

Bonawitz, K., Ivanov, V., Kreuter, B., Marcedone, A., McMahan, H. B., Patel, S., Ramage, D., Segal, A., & Seth, K.
(2017). Practical secure aggregation for privacy-preserving machine learning. In *Proceedings of the 2017 ACM SIGSAC
Conference on Computer and Communications Security* (pp. 1175–1191). ACM. https://doi.org/10.1145/3133956.3133982

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition.
*Proceedings of the IEEE, 86*(11), 2278–2324. https://doi.org/10.1109/5.726791

McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). Communication-efficient learning of deep
networks from decentralized data. In A. Singh & J. Zhu (Eds.), *Proceedings of the 20th International Conference on
Artificial Intelligence and Statistics* (Vol. 54, pp. 1273–1282). PMLR. https://proceedings.mlr.press/v54/mcmahan17a.html

Zhu, L., Liu, Z., & Han, S. (2019). Deep leakage from gradients. In *Advances in Neural Information Processing Systems 32*
(pp. 14774–14784). Curran Associates. https://arxiv.org/abs/1906.08935
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": []}
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
