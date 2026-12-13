"""Build the Capstone 15 research report (HTML -> PDF via headless Chrome).

Every lab number and figure comes from an executed notebook: the cell tagged "summary" prints a JSON summary and the
cells tagged "fig_*" hold the figures, so pointing this script at an executed notebook produces a report that matches
that run exactly.

Usage:  python report/build_report.py [path/to/executed_notebook.ipynb]
Output: Bandari_Ruthvik_Nath_Capstone15_Report.pdf (project folder)
"""
import base64
import html
import json
import re
import subprocess
import sys
from pathlib import Path

TITLE = "Critical Vulnerabilities of AI Systems: FGSM Evasion Attacks, Adversarial Training and the Gradient-Masking Trap"
AUTHOR = "Ruthvik Nath Bandari"
COURSE = "AAI6680: AI for Cybersecurity · Northeastern University"
INSTRUCTOR = "Mimoza Dimodugno, PhD"
DATE = "December 13, 2026"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOTEBOOK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Bandari_Ruthvik_Nath_Capstone15_Notebook.ipynb"
OUT_PDF = ROOT / "Bandari_Ruthvik_Nath_Capstone15_Report.pdf"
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
EPS, EPS_TR = S["eps_headline"], S["eps_train"]
C, FH, P, M, TU = S["clean"], S["fgsm_headline"], S["pgd"], S["masking"], S["tuning"]
EL = S["eps_list"]
F_B, F_R = S["fgsm"]["baseline"], S["fgsm"]["adv_trained"]
i03 = EL.index(0.3)
PG = P["sweep"]
p03 = P["sweep_eps"].index(0.3)
ERR = S["errors"]
flips = ", ".join(f"{k} ({v})" for k, v in list(ERR["top_flips_baseline"].items())[:3])
pf1_r = S["per_class_f1_fgsm"]["adv-trained F1 (FGSM)"]
worst_digit = min(range(10), key=lambda d: pf1_r[d])
low_d = min(range(10), key=lambda d: S["recall_fgsm_baseline"][d])
clean_delta = 100 * (C["adv_trained"] - C["baseline"])
clean_cost = (f"rose slightly, by {clean_delta:.2f} points" if clean_delta > 0.005 else
              f"fell by only {-clean_delta:.2f} points" if clean_delta < -0.005 else "was unchanged")
FA = S["fast_fgsm_at"]
CO = FA["catastrophic_overfitting"]
mlp_err, cnn_err = 1 - TU["mlp_val_acc"], 1 - TU["val_acc"]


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
    return (f'<div class="tbl"><p class="cap"><b>Table {num}</b><br><i>{md(title)}</i></p><table><thead><tr>'
            + "".join(f"<th>{md(h)}</th>" for h in head) + f"</tr></thead><tbody>{body}</tbody></table>{n}</div>")


def figure(num, title, key, note, width="100%"):
    return (f'<div class="fig"><p class="cap"><b>Figure {num}</b><br><i>{md(title)}</i></p>'
            f'<img src="{FIGS[key].as_uri()}" style="width:{width}"><p class="note"><i>Note.</i> {md(note)}</p></div>')


# ---- 1 Problem definition -------------------------------------------------------------------------------------
PROBLEM = """
Machine-learning classifiers now make security decisions: they flag malware, score payments for fraud and read medical images. They are usually judged by accuracy on clean test data. That measure assumes the input was not chosen by an adversary, and in security the adversary chooses the input. Szegedy et al. (2014) showed that a deep network can be made to misclassify an image by adding a perturbation too small for a person to notice, and that the same perturbation often fools other models trained on different data. Goodfellow et al. (2015) explained the effect as a consequence of models behaving almost linearly in high dimensions, and gave a one-step attack, the Fast Gradient Sign Method (FGSM). The problem this project addresses is the gap between how accurate an AI system looks and how accurate it is against an attacker, and which defenses close that gap in reality rather than on paper.
"""
GOALS = [
    "**Goal 1, research:** review the main evasion attacks and defenses, compare their effectiveness, and examine case studies in healthcare and finance.",
    "**Goal 2, implementation:** in TensorFlow, build and tune an MNIST classifier, attack it with FGSM, defend it with adversarial training, and measure accuracy, precision, recall and F1 before and after the defense.",
    "**Goal 3, the gradient-masking trap:** show with a working example why a defense that hides gradients can look robust while giving no real protection.",
    "**Scope:** white-box, untargeted, test-time evasion with an L∞ budget ε on 28 × 28 grey-scale digits. Poisoning, model theft and physical attacks are covered in the review only. MNIST is a teaching dataset; the conclusions about method carry over to security models, but the exact numbers do not.",
]

# ---- 2 Research review ----------------------------------------------------------------------------------------
ATTACKS = """
**Gradient attacks (white-box).** FGSM perturbs every input feature by ε in the direction of the sign of the loss gradient. It costs one gradient computation and was enough to make a shallow softmax classifier misclassify 99.9% of MNIST test digits at ε = 0.25 (Goodfellow et al., 2015). Projected gradient descent (PGD) repeats smaller steps from a random starting point and projects back into the ε-ball after each one; Madry et al. (2018) argued it is the strongest attack that uses only first-order information, which makes it the standard test for a claimed defense. Table 1 compares the main attack families. Carlini and Wagner (2017) instead solve an optimization problem for the *smallest* perturbation that changes the label; their attacks found adversarial examples for 100% of the images they tried against defensively distilled networks, which had been presented as robust.

**Black-box and transfer attacks.** An attacker without access to the model can still succeed. Papernot et al. (2017) trained a local substitute model from the target's answers to their own queries, crafted adversarial examples on the substitute, and found that most of them transferred to remote classifiers hosted by MetaMind, Amazon and Google. Transferability means that keeping a model secret is not a defense.

**Physical attacks.** Adversarial inputs survive the real world. Kurakin et al. (2017) printed adversarial images, photographed them with a phone and found that many were still misclassified. Eykholt et al. (2018) placed black-and-white stickers on a real stop sign and caused a road-sign classifier to misread it in most of their drive-by video frames.

**Beyond evasion.** NIST's taxonomy (Vassilev et al., 2025) places evasion alongside poisoning (corrupting the training data), privacy attacks (extracting training data or the model) and, for generative AI, prompt injection. This project concentrates on evasion, the attack class FGSM belongs to.
"""
ATTACK_ROWS = [
    ("FGSM (Goodfellow et al., 2015)", "Gradients (white-box)", "1 gradient step", "Moderate; strong against undefended models", "Fast baseline; also used inside adversarial training"),
    ("PGD (Madry et al., 2018)", "Gradients (white-box)", "10–100 steps, random start", "Strong; standard evaluation attack", "Defeats defenses that only resist one-step attacks"),
    ("C&W (Carlini & Wagner, 2017)", "Gradients (white-box)", "Optimization, many iterations", "Very strong, minimal perturbation", "Broke defensive distillation"),
    ("Substitute / transfer (Papernot et al., 2017)", "Query access only (black-box)", "Train a substitute, then FGSM on it", "Moderate to strong", "Works against hidden commercial APIs"),
    ("Physical patches (Eykholt et al., 2018)", "Gradients of a copy of the model", "Optimization over camera views", "Strong in the field", "Survives printing, distance and angle"),
]
DEFENSES = """
**Adversarial training** adds attacked examples to the training data, so the model learns to classify the whole neighbourhood of each training point correctly. Goodfellow et al. (2015) trained on FGSM examples. Madry et al. (2018) framed training as a min-max problem solved with PGD, and released its MNIST and CIFAR-10 models as public robustness challenges; the MNIST model kept over 89% accuracy against the strongest attacks the authors tested. Its costs are training time (every step includes an attack), a possible loss of clean accuracy (Tsipras et al., 2019), and robustness that covers only the threat model it was trained on. Wong et al. (2020) showed that FGSM with a random start can replace PGD in training at a fraction of the cost, but training must watch for "catastrophic overfitting", a sudden collapse of PGD robustness to near zero while FGSM accuracy stays high; the authors avoid it with early stopping on PGD accuracy.

**Gradient masking** covers defenses that make the gradient useless to the attacker instead of making the model correct: shattered gradients from non-differentiable preprocessing, randomness, or saturated outputs. Defensive distillation (Papernot et al., 2016) trained a network at a high softmax temperature and cut the success rate of one attack on MNIST from about 96% to under 1%, but Carlini and Wagner (2017) broke it with attacks on the logits. Athalye et al. (2018) studied the nine non-certified defenses accepted at ICLR 2018 and found that seven relied on obfuscated gradients; they fully circumvented six and partly circumvented the seventh. Masked models stay vulnerable to adaptive and transfer attacks, because the decision boundary has not moved.

**Certified defenses** prove that no perturbation within a radius changes the prediction. Randomized smoothing (Cohen et al., 2019) classifies many noisy copies of the input and certified 49% top-1 accuracy on ImageNet within an L2 radius of 0.5. The guarantee is real but limited to small radii, and inference requires many forward passes. **Detection and input transformation** (filters that reject or clean suspicious inputs) are cheap to deploy but have usually been bypassed by attacks designed with the detector in mind (Vassilev et al., 2025). Table 2 compares the five strategies.
"""
DEF_ROWS = [
    ("Adversarial training (Madry et al., 2018)", "Train on attacked examples", "**Strong**, holds against adaptive PGD within ε", "2–10× training time; some clean accuracy", "Best empirical defense; bounded threat model"),
    ("Fast FGSM training (Wong et al., 2020)", "FGSM + random start in training", "Close to PGD training when it does not overfit; failed in this lab (Section 5)", "About 2× standard training", "Must be checked with PGD"),
    ("Gradient masking, e.g. distillation (Papernot et al., 2016)", "Hide or flatten gradients", "**Bypassed** by logit, transfer and BPDA attacks", "Low", "False sense of security (Athalye et al., 2018)"),
    ("Randomized smoothing (Cohen et al., 2019)", "Vote over noisy copies", "**Certified** within a small radius", "Many forward passes per input", "Guarantee, but small radii"),
    ("Detection / input transformation", "Reject or clean suspicious inputs", "**Weak** against adaptive attacks", "Low", "Useful as a monitoring layer only"),
]
CASES = """
**Healthcare.** Finlayson et al. (2019) argued in *Science* that medical machine learning is unusually exposed: medical IT systems are hard to update, ground truth is often ambiguous, and billing and insurance create money motives to nudge a model's output. In their earlier experiments, adversarial perturbations invisible to clinicians made classifiers for diabetic retinopathy, pneumothorax on chest X-rays and melanoma change their diagnosis (Finlayson et al., 2018). The authors recommend safeguards at the level of process, such as extending laboratory regulations and storing a cryptographic fingerprint of each image when it is captured, so later tampering can be detected.

**Finance.** Fraud and credit models work on tabular data such as amounts, merchant codes and account age, where the attacker can change only some fields and the change must stay plausible. Cartella et al. (2021) adapted black-box attacks (ZOO, Boundary and HopSkipJump) to these constraints and reached a 100% attack success rate on their own fraud data while keeping the changes hard to notice. When they submitted 44 adversarial fraudulent transactions to a real production fraud-detection system, 80% received a lower risk score and 13.6% were accepted automatically. A fraudster who learns which transaction features lower the risk score can shape payments to pass.

**Security tooling.** The same pattern holds in this course's domain: malware and phishing classifiers face adversaries who iterate until they are no longer detected (Vassilev et al., 2025). Table 3 summarizes which defenses fit each setting.
"""
CASE_ROWS = [
    ("Healthcare imaging and claims", "Imperceptible perturbations; manipulated claim codes", "Misdiagnosis; insurance fraud; patient harm", "Adversarial training; image provenance and audit; human review of high-impact calls"),
    ("Finance: fraud and credit scoring", "Feature-constrained evasion of tabular models; query probing", "Fraud passes; losses; unfair denials", "Adversarial training with domain constraints; rate-limit and monitor score queries"),
    ("Security: malware, phishing, IDS", "Functionality-preserving evasion; transfer attacks", "Missed intrusions", "Adversarial training; layered and diverse detectors; red-team with adaptive attacks"),
]

# ---- 3 Data and features --------------------------------------------------------------------------------------
DATA = f"""
**Dataset.** MNIST (LeCun et al., 1998) contains 70,000 grey-scale images of hand-written digits, 28 × 28 pixels, in ten nearly balanced classes. The notebook loads the TensorFlow Datasets copy named in the brief ({S['data_source']}). The 60,000 training images are split, stratified by class, into {S['split']['train']:,} for training and {S['split']['val']:,} for validation (tuning and early stopping); the {S['split']['test']:,} test images are used only for final evaluation.

**Features.** The input is the 784 raw pixel intensities. No features are hand-engineered: convolutional filters learn strokes, edges and loops. These raw pixels are also the attack surface. Each one is a dimension the attacker can move, and with 784 of them, many small changes add up to a large change in the model's score, which is the linearity argument of Goodfellow et al. (2015). Almost all MNIST pixels are close to 0 or 1, so after clipping an attack mostly adds a faint grey haze to the black background; the digit stays easy for a person to read (Figure 1).

**Preprocessing.** Pixels are scaled to [0, 1], so ε is measured in pixel units: ε = {EPS} lets each pixel change by up to {EPS * 100:.0f}% of its range. Every adversarial image is clipped back into [0, 1], so it is still a valid image. The channel axis is kept for the convolutional layers. Data augmentation is deliberately not used, because it changes robustness on its own and would blur the comparison of defenses.
"""

# ---- 4 Methodology --------------------------------------------------------------------------------------------
METHOD = f"""
**Model building.** A baseline multilayer perceptron (one hidden layer of 128 units) reached {pct(TU['mlp_val_acc'], 2)} validation accuracy. A convolutional network (two 3 × 3 convolution layers, max-pooling, a 128-unit dense layer and dropout) was then tuned with a grid of eight settings: the number of filters (16 or 32), the dropout rate (0.25 or 0.5) and the Adam learning rate (0.001 or 0.0005), each trained for two epochs and ranked by validation accuracy (all eight results are in notebook Section 2.2). The chosen setting ({TU['chosen']}) was retrained with early stopping on validation loss ({TU['epochs_trained']} epochs) and reached {pct(TU['val_acc'], 2)} validation accuracy, cutting validation errors by {1 - cnn_err / mlp_err:.0%} relative to the perceptron. That architecture change was the real improvement: inside the grid the best and worst settings differed by only {100 * TU['grid_spread']:.2f} points ({TU['grid_spread'] * S['split']['val']:.0f} validation images), so this CNN is not sensitive to these hyperparameters on MNIST. Both networks output logits and are trained with cross-entropy from logits (Adam, batch 128).

**Attacks.** FGSM is implemented with `tf.GradientTape`: the tape records the forward pass, returns the gradient of the loss with respect to the input image, and the attack adds ε times its sign. Budgets from 0 to 0.3 are tested. As a check on every FGSM result, PGD runs 40 steps of size 0.01 from a random start, on all test images at ε = {EPS} and on the first {P['sweep_n']:,} test images at ε = 0.1, 0.2 and 0.3. Each model is always attacked with its own gradients (white-box).

**Defense 1: adversarial training.** Two defended models reuse the baseline's architecture, tuned hyperparameters and seed and train for six epochs. Each batch of 128 clean images is paired with an adversarial copy crafted on the fly against the current weights, starting from a random point within ε = {EPS_TR}, and the model trains on both halves together. *Fast FGSM training* then takes one FGSM step of 1.25 ε (Wong et al., 2020); *PGD training* takes three projected steps of 0.15, following Madry et al. (2018) with fewer steps than their 40, at roughly twice the cost. Training on a 50/50 mix of clean and adversarial images, rather than adversarial images only as in both papers, is this project's cheaper variant. Validation accuracy under PGD is logged every epoch to catch catastrophic overfitting (Wong et al., 2020). The PGD-trained model is the final defended model.

**Defense 2: gradient masking.** To reproduce the effect of defensive distillation without retraining, the "masked" model outputs softmax(100 × logits) on top of the unchanged baseline. It is the baseline plus a monotone output layer, so its predictions, and therefore its true robustness, are identical to the baseline's by construction. It is attacked three ways: naive FGSM through its probabilities with the standard clipped cross-entropy, FGSM on its logits (an adaptive attacker), and a transfer attack using FGSM images crafted on the perceptron.

**Evaluation.** Accuracy, macro-averaged precision, recall and F1, per-class F1, confusion matrices and error examples, on clean and attacked test images, for each model. Two sanity checks from the evaluation literature guard against masking: PGD must be at least as strong as FGSM, and accuracy should approach zero at a very large budget (ε = 0.5).
"""

# ---- 5 Results ------------------------------------------------------------------------------------------------
RESULTS1 = f"""
**The undefended model is fragile.** The tuned CNN classified {pct(C['baseline'], 2)} of clean test digits correctly (macro-F1 {S['macro_f1_clean']['baseline']:.3f}). FGSM at ε = {EPS} cut its accuracy to {pct(FH['baseline'])} (macro-F1 {S['macro_f1_fgsm']['baseline']:.3f}), and at ε = 0.3 to {pct(F_B[i03])}. PGD at ε = {EPS} left it at {pct(P['baseline'])}: almost every digit can be flipped. Figure 2 shows that the perturbations appear only as a faint haze and the digits remain readable. The most frequent FGSM flips were {flips}.
"""
RESULTS2 = f"""
**Adversarial training works and costs little clean accuracy.** Clean accuracy {clean_cost} ({pct(C['adv_trained'], 2)}). Under FGSM at ε = {EPS}, accuracy rose from {pct(FH['baseline'])} to {pct(FH['adv_trained'])} and macro-F1 from {S['macro_f1_fgsm']['baseline']:.3f} to {S['macro_f1_fgsm']['adv_trained']:.3f} (Table 4; Figure 3). Under PGD at the same budget it rose from {pct(P['baseline'])} to {pct(P['adv_trained'])}. The confusion matrices (Figure 4) show that the defended model's remaining errors are spread thinly instead of concentrated in a few target digits. Its weakest class under attack was the digit {worst_digit} (F1 {pf1_r[worst_digit]:.3f}).

**The cheaper defense failed in a way only PGD could reveal.** {('The fast FGSM-trained model was robust to FGSM only, the signature of catastrophic overfitting: at ε = 0.3 it kept ' + pct(FA['fgsm_0.3']) + ' accuracy under FGSM but only ' + pct(FA['pgd_0.3']) + ' under PGD, and ' + pct(FA['pgd_0.2']) + ' under PGD at ε = 0.2. Its validation PGD accuracy at ε = 0.3 stayed near zero from the first epoch (Figure 5), so it learned to beat the one-step attack it trained on rather than to classify the neighbourhood of each digit correctly. Evaluated with FGSM alone, it would have been reported as robust.') if CO else ('The fast FGSM-trained model reached ' + pct(FA['fgsm_0.3']) + ' under FGSM and ' + pct(FA['pgd_0.3']) + ' under PGD at ε = 0.3, so in this run it did not overfit to FGSM.')} The PGD-trained model did not have this gap: at ε = 0.3 it kept {pct(F_R[i03])} under FGSM and {pct(PG['adv_trained'][p03])} under PGD on the {P['sweep_n']:,}-image subset. The sanity check passed: at ε = 0.5, PGD left the defended model {pct(P['sanity_eps05_adv_trained'])} accuracy, consistent with real rather than masked robustness.

**Gradient masking only looks like a defense.** For {pct(M['zero_grad_share'])} of test images the masked model's input gradient was exactly zero in 32-bit floating point, so naive FGSM left them unchanged, and accuracy "under attack" stayed at {pct(M['fgsm_naive'])}. FGSM on the logits dropped it to {pct(M['fgsm_logits'])}, the undefended baseline's accuracy (identical by construction, since the predictions are the same), and the black-box transfer attack from the perceptron, which needs no gradients from the target at all, dropped it to {pct(M['transfer_from_mlp'])} (Figure 3, right). A tester who ran only the naive attack would have reported a robust model.
"""
RES_ROWS = [
    ("Clean accuracy", pct(C["baseline"], 2), pct(C["adv_trained"], 2), pct(M["clean"], 2)),
    ("Clean macro precision / recall", "{:.3f} / {:.3f}".format(*S["macro_pr_clean"]["baseline"]), "{:.3f} / {:.3f}".format(*S["macro_pr_clean"]["adv_trained"]), "same as baseline"),
    ("Clean macro-F1", f"{S['macro_f1_clean']['baseline']:.3f}", f"{S['macro_f1_clean']['adv_trained']:.3f}", "same as baseline"),
    (f"FGSM ε = {EPS} accuracy", pct(FH["baseline"]), pct(FH["adv_trained"]), f"{pct(M['fgsm_naive'])} naive / {pct(M['fgsm_logits'])} adaptive"),
    (f"FGSM ε = {EPS} macro precision / recall", "{:.3f} / {:.3f}".format(*S["macro_pr_fgsm"]["baseline"]), "{:.3f} / {:.3f}".format(*S["macro_pr_fgsm"]["adv_trained"]), "n/a"),
    (f"FGSM ε = {EPS} macro-F1", f"{S['macro_f1_fgsm']['baseline']:.3f}", f"{S['macro_f1_fgsm']['adv_trained']:.3f}", "n/a"),
    ("FGSM ε = 0.3 accuracy", pct(F_B[i03]), pct(F_R[i03]), "n/a"),
    (f"PGD-40 ε = {EPS} accuracy", pct(P["baseline"]), pct(P["adv_trained"]), "n/a"),
    (f"PGD-40 ε = 0.3 accuracy (n = {P['sweep_n']:,})", pct(PG["baseline"][p03]), pct(PG["adv_trained"][p03]), "n/a"),
    (f"Errors under FGSM ε = {EPS} (of 10,000)", f"{ERR['fgsm_baseline']:,}", f"{ERR['fgsm_adv_trained']:,}", "n/a"),
]
GRID_ROWS = [(f"{g['filters']}/{2 * g['filters']}", g["dropout"], f"{g['lr']:g}", f"{g['params']:,}", pct(g["val_acc"], 2), f"{g['val_loss']:.4f}")
             for g in TU["grid"]]

# ---- 6 Ethics -------------------------------------------------------------------------------------------------
ETHICS = f"""
**False positives and false negatives.** An evasion attack is built to manufacture false negatives: malware scored benign, a fraudulent payment approved, a tumour missed. A defense that cuts them by raising false positives moves the harm instead of removing it: analysts chase false alarms, legitimate customers are blocked, and alert fatigue hides the next real attack. In this lab the attack hit some classes far harder than others: under FGSM the baseline's recall for the digit {low_d} fell to {pct(S['recall_fgsm_baseline'][low_d])}, so almost every one became a false negative, while PGD training raised that digit's F1 to {pf1_r[low_d]:.3f}. Adversarial training changed clean accuracy by {clean_delta:+.2f} points, but the robustness–accuracy trade-off can be much larger on harder data (Tsipras et al., 2019). The operating threshold should therefore be re-tuned after a defense is added, and both error rates reported per class, as Section 7 of the notebook does, so a defense that protects most classes while abandoning one is visible.

**Privacy.** Robustness and privacy can pull against each other. Song et al. (2019) found that adversarially trained models are more exposed to membership inference, which reveals whether a person's record was in the training set, because they fit a neighbourhood around every training point. For medical and financial data, robustness should be assessed together with privacy, for example by combining training with differential privacy and returning labels rather than full confidence scores from public APIs.

**Honest claims and dual use.** The gradient-masking result is an ethical point as much as a technical one: publishing a robustness claim tested only with a weak or non-adaptive attack misleads the people who rely on the model. Every claim should state its threat model (attack, budget, knowledge). The same code that evaluates a model can attack one, so adversarial testing belongs only on systems one is authorized to test, with responsible disclosure of what is found.
"""

# ---- 7 Reproducibility, limitations, conclusion ---------------------------------------------------------------
REPRO = f"""
The notebook runs end to end in Google Colab (*Runtime → Run all*) or locally. `requirements.txt` pins the tested versions (TensorFlow {S['versions']['tensorflow']}, Python {S['versions']['python']}), and `README.md` gives the setup steps. Every random step uses seed 42, the notebook prints package versions, and its last cell prints a JSON summary of every number in this report; the report's numbers, tables and figures are read from that output. The submitted run took {S['runtime_min']} minutes on a laptop CPU. GPU kernels are not bit-for-bit deterministic, so a GPU re-run can differ in the last decimal places.

**Limitations.** MNIST is small, clean and nearly binary, which makes it easier to defend than natural images or security data. The attacks are white-box L∞ attacks; feature-constrained attacks on tabular or malware data (Cartella et al., 2021) need domain-specific constraints. PGD robustness was measured with one attack configuration and no restarts, so it is an upper bound on true robust accuracy.
"""
CONCLUSION = f"""
An AI system's clean accuracy says little about its security. The tuned MNIST classifier was right {pct(C['baseline'], 1)} of the time, yet a perturbation a person barely notices cut it to {pct(FH['baseline'])} with one gradient step and to {pct(P['baseline'])} with forty. PGD-based adversarial training was the defense that worked, raising accuracy under the same attacks to {pct(FH['adv_trained'])} and {pct(P['adv_trained'])} at almost no clean cost{', while the cheaper one-step version was robust to FGSM only' if CO else ''}. Gradient masking gave a model that looked {pct(M['fgsm_naive'])} robust and was in fact as weak as the undefended one. For healthcare, finance and security teams, three practices follow: train against the attacks that matter, test with adaptive and iterative attacks before claiming robustness, and report the threat model with every number.
"""

REFS = [
    "Athalye, A., Carlini, N., &amp; Wagner, D. (2018). Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. In <i>Proceedings of the 35th International Conference on Machine Learning</i> (Vol. 80, pp. 274–283). PMLR. https://proceedings.mlr.press/v80/athalye18a.html",
    "Carlini, N., &amp; Wagner, D. (2017). Towards evaluating the robustness of neural networks. In <i>2017 IEEE Symposium on Security and Privacy</i> (pp. 39–57). IEEE. https://doi.org/10.1109/SP.2017.49",
    "Cartella, F., Anunciacao, O., Funabiki, Y., Yamaguchi, D., Akishita, T., &amp; Elshocht, O. (2021). Adversarial attacks for tabular data: Application to fraud detection and imbalanced data. In <i>Proceedings of the Workshop on Artificial Intelligence Safety 2021 (SafeAI 2021)</i> (CEUR Workshop Proceedings, Vol. 2808). https://ceur-ws.org/Vol-2808/Paper_4.pdf",
    "Cohen, J. M., Rosenfeld, E., &amp; Kolter, J. Z. (2019). Certified adversarial robustness via randomized smoothing. In <i>Proceedings of the 36th International Conference on Machine Learning</i> (Vol. 97, pp. 1310–1320). PMLR. https://proceedings.mlr.press/v97/cohen19c.html",
    "Eykholt, K., Evtimov, I., Fernandes, E., Li, B., Rahmati, A., Xiao, C., Prakash, A., Kohno, T., &amp; Song, D. (2018). Robust physical-world attacks on deep learning visual classification. In <i>2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition</i> (pp. 1625–1634). IEEE. https://doi.org/10.1109/CVPR.2018.00175",
    "Finlayson, S. G., Bowers, J. D., Ito, J., Zittrain, J. L., Beam, A. L., &amp; Kohane, I. S. (2019). Adversarial attacks on medical machine learning. <i>Science, 363</i>(6433), 1287–1289. https://doi.org/10.1126/science.aaw4399",
    "Finlayson, S. G., Chung, H. W., Kohane, I. S., &amp; Beam, A. L. (2018). <i>Adversarial attacks against medical deep learning systems</i> [Preprint]. arXiv. https://arxiv.org/abs/1804.05296",
    "Goodfellow, I. J., Shlens, J., &amp; Szegedy, C. (2015). Explaining and harnessing adversarial examples. <i>3rd International Conference on Learning Representations (ICLR 2015)</i>. https://arxiv.org/abs/1412.6572",
    "Kurakin, A., Goodfellow, I., &amp; Bengio, S. (2017). Adversarial examples in the physical world. <i>5th International Conference on Learning Representations (ICLR 2017), Workshop Track</i>. https://arxiv.org/abs/1607.02533",
    "LeCun, Y., Bottou, L., Bengio, Y., &amp; Haffner, P. (1998). Gradient-based learning applied to document recognition. <i>Proceedings of the IEEE, 86</i>(11), 2278–2324. https://doi.org/10.1109/5.726791",
    "Madry, A., Makelov, A., Schmidt, L., Tsipras, D., &amp; Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. <i>6th International Conference on Learning Representations (ICLR 2018)</i>. https://arxiv.org/abs/1706.06083",
    "Papernot, N., McDaniel, P., Goodfellow, I., Jha, S., Celik, Z. B., &amp; Swami, A. (2017). Practical black-box attacks against machine learning. In <i>Proceedings of the 2017 ACM on Asia Conference on Computer and Communications Security</i> (pp. 506–519). ACM. https://doi.org/10.1145/3052973.3053009",
    "Papernot, N., McDaniel, P., Wu, X., Jha, S., &amp; Swami, A. (2016). Distillation as a defense to adversarial perturbations against deep neural networks. In <i>2016 IEEE Symposium on Security and Privacy</i> (pp. 582–597). IEEE. https://doi.org/10.1109/SP.2016.41",
    "Song, L., Shokri, R., &amp; Mittal, P. (2019). Privacy risks of securing machine learning models against adversarial examples. In <i>Proceedings of the 2019 ACM SIGSAC Conference on Computer and Communications Security</i> (pp. 241–257). ACM. https://doi.org/10.1145/3319535.3354211",
    "Szegedy, C., Zaremba, W., Sutskever, I., Bruna, J., Erhan, D., Goodfellow, I., &amp; Fergus, R. (2014). Intriguing properties of neural networks. <i>2nd International Conference on Learning Representations (ICLR 2014)</i>. https://arxiv.org/abs/1312.6199",
    "Tsipras, D., Santurkar, S., Engstrom, L., Turner, A., &amp; Madry, A. (2019). Robustness may be at odds with accuracy. <i>7th International Conference on Learning Representations (ICLR 2019)</i>. https://arxiv.org/abs/1805.12152",
    "Vassilev, A., Oprea, A., Fordyce, A., Anderson, H., Davies, X., &amp; Hamin, M. (2025). <i>Adversarial machine learning: A taxonomy and terminology of attacks and mitigations</i> (NIST AI 100-2e2025). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.AI.100-2e2025",
    "Wong, E., Rice, L., &amp; Kolter, J. Z. (2020). Fast is better than free: Revisiting adversarial training. <i>8th International Conference on Learning Representations (ICLR 2020)</i>. https://arxiv.org/abs/2001.03994",
]


def words():
    text = " ".join([PROBLEM, ATTACKS, DEFENSES, CASES, DATA, METHOD, RESULTS1, RESULTS2, ETHICS, REPRO, CONCLUSION] + GOALS)
    return len(re.findall(r"\S+", re.sub(r"[*]", "", text)))


def build():
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title><style>
@page {{ size: letter; margin: 0.8in 0.85in 0.8in;
        @bottom-center {{ content: counter(page); font: 9pt Georgia, serif; color: #555; }} }}
html {{ font: 10.3pt/1.36 Georgia, "Times New Roman", serif; color: #111; }}
body {{ margin: 0; }}
h1.title {{ font: bold 17pt/1.25 Georgia, serif; margin: 0 0 4pt; color: #0F1B2D; }}
.byline {{ font-size: 9.5pt; color: #444; margin: 0 0 10pt; padding-bottom: 8pt; border-bottom: 1.5px solid #0F1B2D; }}
h2 {{ font: bold 12.5pt Georgia, serif; color: #0F1B2D; margin: 12pt 0 4pt; break-after: avoid; }}
h3 {{ font: bold italic 10.5pt Georgia, serif; margin: 8pt 0 3pt; break-after: avoid; }}
p {{ margin: 0 0 6pt; text-align: justify; hyphens: auto; }}
code {{ font-family: Menlo, Consolas, monospace; font-size: 8.8pt; }}
ul {{ margin: 0 0 6pt 16pt; padding: 0; }} li {{ margin-bottom: 2pt; }}
.fig {{ break-inside: avoid; margin: 6pt 0 9pt; }}
.tbl {{ break-inside: auto; margin: 6pt 0 9pt; }} tr {{ break-inside: avoid; }} .cap {{ break-after: avoid; }}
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
<h3>2.1 Adversarial attacks and their impact</h3>
{paras(ATTACKS)}
{table(1, "Evasion Attack Methods Compared", ["Attack", "Attacker knowledge", "Cost", "Strength", "Significance"], ATTACK_ROWS)}
<h3>2.2 Defense strategies and their effectiveness</h3>
{paras(DEFENSES)}
{table(2, "Defense Strategies Compared", ["Defense", "Mechanism", "Effectiveness against adaptive attacks", "Cost", "Verdict"], DEF_ROWS,
       "Effectiveness ratings are this report's synthesis of the cited studies, not a single benchmark.")}
<h3>2.3 Case studies: healthcare and finance</h3>
{paras(CASES)}
{table(3, "Adversarial Threats and Recommended Defenses by Industry", ["Industry and system", "Attack", "Impact", "Recommended defenses"], CASE_ROWS)}

<h2>3. Data and Features</h2>
{paras(DATA)}
{figure(1, "MNIST Digits, Class Means, Class Balance and Pixel Intensities", "fig_data", "Training split. Almost all pixels lie near 0 or 1, which shapes what an L∞ attack can change.", "72%")}

<h2>4. Methodology</h2>
{paras(METHOD)}

<h2>5. Results: Pre-Defense vs Post-Defense</h2>
{paras(RESULTS1)}
{figure(2, f"FGSM Error Examples at ε = {EPS}", "fig_fgsm_examples", "Top: clean digits the baseline classifies correctly. Middle: the FGSM perturbation (red brighter, blue darker). Bottom: the adversarial image and the baseline's wrong prediction.", "72%")}
{table(4, "Baseline, Adversarially Trained and Gradient-Masked Models on the 10,000 Test Images", ["Metric", "Baseline CNN", "PGD adversarially trained", "Gradient-masked"], RES_ROWS,
       "Each model is attacked with its own gradients. 'Naive' FGSM attacks the masked model through its saturated probabilities; 'adaptive' attacks its logits.")}
{paras(RESULTS2)}
{figure(3, "Accuracy Under Attack and the Gradient-Masking Trap", "fig_robustness", f"Left: FGSM on all 10,000 test images; PGD-40 on the first {P['sweep_n']:,}. Right: the masked model under three attacks at ε = {EPS}.", "86%")}
{figure(4, "Confusion Matrices Before and After the Defense", "fig_confusion", f"10,000 test images; FGSM at ε = {EPS}. Log colour scale; counts printed in each cell.", "100%")}
{figure(5, "Validation Accuracy During Fast FGSM and PGD Adversarial Training", "fig_training", "1,000 validation images per epoch, ε = 0.3. A model whose FGSM accuracy rises while PGD accuracy stays low has overfitted to the one-step attack.", "66%")}

<h2>6. Ethics: Errors, Privacy and Honest Claims</h2>
{paras(ETHICS)}

<h2>7. Reproducibility and Limitations</h2>
{paras(REPRO)}

<h2>8. Conclusion</h2>
{paras(CONCLUSION)}

<section class="refs"><h2>References</h2>
{"".join(f"<p>{r}</p>" for r in REFS)}
</section>
</body></html>"""


def main():
    page = HERE / "Capstone15_Report.html"
    page.write_text(build(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={OUT_PDF}", page.as_uri()], check=True, capture_output=True)
    print(f"Source notebook: {NOTEBOOK.name}\nBody words: {words()}\nWrote {OUT_PDF}")


if __name__ == "__main__":
    main()
