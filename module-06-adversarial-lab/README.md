# Module 6: Adversarial Attacks and Defenses for a Neural-Network IDS

A multilayer perceptron (MLP) intrusion detector trained on **CIC-IDS-2017** network flows, attacked with the Fast Gradient Sign Method (FGSM), and then defended with adversarial training, ensembles, feature squeezing and gradient masking.

**Notebook:** [`Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb`](Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb). The filename is the one the assignment brief specifies.
**Report (PDF, APA 7):** [`Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf`](Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf)

## Pipeline

1. **Data:** 2,830,743 flows from a public Kaggle mirror of the eight official CIC-IDS-2017 CSV files. After removing 2,867 rows with infinite or missing values and 329,896 duplicates, a working sample of 107,890 flows (60,000 benign, up to 6,000 per attack type, all flows of the rare types) covers 14 attack types with 69 features, split 70/30.
2. **Scaling:** a signed log, then min-max scaling to [0, 1] fitted on training data only, so ε = 0.1 lets each feature move by up to 10% of its range.
3. **Baseline IDS:** an MLP (128 and 64 hidden units) with class weights, classifying each flow as benign or one of the 14 attack types.
4. **Attacks:** untargeted and targeted-to-benign FGSM at ε = 0.01, 0.1 and 0.3; per-attack-type vulnerability; transfer to a deeper MLP, logistic regression and a random forest; and the minimum ε that hides each detected attack flow.
5. **Defenses:** adversarial training on half-clean, half-FGSM batches; a majority-vote ensemble of two adversarially trained MLPs and a random forest trained on adversarial flows; feature squeezing to 8 levels; and gradient masking, re-attacked with BPDA.
6. **Report:** a security evaluation with deployment recommendations.

## Key results

| | Result |
|---|---|
| Baseline on clean traffic | 96.7% accuracy, macro-F1 0.80, 99.7% of attacks detected, 3.7% false alarms |
| Targeted FGSM, share of detected attacks hidden | 1.2% at ε = 0.01, **93.8%** at ε = 0.1, 98.4% at ε = 0.3 |
| Minimum ε | Median 0.050 per flow; web brute force and XSS most fragile (median 0.032), DoS Hulk most resistant (0.100) |
| Transfer at ε = 0.1 | Hid 91.5% of attacks from a deeper MLP and 100.0% from a random forest |

| Defense (evasion at ε = 0.1) | Evasion | Clean accuracy | False alarms |
|---|---|---|---|
| None (baseline MLP) | 93.8% | 96.7% | 3.7% |
| Adversarial training | **3.9%** | 91.8% | 11.6% |
| Hardened ensemble (2 adversarial MLPs + adversarial forest) | 4.8% | 93.6% | 8.8% |
| Feature squeezing | 95.4% | 96.7% | 3.9% |
| Gradient masking, naive FGSM / BPDA | 0.0% / 97.7% | 96.7% | 3.9% |

**Takeaway:** adversarial training gave the only real gain, at a cost in clean accuracy and false alarms. Gradient masking looked perfect until BPDA broke it. FGSM here could change any feature, including derived statistics, so these numbers are an upper bound on fragility on the wire.

## Run it

**Google Colab:** upload the notebook and choose *Runtime → Run all*. A CPU is enough and the run takes about 5–10 minutes. The dataset downloads with `kagglehub` (`chethuhn/network-intrusion-dataset`), because the official CIC download now requires registration.

**Locally:** install the root [`requirements.txt`](../requirements.txt), which covers every package this lab needs.

**Rebuild the report** from any executed copy of the notebook:
```bash
python report/build_apa_report.py path/to/executed_notebook.ipynb
```
Every number and figure in the PDF comes from that notebook's outputs.
