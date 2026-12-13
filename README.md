# Artificial Intelligence for Cybersecurity

Hands-on labs, decks and two capstones from **AAI6680: AI for Cybersecurity** at Northeastern University (Fall 2026, complete). Each module applies statistical and machine-learning methods to a real security problem, building both the defence and the attack, and then reports what works, what fails and why.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Google Colab](https://img.shields.io/badge/Runs%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)

**Follow-on project:** [ai-security-pipeline](https://github.com/Ruthvik-Bandari/ai-security-pipeline) joins these techniques into one installable package, CLI and dashboard: intrusion detection, adversarial robustness, federated learning with differential privacy, log forensics with chain of custody, and governance, all on one use case.

## Modules

| # | Topic | What I built | Headline result |
|---|---|---|---|
| 1 | [Network intrusion detection](module-01-intrusion-detection/) | An unsupervised anomaly-detection IDS on CIC-IDS-2017 (2.8M flows), using a Gaussian and a Gaussian Mixture density model trained on benign traffic only | ROC-AUC **0.966**, PR-AUC **0.930**; catches 7/14 attack families at >90% recall without seeing a single attack |
| 2 | [Classical encryption & cryptanalysis](module-02-classical-encryption/) | Caesar and substitution ciphers, plus an automated chi-squared breaker, frequency analysis and a known-plaintext attack | Breaks Caesar with **100%** accuracy from 50 letters; recovers **89.4%** of a substitution ciphertext without brute force |
| 2 | [CIA triad threat analysis](module-02-cia-triad-analysis/) | A 7-slide analysis of the 2026 Nexus / IDScan.net breach (153M+ driver's licenses advertised), mapped to the CIA triad, with an AI egress anomaly-detection control | Traces the year-long leak to confidentiality loss and shows why per-account baselines (UEBA) beat per-flow models for slow exfiltration |
| 3 | [Autoencoder intrusion detection](module-03-autoencoder-ids/) | A dense autoencoder (37→20→10→20→37) trained on normal NSL-KDD traffic only, compared against Isolation Forest with per-attack-type analysis | ROC-AUC **0.958**, F1 **0.833**; detects 66.5% of attack records from types never seen in training |
| 3 | [AI industry transformation research](module-03-industry-transformation/) | A 10-slide leadership briefing on AI-driven threat detection and threat intelligence (Microsoft, CrowdStrike, Palo Alto, SentinelOne, Splunk), with a native ROI chart | Extensive security AI linked to **$1.9M** lower breach costs and **80** fewer days (IBM, 2025) |
| 4 | [Credit card fraud detection](module-04-fraud-detection/) | SMOTE-in-the-folds pipeline with tuned logistic regression, random forest and XGBoost, a soft-voting ensemble, a fraud dashboard, threat intelligence report and real-time scoring with uncertainty bands | Ensemble PR-AUC **0.829**, catching 76 of 95 test frauds with 8 false alarms in 56,746 transactions |
| 4 | [AI threat detection system](module-04-threat-detection/) | A Random Forest ensemble on NSL-KDD and a 9-slide deck on catching denial-of-service attacks, with a reality check on unseen attack types | **99.90%** held-out accuracy but **76.7%** on the official test set, a gap that argues for pairing supervised and anomaly detection |
| 5 | [Phishing detection with NLP](module-05-phishing-detection/) | A stacked phishing classifier (text, URL and metadata specialists) on Enron mail plus synthetic phishing, with 29 engineered features, NLTK preprocessing and a threat-intelligence dashboard, then tested on 1,000 real phishing emails | PR-AUC **1.000** on synthetic test data but **0.0%** of real phishing caught: a documented case of a model learning templates, not phishing |
| 5 | [Phishing Detective deck](module-05-email-analyzer/) | A 10-slide deck and Colab notebook: logistic regression that gives every email a safety score | **98.8%** accuracy on 3,500 unseen emails, **98.1%** of phishing caught, 17 false alarms |
| 6 | [Adversarial attacks on an IDS](module-06-adversarial-lab/) | FGSM attacks (targeted and untargeted) on an MLP intrusion detector trained on CIC-IDS-2017, transfer to other models, and adversarial-training and ensemble defenses | Targeted FGSM at ε = 0.1 hid **93.8%** of detected attacks; adversarial training cut that to **3.9%** at the cost of clean accuracy (96.7% → 91.8%) |
| 6 | [Adversarial attack analysis deck](module-06-adversarial-attacks/) | A 7-slide analysis of three real attacks (tape on a speed sign, a US$25M deepfake video call, prompt injection in Microsoft 365 Copilot) and the defenses companies use | Maps each case to evasion, deepfake or prompt-injection risk and the matching defense |
| 7 | [Capstone: AI phishing email detector](capstone-07-phishing/) | An end-to-end detector on 43,512 cleaned emails: text, URL and header features, threshold tuning, cross-corpus checks, adversarial evasion tests and a `predict_phishing()` function | F1 **0.992**; tuned threshold cuts false positives from 28 to **9**; a layered ensemble holds **72.1%** detection under a good-word attack |
| 8 | [Evasion attacks: FGSM, PGD and C&W](module-08-evasion-lab/) | Three attacks on an MNIST CNN and a fine-tuned ResNet-18 on CIFAR-10, transfer tests, and PGD adversarial training | PGD at ε = 0.01 cut CIFAR-10 accuracy from 93.5% to **1.4%**; adversarial training raised MNIST PGD accuracy at ε = 0.3 from 0.0% to **83.5%** |
| 8 | [Real-world adversarial attacks deck](module-08-adversarial-attacks/) | A 10-slide risk assessment of documented attacks across industries (MITRE ATLAS cases), with a risk matrix and anomaly-detection defenses | Ranks evasion as the most common vector and finance, security tools and healthcare as most exposed |
| 9 | [Adversarial training on Fashion-MNIST](module-09-adversarial-training-lab/) | A baseline CNN attacked with FGSM, then retrained on 50% clean and 50% on-the-fly FGSM batches, evaluated at four attack strengths with a PGD check for gradient masking | FGSM accuracy at ε = 0.1 rose from 8.2% to **86.3%**, but PGD cut the robust model to **10.8%**, exposing gradient masking |
| 9 | [Adversarial defense strategies deck](module-09-adversarial-defenses/) | A 10-slide review of defenses at Google, Microsoft, Meta and Tesla, their costs, certified defenses and detection, the EU AI Act, a strategy chart and a risk matrix | Contrasts benchmark claims with field evidence and the cost of robust training (about 6.9× the training time) |
| 10 | [Federated learning on MNIST](module-10-federated-lab/) | FedAvg across five non-IID clients (two digits each) with private data, a parameters-only message audit, centralized and IID comparisons, and a privacy-utility analysis | **81.6%** federated vs **98.1%** centralized; the IID reference reached **97.3%**, so most of the gap comes from the non-IID split |
| 10 | [Privacy and AI ethics deck](module-10-privacy-ethics/) | A 10-slide analysis of privacy regulation in security monitoring (Amazon France Logistique, Microsoft Purview, Rite Aid), bias, governance, transparency and a compliance framework chart | Shows how GDPR and FTC enforcement shape privacy-by-design choices in AI security tools |
| 11 | [Differential privacy for income prediction](module-11-differential-privacy-lab/) | Laplace input perturbation and from-scratch DP-SGD (per-example clipping, Poisson sampling, a Rényi-DP accountant checked against Google's dp-accounting) on Adult Income at ε = 0.1–2, tested with membership inference, linkage and differencing attacks | DP-SGD kept **84.1%** accuracy at ε = 0.5 against **84.9%** without privacy; Laplace noise on numeric columns alone left **12.6–15.4%** of people re-identifiable through the categorical columns |
| 11 | [Privacy-preserving AI deck](module-11-privacy-preserving-ai/) | A 10-slide analysis of federated learning, differential privacy and homomorphic encryption against cross-bank payment fraud (Swift, BIS Project Aurora, Chrome RAPPOR, Edge Password Monitor), with a privacy vs performance vs cost matrix | Privacy-preserving collaboration cut false alerts **40–80%** in Aurora's benchmark; the most private setup gained least |
| 12 | [Federated learning with secure aggregation](module-12-federated-lab/) | FedAvg across five non-IID MNIST clients with simulated pairwise-mask secure aggregation, an IID control, centralized and local-only baselines, and a noise-level privacy-utility sweep | **82.9%** federated vs **98.1%** centralized (IID **97.2%**); secure aggregation matched plain FedAvg to 3×10⁻⁸ while each masked update correlated r ≈ 0 with the true one |
| 12 | [Bias, transparency and accountability deck](module-12-ai-ethics-governance/) | A 10-slide governance review of bias in face recognition, fraud and threat models, explainable detection, accountability mechanisms and sector regulation, with an Ethical Framework Assessment Chart | UK police face-recognition trial: 22 Black subjects vs 3 White subjects got false alerts at threshold 0.56; at 0.60 the gap between groups was no longer significant |
| 13 | [Apache log forensics](module-13-log-forensics-lab/) | A year of web-server access logs (2019, 490,720 requests) parsed with a chain-of-custody hash log, signature rules mapped to OWASP/MITRE ATT&CK, brute-force and burst detection, an Isolation Forest second opinion, sessionized attack timeline, impact analysis and IP geolocation | **28,943** attack requests (5.9%) from **6,086** IPs; 20% of attack traffic claimed to be a search-engine crawler; no sign of successful compromise |
| 13 | [AI in digital forensics deck](module-13-ai-digital-forensics/) | A 10-slide review of AI forensic tools (file-fragment typing, LLM-assisted malware and timeline analysis), admissibility and evidence challenges, with an AI forensics capability assessment matrix | FiFTy CNN typed file fragments at 77.5% accuracy across 75 types vs 69% for the prior best tool |
| 15 | [Capstone: critical vulnerabilities of AI systems](capstone-15-adversarial-robustness/) | A research report, deck and TensorFlow notebook on evasion attacks and defenses: a tuned MNIST CNN attacked with FGSM and PGD, defended with fast-FGSM and PGD adversarial training, and a gradient-masking trap exposed with logit and transfer attacks | FGSM at ε = 0.2 cut accuracy from 99.0% to **45.6%**; PGD training held **96.3%** (FGSM) and **95.2%** (PGD-40) with no clean-accuracy loss, while a masked model that looked 98.5% robust was really at 45.6% |

Lab folders contain the executed notebook and an APA report built from its outputs; deck folders contain the slides as .pptx and PDF with the script that generates them. Every folder has a README with its results and how to run or rebuild the work.

## Repository layout

Each lab follows the same pattern:

```
module-NN-<lab-name>/
├── Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb        # executed Colab notebook (all outputs saved)
├── Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf   # APA 7 report, numbers read from the notebook
├── build_notebook.py                             # generates the notebook
└── report/build_apa_report.py                    # builds the report from the executed notebook

module-NN-<deck-name>/
├── Bandari_Ruthvik_Nath_ModuleN_<Title>.pptx / .pdf
└── build_deck.py                                 # generates the deck
```

Modules 1 and 2 and the capstones use their own file names, the Module 4 and 5 deck folders also hold a notebook, and `requirements.txt` at the root is the shared environment.

## Getting started

Every notebook runs on **Google Colab** without changes: open it and choose *Runtime → Run all*.

To run locally:

```bash
git clone https://github.com/Ruthvik-Bandari/ArtificialIntelligence-for-Cybersecurity.git
cd ArtificialIntelligence-for-Cybersecurity
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Capstone 15 pins its own environment in [`capstone-15-adversarial-robustness/requirements.txt`](capstone-15-adversarial-robustness/requirements.txt).

Large datasets are not committed. Each module's README explains where to download them.

## Skills demonstrated

- **Security ML:** unsupervised anomaly detection (density models, autoencoders), supervised detection of intrusions, fraud and phishing, threshold selection under class imbalance, and per-attack-family evaluation
- **Adversarial ML:** FGSM, PGD and C&W attacks, transfer attacks, adversarial training (FGSM and PGD), ensembles, and checks for gradient masking and catastrophic overfitting
- **Privacy-preserving ML:** federated learning (FedAvg) with non-IID clients, differential privacy (Laplace mechanism, DP-SGD with Rényi-DP accounting), and privacy attacks (membership inference, linkage, differencing)
- **Digital forensics:** log parsing and normalization, chain of custody with SHA-256 hashing, signature and statistical attack detection mapped to MITRE ATT&CK, sessionized timelines and IOC extraction
- **Cryptanalysis:** frequency analysis, chi-squared scoring, pattern and known-plaintext attacks, and key-space analysis
- **Data engineering:** data-quality audits, leakage-free preprocessing, and reproducible seeded experiments
- **Threat analysis:** CIA triad impact assessment of real incidents, risk matrices, AI regulation and ethics (GDPR, EU AI Act), and control recommendations grounded in current practice
- **Communication:** technical reports, security comparison tables, and presentation decks

## Academic integrity

This is my own coursework, shared as a portfolio. If you are taking a similar course, please use it for learning, not for submission.

## Author

**Ruthvik Nath Bandari**, Northeastern University
GitHub: [@Ruthvik-Bandari](https://github.com/Ruthvik-Bandari)
