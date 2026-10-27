# Capstone 7: AI Phishing Email Detection System

Ruthvik Nath Bandari · AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD · October 27, 2026

A phishing email detector built end to end. It covers:
- data cleaning, plus text, URL and header features;
- a TF-IDF + logistic regression baseline, cross-validated tuning and an algorithm comparison;
- precision-recall threshold tuning to limit false positives;
- test evaluation with error examples and a cross-corpus check;
- adversarial evasion tests against adversarial training and ensemble defenses;
- a `predict_phishing()` deployment function.

## Files

| File | What it is |
|---|---|
| `Bandari_Ruthvik_Nath_Capstone7_Report.pdf` | Research report: problem, literature review, data and features, ethics, model, evaluation, reproducibility, conclusion |
| `Bandari_Ruthvik_Nath_Capstone7_Notebook.ipynb` | Google Colab notebook, executed (all outputs saved) |
| `Bandari_Ruthvik_Nath_Capstone7_Notebook.html` | HTML export of the executed notebook |
| `Bandari_Ruthvik_Nath_Capstone7_Slides.pdf` / `.pptx` | Presentation (8 slides) |
| `requirements.txt` | Python packages and tested version ranges |
| `README.md` | This file |

## Dataset

Phishing Email Dataset, Alam (2024), Kaggle, CC BY-SA 4.0:
<https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset>

The notebook downloads the dataset itself with `kagglehub`, with no Kaggle login. It uses the four corpora that keep sender, subject, body and URL fields: CEAS 2008, Nazario, Nigerian Fraud and SpamAssassin, 49,860 emails in total. After cleaning and de-duplication 43,512 remain.

## How to run

**Google Colab (recommended).**
1. Open colab.research.google.com.
2. File → Upload notebook, then choose `Bandari_Ruthvik_Nath_Capstone7_Notebook.ipynb`.
3. Runtime → Run all.

A CPU runtime is enough and the run takes about 5–10 minutes. Colab already provides every package.

**Locally** (Python 3.10 or newer; the submitted run used 3.13):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter nbconvert --to notebook --execute Bandari_Ruthvik_Nath_Capstone7_Notebook.ipynb --output run.ipynb
```

Every random step uses seed 42. Section 0 of the notebook prints the exact package versions of the run, and the last cell prints a JSON summary of all results to compare against the report. The run writes the figures to `figures/` and the trained model to `phishing_detector.joblib`.

## Using the detector

```python
result = predict_phishing(email_text="Your account is locked. Verify at http://192.168.4.20/login now",
                          subject="Your account has been suspended", sender="security@bank-alerts.top")
# {'probability': ..., 'is_phishing': True, 'threshold': 0.896, 'raised_score_most': [...], 'warnings': [...]}
```

The function validates its inputs and truncates very long emails. On bad input it returns an `error` field instead of raising.

## Headline results (submitted Colab run)

These are test-set figures (6,527 emails) unless stated otherwise.

| | Precision | Recall | F1 | False positives | Missed phishing |
|---|---|---|---|---|---|
| Baseline (TF-IDF + LR), threshold 0.5 | 0.988 | 0.988 | 0.988 | 39 | 42 |
| Full model, threshold 0.5 | 0.992 | 0.992 | 0.992 | 28 | 26 |
| Full model, tuned threshold 0.90 | 0.997 | 0.971 | 0.984 | 9 | 98 |

- **Threshold tuning:** the threshold was chosen on validation as the one that keeps the most recall while flagging at most 0.25% of legitimate mail. On the test set this cut false positives from 28 to 9, while missed phishing rose from 26 to 98.
- **Generalization:** when the model is retrained without the Nazario corpus, it catches only 22.5% of Nazario phishing at the tuned threshold. Much of the in-distribution score comes from corpus style.
- **Adversarial robustness, good-word attack** (appending legitimate-sounding words):
  - It cuts detection to 10.5%.
  - Adversarial training does not help on unseen words (8.6%).
  - The layered ensemble (text model OR URL/header model) holds at 72.1%.
