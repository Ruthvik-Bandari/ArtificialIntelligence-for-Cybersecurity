# Module 5 Assignment: AI System to Analyze Email (Phishing Detective)

A logistic regression phishing detector that gives every email a safety score from 0 to 100, and a 10-slide deck that presents it.

**Slides (PDF):** [`Bandari_Ruthvik_Nath_Module5_Phishing_Detective.pdf`](Bandari_Ruthvik_Nath_Module5_Phishing_Detective.pdf)
**Slides (PowerPoint, with speaker notes):** [`Bandari_Ruthvik_Nath_Module5_Phishing_Detective.pptx`](Bandari_Ruthvik_Nath_Module5_Phishing_Detective.pptx)
**Notebook (Colab):** [`Ruthvik_Nath_Bandari_Phishing_Detective.ipynb`](Ruthvik_Nath_Bandari_Phishing_Detective.ipynb)

## What it covers

1. **Title:** an AI system that scores every email.
2. **The threat:** phishing and business email compromise, with 2025 FBI complaint and loss figures.
3. **Approach:** load, clean, extract features, train and test, score; logistic regression as the main model, a 300-tree random forest for comparison, and anomaly detection as a safety net (Parisi, 2019, Chapters 3 and 5).
4. **Data:** how phishing differs from normal email in the cleaned dataset.
5. **Model accuracy** on held-out emails.
6. **Dangerous patterns:** the words and phrases with the largest phishing weights.
7. **Security demo:** safety scores for five emails written for the test.
8. **Current trend:** AI-written phishing and how to mitigate it.
9. **Security report and reflection.**
10. **References** (APA 7).

## Key findings

| | Result |
|---|---|
| Data | Kaggle *Phishing Email Detection* (Cyber Cop, 2023): 18,650 emails, 17,497 after dropping missing, placeholder and duplicate texts; stratified 80/20 split into 13,997 training and 3,500 test emails |
| Logistic regression (test set) | **98.8%** accuracy; **98.1%** of phishing caught (1,280 of 1,305); 17 of 2,195 safe emails wrongly flagged |
| Random forest (test set) | 97.5% accuracy |
| Phishing vs normal, per email | 5.3× as many exclamation marks, 3.9× as many money or prize terms, 2.0× as many requests for passwords, card or account numbers, 1.5× as many urgent words; safe emails had slightly more links |
| Demo | All 5 verdicts matched the author's label; the link-free "Quick favour" CEO-style email still scored 21 (likely phishing) |
| Threat context (FBI, 2026) | 191,561 phishing/spoofing complaints in 2025; $3.05 billion lost to business email compromise; 22,364 complaints mentioned AI, with $893 million in losses |

**Caveat:** some of the strongest "safe" words are names and places from the Enron archive (*vince*, *houston*), so the accuracy holds for this dataset only.

## Rebuild

```bash
python build_notebook.py        # writes the notebook; run it in Colab (Runtime → Run all) or with nbconvert
python build_deck.py path/to/executed_notebook.ipynb   # reads numbers and charts from the executed notebook
```

The notebook downloads the dataset with `kagglehub` (no Kaggle login) and runs on Colab in about three minutes. `build_deck.py` uses python-pptx, listed in the root `requirements.txt`.
