# Module 5: Phishing Detection with NLP

An NLP phishing detector trained on real **Enron** corporate email (legitimate) and synthetic phishing built around verified **PhishTank** URLs, with an explainable stacked ensemble and a final test on 1,000 real phishing emails it never saw.

**Notebook:** [`Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb`](Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb). The filename is the one the assignment brief specifies.
**Report (PDF, APA 7):** [`Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf`](Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf)

## Pipeline

1. **Data:** a deterministic sample of the 517,401-file Enron archive gives 7,312 unique legitimate emails. The same number of synthetic phishing emails comes from eight documented tactics (credential harvest, invoice fraud, CEO wire fraud and others), each using a real PhishTank URL and the brand it impersonates. A random 1,000 emails from a public Kaggle phishing dataset are held back for the real-world test only.
2. **Preprocessing:** NLTK tokenization, stop-word removal, Porter stemming and TF-IDF unigrams and bigrams. Company names, email addresses and quoted reply headers are deleted so no model can learn "mentions Enron means safe".
3. **Features:** 29 engineered features (9 URL, 20 metadata and linguistic): urgency and call-to-action phrases, out-of-vocabulary rate, VADER sentiment, sender-domain and subject metadata, and named-entity recognition, including a flag for a person or organization named next to a credential or payment term.
4. **Models:** Naive Bayes (baseline), a linear SVM and a random forest, tuned with stratified 5-fold cross-validation, plus a stacked ensemble of text, URL and metadata specialists. Its threshold is set on out-of-fold predictions to catch at least 99% of phishing.
5. **Analysis:** precision-recall curves, top phishing indicators, a risk dashboard that explains each verdict from the model itself, the real-world test, and a threat intelligence summary with security recommendations.

## Key results

| Test | Result |
|---|---|
| Synthetic test set (2,925 emails) | Every model reached PR-AUC **1.000**; the ensemble at its high-recall threshold had precision 1.000 and recall 0.995 (7 phishing missed, 0 false alarms) |
| 1,000 real phishing emails | The ensemble caught **0.0%**; Naive Bayes caught 0.1% |
| Why | Real phishing averaged 142 words against 51 for synthetic, had no subject or sender headers, and used fewer urgency phrases (0.41 against 1.38). The models learned the synthetic templates, not phishing. |
| Threat intelligence | 93% of live PhishTank links use HTTPS, so a padlock says nothing about legitimacy |

## Run it

**Google Colab:** upload the notebook and choose *Runtime → Run all*. It takes about 20 minutes on a free CPU, including the 443 MB Enron download. All data downloads inside the notebook: Enron from CMU, the PhishTank feed (an optional free key goes in `PHISHTANK_APP_KEY`; if the download is refused, the notebook falls back to the OpenPhish feed) and the Kaggle test set through `kagglehub`. The live feed changes daily, so URL counts differ slightly between runs.

**Locally:** install the root [`requirements.txt`](../requirements.txt), which covers every package this lab needs.

**Rebuild the report** from any executed copy of the notebook:
```bash
python report/build_apa_report.py path/to/executed_notebook.ipynb
```
Every number and figure in the PDF comes from that notebook's outputs.
