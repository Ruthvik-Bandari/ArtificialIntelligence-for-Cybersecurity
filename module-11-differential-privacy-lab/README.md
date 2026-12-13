# Module 11: Differential Privacy for Income Prediction

Differential privacy applied to the **Adult Income** census dataset (48,842 records, 48,790 after removing exact duplicates; 23.9% earn more than $50K) to predict income while protecting individuals. Two pipelines are built and compared at ε = 0.1, 0.5, 1 and 2: Laplace noise on the sensitive numeric attributes before a logistic regression, and from-scratch DP-SGD for a small neural network. Membership inference, linkage and differencing attacks then test how well each protects individual records.

**Notebook:** [`Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb`](Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb). The filename is the one the assignment brief specifies.
**Report (PDF, APA 7):** [`Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf`](Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf)

## Pipeline

1. **Data:** Adult loads through scikit-learn's `fetch_openml`. Age, education, hours worked, capital gain and capital loss are clipped to fixed bounds chosen from their meaning, not from the data, then scaled to [0, 1]. Categorical attributes are one-hot encoded from the dataset schema. The split is a stratified 70/30 train/test, with 20% of the training records held out for validation.
2. **Baseline:** logistic regression on the original features, plus the sensitivity and noise scale for each budget (L1 sensitivity 5 for the five numeric attributes, so the Laplace scale is b = 5/ε).
3. **Input perturbation:** the Laplace mechanism, checked numerically, noises the numeric training attributes once per run. A logistic regression is trained at each ε, five runs per budget, plus larger budgets (5–50) for context.
4. **DP-SGD:** a NumPy network (Dense(32, ReLU) → Dense(1, sigmoid)) with Poisson sampling, per-example clipping and Gaussian noise. A Rényi-DP accountant matches Google's `dp-accounting` library to five decimal places. Settings and the recommended ε are chosen on validation data only.
5. **Evaluation:** accuracy, precision, recall, F1 and ROC-AUC across ε, with trade-off curves.
6. **Attacks:** a loss-threshold membership inference attack (on the main models and on an overfit worst case), re-identification by linkage, and a differencing attack on a count query.
7. **Privacy report:** a generated summary with the ε recommended for deployment.

## Key results

Test-set means over five runs:

| Model | Accuracy | F1 (> $50K) | ROC-AUC |
|---|---|---|---|
| Baseline logistic regression (no privacy) | 84.8% | 0.653 | 0.901 |
| Non-private network | 84.9% | 0.654 | 0.904 |
| DP-SGD, ε = 0.5 (recommended on validation) | **84.1%** | 0.635 | 0.893 |
| DP-SGD, ε = 0.1 | 83.5% | 0.617 | 0.877 |
| Input perturbation, ε = 0.1–2 | 82.3% | 0.594 | 0.864–0.865 |

- **Input perturbation** at the assigned budgets gave the same accuracy as dropping the numeric columns entirely (82.3%): the noise drowns them out. Accuracy began to recover only at ε = 10 and above.
- **Linkage:** an attacker who knows the numeric attributes alone re-identified no one at ε ≤ 2. One who also knows the unchanged categorical attributes re-identified 12.6–15.4% of 500 targets at ε = 0.1–2, against 86.0% with no noise.
- **Membership inference** on the main models stayed at chance (AUC 0.497–0.501). In a worst case on 1,000 records, an overfit network reached an advantage of 0.157 and a short non-private schedule 0.083. DP-SGD on that short schedule cut it to 0.005–0.032.
- **Differencing attack:** without noise it reveals a person's income every time. With the Laplace mechanism, success fell to 52.4% at ε = 0.1 and 81.6% at ε = 2.

## Run it

**Google Colab:** upload the notebook and choose *Runtime → Run all*. It runs on CPU and needs no GPU. The dataset downloads through `fetch_openml`. The accountant check installs `dp-accounting` and is skipped if that fails.

**Locally:** the root [`requirements.txt`](../requirements.txt) covers the packages the notebook uses.

**Rebuild the report** from any executed copy of the notebook, for example the one run on Colab:
```bash
python report/build_apa_report.py path/to/executed_notebook.ipynb
```
Every number and figure in the PDF comes from that notebook's outputs. The script renders the PDF with headless Google Chrome.
