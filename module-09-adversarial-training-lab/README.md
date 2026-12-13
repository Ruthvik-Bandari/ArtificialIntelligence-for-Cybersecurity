# Module 9: Adversarial Training Against FGSM Attacks on Fashion-MNIST

A baseline convolutional neural network (CNN) on **Fashion-MNIST** (70,000 clothing images in 10 classes), attacked with the Fast Gradient Sign Method (FGSM) and then retrained with adversarial training, with a projected gradient descent (PGD) check for gradient masking.

**Notebook:** [`Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb`](Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb). The filename is the one the assignment brief specifies.
**Report (PDF, APA 7):** [`Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf`](Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf)

## Pipeline

1. **Data:** Fashion-MNIST through `tf.keras.datasets`, scaled to [0, 1] and split into 55,000 training, 5,000 validation and 10,000 test images.
2. **Baseline:** the CNN the brief specifies, Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Dense(128) → Dense(10), with 225,034 parameters, trained for 10 epochs with Adam. A callback records FGSM validation accuracy after every epoch.
3. **Attack:** white-box FGSM at ε = 0.1 on the training and test images.
4. **Adversarial training:** an identically initialized copy of the CNN, trained for 10 epochs on mixed batches of 128 clean images and their 128 FGSM versions, generated on the fly against the current weights.
5. **Evaluation:** both models on clean data and on FGSM at ε = 0.05, 0.1, 0.15 and 0.2, each attacked with its own gradients, plus 20-step PGD at the same budgets; training curves, adversarial examples and a generated robustness report.

## Key results

| Test accuracy | Baseline | Adversarially trained |
|---|---|---|
| Clean | 89.8% | 89.3% |
| FGSM, ε = 0.05 | 27.7% | 76.8% |
| FGSM, ε = 0.1 (training budget) | 8.2% | **86.3%** |
| FGSM, ε = 0.2 | 1.8% | 76.5% |
| PGD, ε = 0.05 | 11.3% | 37.7% |
| PGD, ε = 0.1 | 0.0% | **10.8%** |

- FGSM at ε = 0.1 fooled 90.9% of the baseline's correct predictions but only 8.1% of the robust model's.
- The robust model did better against FGSM at ε = 0.1 than at the weaker ε = 0.05, and PGD at ε = 0.1 cut it to 10.8%. Both are signs of gradient masking: FGSM overstates the protection.
- Clean accuracy fell by only 0.5 points; Coat was the weakest class under FGSM (65.7%).

## Run it

**Google Colab:** upload the notebook and choose *Runtime → Run all*. A T4 GPU (*Runtime → Change runtime type*) makes it faster, but it also runs on CPU. The dataset downloads through `tf.keras.datasets.fashion_mnist`, so no Kaggle login is needed. Every random step uses seed 42; GPU runs can differ in the last decimal places.

**Locally:** install the root [`requirements.txt`](../requirements.txt), which covers every package this lab needs.

**Rebuild the report** from any executed copy of the notebook:
```bash
python report/build_apa_report.py path/to/executed_notebook.ipynb
```
Every number and figure in the PDF comes from that notebook's outputs.
