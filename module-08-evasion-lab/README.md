# Module 8: Evasion Attacks on Image Classifiers (FGSM, PGD and C&W)

Three evasion attacks, written from scratch, against a simple CNN on **MNIST** and an ImageNet-pretrained ResNet-18 fine-tuned on **CIFAR-10**, with transfer tests between architectures and PGD adversarial training as the defense.

**Notebook:** [`Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb`](Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb). The filename is the one the assignment brief specifies.
**Report (PDF, APA 7):** [`Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf`](Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf)

## Pipeline

1. **Data:** MNIST and CIFAR-10 through `tf.keras.datasets`, scaled to [0, 1], with 5,000-image validation sets and the official 10,000-image test sets. Each model normalizes its input in its first layer, so every ε is in pixel units.
2. **Models:** a three-layer CNN for MNIST and a ResNet-18 fine-tuned on CIFAR-10 (images resized inside the model to 128 × 128), plus an MLP and a small CNN as second architectures for the transfer tests. Weights and architecture details are saved to `models/` during the run.
3. **Attacks** on 1,000 test images per dataset: FGSM at ε = 0.01, 0.05, 0.1, 0.2 and 0.3; PGD with 20 steps and 3 random restarts at the same budgets; and the Carlini & Wagner L2 attack on 500 of them.
4. **Analysis:** accuracy drop, attack success rate, confidence changes and the most common misclassifications, plus transfer of PGD examples between architectures.
5. **Defense:** fine-tuning on PGD examples generated during training (half of each MNIST batch at ε = 0.3, every CIFAR-10 image at 8/255), then attacking each robust model again from scratch, and a security assessment.

## Key results

| Test | Result |
|---|---|
| Clean test accuracy (10,000 images) | MNIST CNN **99.33%**, CIFAR-10 ResNet-18 **94.88%** |
| CIFAR-10, ε = 0.01 (about 2.5 grey levels) | FGSM cut accuracy from 93.5% to 22.7%; PGD to **1.4%** |
| MNIST under PGD | 86.6% at ε = 0.1, 0.0% at ε = 0.3 |
| C&W | Fooled 100% of correctly classified images on both datasets, with median L2 changes of 1.70 (MNIST) and 0.18 (CIFAR-10) |
| Transfer | Examples from the main models fooled the MLP on 27% of MNIST images and the small CNN on 31% of CIFAR-10 images; in reverse, 6% and 57% |

| Adversarial training | Standard | Robust |
|---|---|---|
| MNIST, PGD ε = 0.3 | 0.0% | **83.5%** |
| CIFAR-10, PGD ε = 8/255 | 0.0% | 33.6% |
| CIFAR-10, PGD ε = 0.01 | 1.4% | 58.7% |
| CIFAR-10, clean accuracy | 94.9% | 69.7% |

**Takeaway:** adversarial training helps most at and below the budget it was trained for (CIFAR-10 fell to 1.2% at ε = 0.1) and costs clean accuracy on harder data. PGD stayed at least as strong as FGSM against the robust models and C&W still succeeded, so there was no sign of gradient masking.

## Run it

**Google Colab:** upload the notebook, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. It takes about 30–40 minutes on a T4. Both datasets load through `tf.keras.datasets` and the pretrained ResNet-18 weights download from PyTorch, so no Kaggle login is needed.

**Locally:** install the root [`requirements.txt`](../requirements.txt), which covers every package this lab needs.

**Rebuild the report** from any executed copy of the notebook:
```bash
python report/build_apa_report.py path/to/executed_notebook.ipynb
```
Every number and figure in the PDF comes from that notebook's outputs.
