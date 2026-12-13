# Capstone 15: Critical Vulnerabilities of AI Systems

Ruthvik Nath Bandari · AAI6680: AI for Cybersecurity · Northeastern University · Mimoza Dimodugno, PhD · December 13, 2026

This capstone evaluates how robust an AI classifier is against adversarial attacks. It has two parts:

- **Research:** evasion attacks (FGSM, PGD, C&W, transfer and physical attacks) and defenses (adversarial training, gradient masking, certified and detection defenses), with case studies in healthcare and finance.
- **Implementation:**
  - attack a tuned TensorFlow CNN on MNIST with FGSM;
  - defend it with adversarial training;
  - show that a gradient-masking defense only looks robust.

## Files

| File | What it is |
|---|---|
| `Bandari_Ruthvik_Nath_Capstone15_Report.pdf` | Research report: 8 pages plus references, with comparison tables and methodology |
| `Bandari_Ruthvik_Nath_Capstone15_Notebook.ipynb` | Google Colab notebook, executed (all outputs saved) |
| `Bandari_Ruthvik_Nath_Capstone15_Notebook.html` | HTML export of the executed notebook |
| `Bandari_Ruthvik_Nath_Capstone15_Slides.pdf` / `.pptx` | Presentation, 9 slides, including the attack-vs-defense industry comparison chart |
| `requirements.txt` | Exact package versions of the submitted run |
| `summary.json` | Every number reported, written by the notebook's last cell |
| `figures/` | Figures saved by the notebook |
| `build_notebook.py`, `report/build_report.py`, `build_deck.py` | Scripts that generate the notebook, the report (from the executed notebook) and the slides (from `summary.json`) |

## Dataset

MNIST from TensorFlow Datasets: <https://www.tensorflow.org/datasets/catalog/mnist>. The notebook downloads it itself. If `tensorflow-datasets` is missing, it falls back to `tf.keras.datasets.mnist`, which holds the same images.

## Setup and how to run

**Google Colab (recommended).**
1. Open colab.research.google.com.
2. File → Upload notebook, then choose `Bandari_Ruthvik_Nath_Capstone15_Notebook.ipynb`.
3. Optional but faster: Runtime → Change runtime type → T4 GPU.
4. Runtime → Run all.

Colab already provides compatible versions of every package. A CPU runtime takes about 30–45 minutes; a T4 GPU is much faster.

**Locally** (Python 3.11 or 3.12; the submitted run used 3.12.13 on a laptop CPU):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=7200 \
    Bandari_Ruthvik_Nath_Capstone15_Notebook.ipynb --output run.ipynb
```

Every random step uses seed 42. Section 0 of the notebook prints the exact package versions. A GPU re-run can differ in the last decimal places, because GPU kernels are not bit-for-bit deterministic.

## Headline results (submitted run, 10,000 MNIST test images, ε = 0.2 unless stated)

| | Baseline CNN | PGD adversarially trained |
|---|---|---|
| Clean accuracy | 98.99% | 98.98% |
| FGSM accuracy / macro-F1 | 45.6% / 0.446 | 96.3% / 0.963 |
| PGD-40 accuracy | 0.2% | 95.2% |
| PGD-40 accuracy at ε = 0.3 (first 2,000 images) | 0.0% | 92.5% |

- **Fast FGSM training was robust to FGSM only** (the signature of catastrophic overfitting). At ε = 0.3 the cheaper one-step model kept 96.6% accuracy under FGSM but only 7.6% under PGD.
- **Gradient masking only looks robust.** A temperature-saturated softmax gives a zero input gradient on 99.5% of test images. Naive FGSM therefore leaves the masked model at 98.5%. FGSM on its logits drops it to 45.6%, the same as the undefended baseline. A black-box transfer attack from an MLP drops it to 91.0%.
