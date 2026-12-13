# Module 10: Federated Learning on MNIST

Five simulated organizations each hold a private slice of **MNIST** (60,000 training and 10,000 test images) and train one shared model with Federated Averaging (FedAvg) without sending their images anywhere. The split is non-IID: each client holds only two digit classes. The federated model is compared with a centralized model trained on the pooled data, an IID federated reference and local-only models.

**Notebook:** [`Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb`](Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb). The filename is the one the assignment brief specifies.
**Report (PDF, APA 7):** [`Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf`](Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf)

## Pipeline

1. **Data:** MNIST loads through `tf.keras.datasets.mnist`; pixels are scaled to [0, 1]. Five clients get two digits each (0–1, 2–3, 4–5, 6–7, 8–9), with private data loaders and their own test digits.
2. **Model:** Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(10, softmax), 101,770 parameters. The server initializes the global weights and every client receives an identical copy.
3. **Federated training:** 10 rounds of 3 local epochs each (SGD, learning rate 0.05, batch size 32), then sample-weighted FedAvg. Every client-to-server message is checked to hold only weight tensors and a sample count.
4. **References:** the same FedAvg with IID clients, a centralized model trained for the equivalent 30 epochs, and a local-only model per client.
5. **Privacy checks:** a message audit (50 messages, none with an image-shaped array or label vector), an interface audit, isolation between clients (all 60,000 training images held by exactly one client), and the volume of weights sent next to the raw data kept.
6. **Analysis:** convergence curves, global and per-client test accuracy, per-digit report and a privacy-utility table.

## Key results

| Model | Global test accuracy | Raw data leaving clients |
|---|---|---|
| Centralized (data pooled) | 98.1% | all 47 MB |
| Federated, IID clients (reference) | 97.3% | none |
| Federated, non-IID clients (brief's split) | **81.6%** | none |
| Local-only (mean of 5 clients) | 20.0% | none |

- Most of the 16.5-point gap to centralized training comes from the non-IID split: the IID federated run is only 0.86 points behind.
- Federated accuracy on each client's own test digits ranged from 64.4% (client 5, digits 8–9) to 96.5% (client 1, digits 0–1).
- Local-only models score above 99% on their own two digits but about 20% on the full test set.
- Each client sent 4.07 MB of weights over 10 rounds and no raw data.

## Run it

**Google Colab:** upload the notebook and choose *Runtime → Run all*. It runs on CPU in a few minutes and needs no GPU; MNIST downloads automatically through Keras.

**Locally:** install the root [`requirements.txt`](../requirements.txt), which covers every package this lab needs.

**Rebuild the report** from any executed copy of the notebook, for example the one run on Colab:
```bash
python report/build_apa_report.py path/to/executed_notebook.ipynb
```
Every number and figure in the PDF comes from that notebook's outputs. The script renders the PDF with headless Google Chrome.
