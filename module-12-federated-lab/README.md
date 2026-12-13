# Module 12: Federated Learning with Secure Aggregation

Five simulated organizations train one shared model on **MNIST** (60,000 training and 10,000 test images) with Federated Averaging (FedAvg), each holding only two digit classes (non-IID). The server receives only pairwise-masked updates (simulated secure aggregation), so it sees the sum of the clients' weights and never one client's update. The results are compared with an IID control, a centralized model, local-only models and a noise-level privacy-utility sweep.

**Notebook:** [`Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb`](Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb). The filename is the one the assignment brief specifies.
**Report (PDF, APA 7):** [`Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf`](Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf)

## Pipeline

1. **Data:** MNIST loads with `tf.keras.datasets.mnist.load_data()`, scaled to [0, 1]. Client 1 holds digits 0–1, client 2 digits 2–3, and so on; each keeps its own test digits as a private test set.
2. **Clients:** each client keeps its images in private attributes and exposes only `local_update()`, which returns model parameters and a sample count.
3. **Model:** Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(10, softmax), 101,770 parameters, with one set of initial weights distributed to every client.
4. **Federated training:** 10 rounds of 3 local epochs (SGD, learning rate 0.05, batch size 32) and sample-weighted FedAvg.
5. **Secure aggregation:** every pair of clients shares a random mask that one adds and the other subtracts. The masks cancel in the sum, and each round the secure result is checked against plain FedAvg.
6. **Baselines:** the same procedure with IID clients, a centralized model trained for the equivalent 30 epochs, and a local-only model per client.
7. **Privacy analysis:** a server inbox audit, the correlation between a masked message and the true update, an interface audit, a check that the client datasets are disjoint, and a sweep that adds Gaussian noise to the global weights each round.

## Key results

| Model | Test accuracy |
|---|---|
| Centralized (data pooled) | 98.1% |
| Federated, IID clients | 97.2% |
| Federated, non-IID, plain FedAvg | 82.9% |
| Federated, non-IID, secure aggregation | **82.9%** |
| Local-only (mean of 5, on the full test set) | 19.9% |

- Secure aggregation matched plain FedAvg to a maximum weight difference of 3.0×10⁻⁸. Client 1's masked message correlated −0.0047 with its true update.
- The server inbox held 50 messages, each with 101,770 masked parameters and a sample count, and no image-shaped arrays. All 60,000 training images belonged to exactly one client.
- Federated accuracy on each client's own digits ranged from 71.3% (client 5, digits 8–9) to 96.5% (client 1, digits 0–1).
- Noise on the global weights lowered final accuracy from 82.9% (none) to 82.6% (SD 0.003), 81.3% (SD 0.01) and 69.5% (SD 0.03). The sweep shows the direction of the trade-off and is not calibrated to a formal ε.

## Run it

**Google Colab:** upload the notebook and choose *Runtime → Run all*. A CPU runtime is enough and the run takes several minutes; MNIST downloads automatically through Keras.

**Locally:** install the root [`requirements.txt`](../requirements.txt), which covers every package this lab needs.

**Rebuild the report** from any executed copy of the notebook, for example the one run on Colab:
```bash
python report/build_apa_report.py path/to/executed_notebook.ipynb
```
Every number and figure in the PDF comes from that notebook's outputs. The script renders the PDF with headless Google Chrome.
