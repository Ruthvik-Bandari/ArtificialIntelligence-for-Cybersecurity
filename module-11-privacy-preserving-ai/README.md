# Module 11 Assignment: Privacy-Preserving AI Against Cross-Bank Fraud

A 10-slide analysis of how federated learning (FL), differential privacy (DP) and homomorphic encryption (HE) are used in security, applied to one threat: payment fraud that moves through several banks, where each bank sees only its own slice.

**Slides (PDF):** [`Bandari_Ruthvik_Nath_Module11_Privacy_Preserving_AI.pdf`](Bandari_Ruthvik_Nath_Module11_Privacy_Preserving_AI.pdf)
**Slides (PowerPoint, with speaker notes):** [`Bandari_Ruthvik_Nath_Module11_Privacy_Preserving_AI.pptx`](Bandari_Ruthvik_Nath_Module11_Privacy_Preserving_AI.pptx)

## What it covers

1. **The threat:** business email compromise and account takeover routing stolen money through other banks, with a 2025 FBI case where one recipient account collected wires from several victims.
2. **AI concepts (Parisi, 2019, Chapter 5):** Gaussian anomaly detection, and the author's design for training it across banks. Banks share only counts, sums and sums of squares, with secure aggregation and optional DP noise.
3. **Adoption:** Swift and 13 banks (FL, pilot), Google Chrome RAPPOR (DP, limited production) and Microsoft Edge Password Monitor (HE, shipped), with BIS Project Aurora.
4. **Effectiveness and limits:** Aurora's benchmark for pooled, hybrid and fully federated designs, the practical challenges of each technology, and accuracy from the author's Module 10 FL lab.
5. **Case studies:** Swift, Aurora, Chrome RAPPOR and Edge Password Monitor, and how each balanced privacy against results.
6. **Comparison matrix:** siloed rules, FL, DP and HE rated on privacy, fraud-detection performance and cost, with a cost-benefit summary.
7. **Current trend:** AI governance making privacy-enhancing technology auditable (NIST SP 800-226), and the factors that drive adoption.
8. **Reflection** on the course labs (Modules 1–11), then APA 7 references.

## Key findings

| Finding | Source cited on the slide |
|---|---|
| $3.05B lost to business email compromise in 2025; $20.877B in all cybercrime reported to the FBI, up 26% | FBI (2026) |
| On Aurora's synthetic benchmark, siloed rules caught at most 25% of launderers; pooled cross-border analysis caught about 80% | BIS (2023) |
| Against siloed rules, false positives fell 80% (pooled, HE + local DP), over 75% (hybrid with FL) and 40% (fully federated, FL only) | BIS (2023, pp. 49, 58, 62–63) |
| Swift's federated model with 13 banks performed 2× a one-bank model on 10 million synthetic transactions | Swift (2025) |
| A fully encrypted Aurora pipeline proved unfeasible, even at 70 GB of RAM | BIS (2023) |
| Chrome's RAPPOR mapped 31 unexpected home pages from about 14 million reports a day (ε = 0.5343 each) | Erlingsson et al. (2014) |
| In the author's Module 10 lab, FL reached 81.6% with non-IID clients and 97.3% with IID clients, against 98.1% centralized and 20.0% for each client alone | Author's Module 10 lab |

**Takeaway:** privacy and detection can go together, but the most private design (full federation) cut false alerts least. The most successful deployments are narrow production queries (Chrome, Edge), and the largest fraud gains (Swift, Aurora) come from synthetic data. Best value is a hybrid.

## Rebuild

```bash
python build_deck.py            # needs python-pptx; writes the .pptx
```
