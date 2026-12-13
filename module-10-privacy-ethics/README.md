# Module 10 Assignment: Privacy and AI Ethics in AI-Driven Cybersecurity

A 10-slide compliance analyst's review of how privacy law and ethics constrain security AI, built on three real security-monitoring cases and ending in a compliance framework comparison chart.

**Slides (PDF):** [`Bandari_Ruthvik_Nath_Module10_Privacy_and_AI_Ethics.pdf`](Bandari_Ruthvik_Nath_Module10_Privacy_and_AI_Ethics.pdf)
**Slides (PowerPoint, with speaker notes):** [`Bandari_Ruthvik_Nath_Module10_Privacy_and_AI_Ethics.pptx`](Bandari_Ruthvik_Nath_Module10_Privacy_and_AI_Ethics.pptx)

## What it covers

1. **The tension:** security AI runs on personal data. The slide covers maximum fines and the GDPR provisions security teams rely on (Recital 49, Arts. 22, 25 and 35).
2. **Privacy regulation, three cases:** Amazon France Logistique (warehouse worker monitoring), Microsoft Purview (insider-risk detection) and Rite Aid (in-store face recognition), each with its challenge and its outcome or response.
3. **Privacy by design (Art. 25):** each measure is labeled as the company's own design choice, an FTC order or an analyst recommendation.
4. **Bias:** error gaps in commercial face analysis and the NIST bias categories (systemic, computational and statistical, human-cognitive) applied to security AI.
5. **Governance:** the NIST AI RMF lifecycle (Govern, Map, Measure, Manage), tied to GDPR and EU AI Act articles.
6. **Transparency:** model cards for engineers, notice and contest rights for people flagged, and access and audit logs for oversight.
7. **Compliance framework comparison chart:** GDPR, EU AI Act, NIST AI RMF and FTC orders compared on whether they bind, scope, privacy and AI-security duties, exposure and security-team actions.
8. **Reflection** on the course labs (Modules 1–10), then APA 7 references.

## Key findings

| Finding | Source cited on the slide |
|---|---|
| Maximum fines: €20M or 4% of turnover under GDPR; €35M or 7% under the AI Act for banned AI | GDPR (2016), Art. 83; AI Act (2024), Art. 99 |
| Amazon France Logistique's fine was cut from €32M to €15M. Three contested indicators were lawful; 31-day blanket retention was not | Conseil d'État (2025) |
| Rite Aid's face recognition (2012–2020) produced thousands of false matches and led to a five-year ban | FTC (2023) |
| Commercial face-analysis AI erred up to 34.7% for darker-skinned women against 0.8% for lighter-skinned men | Buolamwini & Gebru (2018) |
| Microsoft Purview shows analysts pseudonyms by default | Microsoft (2026) |

**Takeaway:** use the NIST lifecycle as compliance evidence, and fix retention, access and per-group accuracy tests first.

## Rebuild

```bash
python build_deck.py            # needs python-pptx; writes the .pptx
```
