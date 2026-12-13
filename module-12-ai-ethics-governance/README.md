# Module 12 Assignment: Bias, Transparency and Accountability in Security AI

A 10-slide AI governance review of how organizations put ethical AI into cybersecurity operations: bias in face recognition, fraud and threat models, explainable detection, accountability mechanisms and sector regulation, ending in an Ethical Framework Assessment Chart and a roadmap for a security operations center (SOC).

**Slides (PDF):** [`Bandari_Ruthvik_Nath_Module12_Bias_Transparency_Accountability.pdf`](Bandari_Ruthvik_Nath_Module12_Bias_Transparency_Accountability.pdf)
**Slides (PowerPoint, with speaker notes):** [`Bandari_Ruthvik_Nath_Module12_Bias_Transparency_Accountability.pptx`](Bandari_Ruthvik_Nath_Module12_Bias_Transparency_Accountability.pptx)

## What it covers

1. **Types of bias:** facial recognition (the NPL field benchmark of UK police live face recognition, NIST's demographic benchmark), behavioral analysis (the UK DWP fraud model) and threat classification (the author's Module 5 phishing lab).
2. **Detection, mitigation and impact:** splitting errors by group with significance tests, threshold calibration, blind review, and who carries the harm.
3. **Explainable AI:** a SHAP-explained intrusion alert, its limits, and decision records that reviewers and buyers can audit (Detroit search forms, EU AI Act Art. 13).
4. **Governance and accountability:** NIST AI RMF and ISO/IEC 42001 roles, plus mechanisms in use at AWS, Detroit Police, UK DWP and under the EU AI Act.
5. **Regulation by sector:** biometric identification, high-risk AI and financial services in the EU, the UK public sector and US policing, and the gaps they leave for security AI.
6. **Ethical Framework Assessment Chart:** NIST AI RMF, the EU AI Act, ISO/IEC 42001 and the Detroit settlement rated on bias, transparency, accountability, enforceability and security fit.
7. **Roadmap:** own, measure, guard, explain, monitor, with metrics to track.
8. **Reflection** on the course labs (Modules 5–12), then APA 7 references.

## Key findings

| Finding | Source cited on the slide |
|---|---|
| UK police live face recognition, threshold 0.56: 22 Black, 8 Asian and 3 White subjects received a false alert; at the default 0.60: 4, 2 and 0. The gap was significant at 0.56 (p < 0.01) but not at 0.60 | Mansfield (2023, pp. 1, 19) |
| Across 189 face-recognition algorithms, false-positive rates often varied 10 to over 100 times between groups; false negatives usually under 3 times | Grother et al. (2019, p. 2) |
| The DWP fraud model flagged non-UK nationals more often, yet reviewers rejected their requests at the UK rate | DWP (2025, para. 21) |
| A phishing model scored PR-AUC 1.000 on synthetic mail but caught 0.0% of 1,000 real phishing emails | Author's Module 5 lab |
| FGSM adversarial training held 86.3% accuracy under FGSM, but PGD cut it to 10.8% | Author's Module 9 lab |
| The EU AI Act excludes fraud-detection AI from high-risk credit scoring (Annex III 5(b)), so fraud models fall to voluntary practice | AI Act (2024) |

**Takeaway:** threshold calibration is the only bias fix with measured results so far. No single framework covers all five criteria, so combine NIST's process, the AI Act's floor and Detroit's human check.

## Rebuild

```bash
python build_deck.py            # needs python-pptx; writes the .pptx
```
