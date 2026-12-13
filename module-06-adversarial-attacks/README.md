# Module 6 Assignment: Adversarial Attack Analysis

A 7-slide analysis of attacks that trick AI into the wrong decision: three real cases, how Microsoft, Google and Meta defend their AI, and where anomaly detection fits.

**Slides (PDF):** [`Bandari_Ruthvik_Nath_Module6_Adversarial_Attack_Analysis.pdf`](Bandari_Ruthvik_Nath_Module6_Adversarial_Attack_Analysis.pdf)
**Slides (PowerPoint, with speaker notes):** [`Bandari_Ruthvik_Nath_Module6_Adversarial_Attack_Analysis.pptx`](Bandari_Ruthvik_Nath_Module6_Adversarial_Attack_Analysis.pptx)

## What it covers

1. **Title:** when AI is the target.
2. **Threat and impact:** four attack types (evasion, poisoning, prompt injection, deepfakes), their cost, and the most exposed industries.
3. **Case studies:** tape on a speed sign fooling a Tesla's MobilEye camera, a deepfake CFO on a Hong Kong video call, and a prompt-injection flaw in Microsoft 365 Copilot.
4. **Corporate defenses:** Microsoft red teaming, Google's layered defense for Gemini (including adversarial training) and Meta's open-source LlamaFirewall.
5. **Comparison chart:** attack types against defense strategies (adversarial training, red teaming, input/output classifiers, anomaly detection, human verification), the author's assessment from the cases.
6. **AI concepts and current trend:** anomaly detection as a defense (Parisi, 2019, Chapter 5) and Article 15 of the EU AI Act, which makes robustness a legal duty for high-risk AI.
7. **Reflection and references** (APA 7).

## Key findings

| Finding | Source cited on the slide |
|---|---|
| US$25 million lost in one deepfake video call (Hong Kong, 2024) | Lalchand et al. (2024) |
| US$40 billion projected US fraud losses from generative AI by 2027; deepfake incidents in fintech up 700% in 2023 | Lalchand et al. (2024) |
| About 5 cm of tape made the MobilEye camera read 35 mph as 85, and the car began accelerating | Povolny & Trivedi (2020) |
| The Copilot flaw (CVE-2025-32711) was rated 9.3 Critical and fixed server-side with no exploitation | Microsoft Security Response Center (2025) |
| Microsoft red-teamed 100+ generative AI products | Bullwinkel et al. (2025) |
| Training on adversarial data "significantly enhanced" Gemini's prompt-injection defenses | Google GenAI Security Team (2025) |

**Takeaway:** none of the attacks needed a break-in. Layered defenses work best: in the author's assessment, red teaming and anomaly detection help against every attack type, and deepfake payments need a human check such as a call-back.

## Rebuild

```bash
python build_deck.py            # writes the .pptx with python-pptx
```
