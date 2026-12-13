# Module 8 Assignment: Real-World Adversarial Attacks

A 10-slide risk assessment of documented adversarial attacks across industries, drawn mostly from MITRE ATLAS case studies, with a likelihood × impact risk matrix and anomaly-detection defenses.

**Slides (PDF):** [`Bandari_Ruthvik_Nath_Module8_Real_World_Adversarial_Attacks.pdf`](Bandari_Ruthvik_Nath_Module8_Real_World_Adversarial_Attacks.pdf)
**Slides (PowerPoint, with speaker notes):** [`Bandari_Ruthvik_Nath_Module8_Real_World_Adversarial_Attacks.pptx`](Bandari_Ruthvik_Nath_Module8_Real_World_Adversarial_Attacks.pptx)

## What it covers

1. **Title:** a risk assessment across industries.
2. **The threat:** adversarial manipulation of ML decisions, with evasion as the core vector and poisoning and privacy/extraction attacks as related ones.
3. **Case evidence** from six domains: stop-sign stickers, a hijacked tax-system face check, ID.me identity checks, the Cylance malware detector, the Proofpoint spam filter, and healthcare and finance models that leak records or get copied.
4. **Attack vectors:** how attackers learn, craft and deliver adversarial inputs in each domain.
5. **Poisoning and evolution:** a 2016–2024 timeline from lab demonstrations to criminal tools, Microsoft's Tay, and web-scale dataset poisoning.
6. **Risk matrix:** seven threats rated by likelihood × impact (the author's ratings).
7. **Susceptibility:** why finance and identity, healthcare and autonomous systems are more exposed, and the shared risk factors (exposed scores, untrusted training data, direct payout).
8. **Mitigation:** anomaly detection from Parisi (2019, Chapter 5) for evasion, extraction and poisoning, plus AI risk governance (risk register, red teaming, audit logs).
9. **Reflection** across Modules 1–8.
10. **References** (APA 7).

## Key findings

| Finding | Source cited on the slide |
|---|---|
| Stickers made a stop sign read as Speed Limit 45 in 84.8% of frames from a moving vehicle | Eykholt et al. (2018) |
| US$77M tax fraud by feeding stolen photos to a face check through a virtual camera | MITRE ATLAS AML.CS0004 |
| US$3.4M benefit fraud by bypassing ID.me checks with wigs and forged licences | MITRE ATLAS AML.CS0017 |
| 0.01% of LAION-400M could be poisoned for about US$60 | Carlini et al. (2024) |
| Membership inference on hospital records was more than 70% accurate | Shokri et al. (2017) |
| Highest-rated risks: face/ID-check bypass in finance and malware/spam-filter evasion in security tools (5×4 each) | Author's ratings |

**Takeaway:** evasion is the most common vector, and finance, security tools and healthcare are the most exposed (the author's inference from the cases). Anomaly detectors can be evaded too, so they should be layered.

## Rebuild

```bash
python build_deck.py            # writes the .pptx with python-pptx
```
