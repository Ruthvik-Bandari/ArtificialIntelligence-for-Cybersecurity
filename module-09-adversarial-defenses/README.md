# Module 9 Assignment: Adversarial Defense Strategies

A 10-slide review of how Google, Microsoft, Meta and Tesla defend their AI against adversarial attacks, what robustness costs, which defenses are emerging, and what the EU AI Act will require.

**Slides (PDF):** [`Bandari_Ruthvik_Nath_Module9_Adversarial_Defense_Strategies.pdf`](Bandari_Ruthvik_Nath_Module9_Adversarial_Defense_Strategies.pdf)
**Slides (PowerPoint, with speaker notes):** [`Bandari_Ruthvik_Nath_Module9_Adversarial_Defense_Strategies.pptx`](Bandari_Ruthvik_Nath_Module9_Adversarial_Defense_Strategies.pptx)

## What it covers

1. **Title:** defending AI systems.
2. **Companies:** adversarial fine-tuning of Gemini 2.5 (Google), monotonic models in a stacked ensemble (Microsoft Defender), layered detectors in LlamaFirewall (Meta), and Tesla Autopilot, for which no public defense disclosure was found.
3. **Ensembles vs. defensive distillation:** layered detectors work in industry; distillation was broken by C&W attacks.
4. **Costs:** training time, clean-accuracy loss and certification time, and how teams cut them.
5. **Emerging defenses:** certified defenses (randomized smoothing), attack detectors, and AI-vs-AI testing.
6. **Regulation:** Article 15 of the EU AI Act, its timing and fines.
7. **Strategy chart:** seven techniques compared by category, public industry use, effectiveness, cost and recommended action.
8. **Risk matrix:** six threats by residual likelihood × impact, each with a priority defense (the author's assessment).
9. **Reflection** across Modules 1–9.
10. **References** (APA 7).

## Key findings

| Finding | Source cited on the slide |
|---|---|
| Adversarial fine-tuning cut Gemini 2.5 attack success by about 47% across 3 attacks (benchmark), but adaptive attacks still succeeded 94.6% of the time | Shi et al. (2025) |
| Monotonic models uniquely block malware on 200,000 devices a month; the only field figure any company publishes | Microsoft Defender Security Research Team (2019) |
| Meta's layered detectors cut attack success from 17.6% to 1.75% (benchmark); PromptGuard 2 reached 97.5% recall at 1% false positives | Chennabasappa et al. (2025) |
| Defensive distillation claimed 95% → 0.5% attack success, but C&W attacks reached 100% | Carlini & Wagner (2017) |
| PGD-7 adversarial training took 6.9× the training time on CIFAR-10 and cost 7.8 points of clean accuracy (95.0% → 87.3%) | Shafahi et al. (2019) |
| Randomized smoothing certified 49% ImageNet accuracy at L2 0.5 (clean 67%), at 110 s per image | Cohen et al. (2019) |
| EU AI Act fines reach €15M or 3% of turnover; high-risk duties apply from December 2027 (Annex III) or August 2028 (Annex I) | Regulation (EU) 2024/1689, as amended by Regulation (EU) 2026/1744 |

**Takeaway:** benchmark claims and field evidence differ, so every defense needs testing by an adaptive attacker. In the author's assessment, prompt injection on AI agents is the highest residual risk (5×4), with adversarial training as its priority defense.

## Rebuild

```bash
python build_deck.py            # writes the .pptx with python-pptx
```
