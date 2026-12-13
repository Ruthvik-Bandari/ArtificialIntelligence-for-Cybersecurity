# Module 13 Assignment: AI in Digital Forensics

A 10-slide digital forensics consultant's review of how AI is changing cybercrime investigations: the tools that work, legal admissibility, scale and skills, ending in an AI Forensics Capability Assessment Matrix.

**Slides (PDF):** [`Bandari_Ruthvik_Nath_Module13_AI_Digital_Forensics.pdf`](Bandari_Ruthvik_Nath_Module13_AI_Digital_Forensics.pdf)
**Slides (PowerPoint, with speaker notes):** [`Bandari_Ruthvik_Nath_Module13_AI_Digital_Forensics.pptx`](Bandari_Ruthvik_Nath_Module13_AI_Digital_Forensics.pptx)

## What it covers

1. **AI tools and techniques:** file-fragment typing with a CNN (FiFTy) for data recovery, LLM malware triage in production (VirusTotal Code Insight) and LLM timeline analysis (research).
2. **Malware analysis, attribution and NLP:** what Code Insight found on new Apple binaries, and how ChatGPT-4o scored on a forensic timeline with and without guidance.
3. **Speed, accuracy and challenges:** processing time, coverage, context limits, inconsistent output, data fit and error rates (NIST).
4. **Legal admissibility:** *State v. Puloka* (AI-enhanced video excluded) and proposed Federal Rule of Evidence 707.
5. **Scalability:** the EncroChat investigation's evidence volume, and how organizations scale by shrinking input, chunking evidence, validating tools once and pooling experts.
6. **Skills and training:** forensic core skills, model evaluation, model control and court readiness.
7. **AI Forensics Capability Assessment Matrix:** six capabilities rated on maturity, accuracy, explainability and admissibility, scalability and skill demand, each with a recommendation.
8. **Reflection** on the course labs (Modules 5–13), then APA 7 references.

## Key findings

| Finding | Source cited on the slide |
|---|---|
| FiFTy typed file fragments across 75 types at 77.5% accuracy, against 69% for the prior best tool (Sceadan), in about 38 s per GB against 9 min | Mittal et al. (2021) |
| On 9,981 new Apple binaries, Code Insight judged 164 malicious against 67 by 70+ engines, and exposed 30 false positives that were later fixed | Quintero et al. (2025) |
| ChatGPT-4o's anomaly score on a forensic timeline rose from 0.127 unaided to 0.984 with a keyword list; its event summary rose from 0.134 to 1.000 with a parser | Studiawan et al. (2025) |
| In *State v. Puloka*, AI upscaling added about 16 times the original pixels with false detail, and the video was excluded | State v. Puloka (2024) |
| Proposed Rule 707 drew 59 public comments by February 16, 2026: 27 opposed, 27 supported with revisions, 3 unqualified support | Advisory Committee on Evidence Rules (2026) |
| EncroChat: 115M+ conversations intercepted and analyzed, 60,000+ estimated users and 6,558 arrests | Eurojust (2023) |

**Takeaway:** AI works best on narrow forensic tasks with a ground truth, and LLMs only when tools or rules constrain them. Scale with AI triage, but base every reported finding on a method a court can test.

## Rebuild

```bash
python build_deck.py            # needs python-pptx; writes the .pptx
```
