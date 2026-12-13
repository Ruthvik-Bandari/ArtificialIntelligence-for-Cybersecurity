# Module 13: Apache Log Forensics

A forensic investigation of a year of real web-server access logs: **SecRepo's daily Apache logs for 2019** (325 files, 490,720 requests from 35,013 IPs). Every line is parsed and validated, and the evidence is hashed into a chain-of-custody log. Attacks are found with documented signature, brute-force and burst rules, checked by an unsupervised model, and assembled into a timeline, an impact assessment and a forensic report.

**Notebook:** [`Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb`](Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb). The filename is the one the assignment brief specifies.
**Report (PDF, APA 7):** [`Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf`](Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf)

## Data

The brief's dataset, `https://www.secrepo.com/apache/access.log.gz`, returned HTTP 404. As a documented fallback, the notebook uses the same site's daily logs for calendar year 2019 from `https://www.secrepo.com/self.logs/` (Sconzo, SecRepo): real access logs from the same server over a full year. It still tries the brief's URL first.

Country lookups use the free **DB-IP Lite** database (IP to Country Lite), which DB-IP publishes under the Creative Commons Attribution 4.0 license (CC BY 4.0), so any reuse of the country results must credit DB-IP ([db-ip.com](https://db-ip.com/db/download/ip-to-country-lite)). It maps an address to the country where it is registered today, which may differ from 2019.

## Pipeline

1. **Acquisition:** each raw file is downloaded once, never modified, and hashed with SHA-256 into the chain-of-custody log.
2. **Parsing:** a regular expression for Apache's combined log format parses 100% of lines, and unmatched lines would be kept aside, not deleted. Timestamps are converted to UTC and URLs decoded up to twice.
3. **Validation and baseline:** data-quality checks (including two gaps in the record, 28 and 4 days), then daily and hourly volume, top IPs and user agents, methods and status codes.
4. **Detection:** burst (≥ 60 requests in a minute) and robust z-score volume flags, eight attack signatures mapped to OWASP 2021 and MITRE ATT&CK, brute-force logins (≥ 10 login POSTs in 10 minutes), timing and bot checks, and an Isolation Forest over eight behavioral features as a second opinion.
5. **Evidence:** decoded payloads, error-code patterns and an IOC list of IPs, URLs and signatures.
6. **Reporting:** a timeline grouped into incident sessions, impact assessed from the server's responses, charts by country, month and endpoint, re-verified hashes and a generated forensic report following NIST SP 800-86.

## Key results

| Finding | Result |
|---|---|
| Requests matching an attack signature | **28,943** (5.90%) from **6,086** IPs |
| Largest category | Admin/CMS probes: 24,301 requests (primary category) |
| Attack sessions | 8,806; the largest was 220 events in 23 minutes from one IP |
| Brute-force IPs | 4 (every login POST got a 404 or 301; the site has no login page) |
| Isolation Forest | 65 IPs flagged, 60 of them also flagged by the rules |
| Impact | 3,208 blocked (HTTP 418), 19,106 failed, 1,450 answered with the page's normal content, 1 referred for review |

- 20% of attack requests claimed to be a search-engine crawler, mostly Baiduspider. Real crawlers do not send exploits, so a crawler label never clears an IP.
- 5,744 later requests for the 1,113 web-shell file names in remote-code-execution payloads were never answered successfully. No log entry shows a successful compromise.
- CN accounted for 59% of attack requests by registered country. The busiest month was July 2019 (3,465 requests), and `/wp-login.php` alone drew 13% of attacks.
- After the analysis all 325 raw files re-verified against their SHA-256 hashes.

## Run it

**Google Colab:** upload the notebook and choose *Runtime → Run all*. CPU only; it takes about 3–5 minutes, mostly downloading the logs (8.5 MB compressed) and the DB-IP Lite file. If DB-IP cannot be downloaded, the country analysis is skipped.

**Locally:** install the root [`requirements.txt`](../requirements.txt), which covers every package this lab needs.

**Rebuild the report** from any executed copy of the notebook, for example the one run on Colab:
```bash
python report/build_apa_report.py path/to/executed_notebook.ipynb
```
Every number and figure in the PDF comes from that notebook's outputs. The script renders the PDF with headless Google Chrome.
