"""Build the Module 13 lab report as an APA 7 student paper (HTML -> PDF via headless Chrome).

Every number and figure is read from an executed notebook: the cell tagged "summary" prints a JSON summary,
and cells tagged "fig_*" hold the figures. Pointing the script at the Colab-executed notebook therefore produces
a report that matches that run exactly.

Usage:  python report/build_apa_report.py [path/to/executed_notebook.ipynb]
Output: Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf (module folder)
"""
import base64
import html
import json
import re
import subprocess
import sys
from pathlib import Path

# ---- TITLE PAGE (APA 7 student paper) ---------------------------------------------------------
TITLE = "Investigating a Year of Web Server Logs: Automated Attack Detection and Forensic Evidence Handling"
AUTHOR = "Ruthvik Nath Bandari"
AFFILIATION = "Northeastern University"
COURSE = "AAI6680: AI for Cybersecurity"
INSTRUCTOR = "Mimoza Dimodugno, PhD"
DUE_DATE = "December 11, 2026"
# -----------------------------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent
NOTEBOOK = Path(sys.argv[1]) if len(sys.argv) > 1 else MODULE / "Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb"
OUT_PDF = MODULE / "Bandari_Ruthvik_Nath_AI_IDS_lab3_Report.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def load_notebook(path: Path):
    """Return the JSON summary and write each tagged figure to report/<tag>.png."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    summary, figs = None, {}
    for cell in nb["cells"]:
        tags = cell.get("metadata", {}).get("tags", [])
        if cell["cell_type"] != "code" or not tags:
            continue
        for out in cell.get("outputs", []):
            if tags[0] == "summary" and out.get("output_type") == "stream" and out.get("name") == "stdout":
                text = "".join(out["text"])
                if "{" in text:
                    summary = json.loads(text[text.index("{"):text.rindex("}") + 1])
            png = out.get("data", {}).get("image/png")
            if tags[0].startswith("fig_") and png:
                dst = HERE / f"{tags[0]}.png"
                dst.write_bytes(base64.b64decode(png))
                figs[tags[0]] = dst
    if summary is None:
        sys.exit("No summary output found: run the notebook to the end first.")
    return summary, figs


S, FIGS = load_notebook(NOTEBOOK)
pct = lambda v, d=1: f"{100 * v:.{d}f}%"
SG, IM, B = S["signatures"], S["impact"], S["baseline"]
n_req, n_att = S["parsed"], S["attack_requests"]
cats = sorted(((k, v["primary"]) for k, v in SG.items() if v["primary"]), key=lambda kv: -kv[1])
top_cc = list(S["countries"])[0]
CC = {"CN": "China", "US": "the United States", "HK": "Hong Kong", "IN": "India", "GB": "the United Kingdom",
      "DE": "Germany", "RU": "Russia", "NL": "the Netherlands", "FR": "France", "BR": "Brazil"}
cc_share = S["countries"][top_cc] / n_att
fallback = "self.logs" in S["data_note"]

def md_inline(text: str) -> str:
    """Tiny inline formatter: *italic*, **bold**; everything else escaped."""
    t = re.sub(r'"(.+?)"', "“\\1”", text)
    t = t.replace("'", "’")
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    return t


def paras(block: str) -> str:
    return "\n".join(f"<p>{md_inline(p.strip())}</p>" for p in block.strip().split("\n\n"))


def figure(num: int, title: str, img: Path, note: str) -> str:
    return f"""
<div class="figure">
  <p class="label"><b>Figure {num}</b></p>
  <p class="ftitle"><i>{md_inline(title)}</i></p>
  <img src="{img.as_uri()}" alt="{html.escape(title)}">
  <p class="note"><i>Note.</i> {md_inline(note)}</p>
</div>"""


def table(num, title, head, rows, note):
    body = "\n".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"""
<div class="table">
  <p class="label"><b>Table {num}</b></p>
  <p class="ftitle"><i>{md_inline(title)}</i></p>
  <table><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead><tbody>{body}</tbody></table>
  <p class="note"><i>Note.</i> {md_inline(note)}</p>
</div>"""


# ---- BODY ---------------------------------------------------------------------------------------
INTRO = """
Web server logs are often the first and only record of an attack on a public site. This lab treated a year of real Apache logs as evidence: it acquired and hashed them, parsed and validated every line, detected attacks with documented rules and an unsupervised model, and produced a timeline, indicators of compromise and a chain-of-custody record.
"""

METHOD = f"""
{"The brief's file at secrepo.com/apache now returns HTTP 404, so the analysis used the same server's published daily access logs for 2019" if fallback else "The brief's log file"} (Sconzo, n.d.): {S['files']} files, each hashed with SHA-256 at acquisition and re-verified ({S['verified']}) after analysis, following NIST SP 800-86 (Kent et al., 2006). A regular expression for Apache's combined log format extracted IP address, timestamp, method, URL, status, size, referrer and user agent from {S['total_lines']:,} lines, {"all of which parsed" if S['parsed'] == S['total_lines'] else f"of which {S['parsed']:,} parsed"}. Timestamps were converted to UTC and URLs decoded twice, because attackers encode payloads.

Detection combined {S['n_signatures']} signature rules on the decoded URLs, each mapped to OWASP (2021) and MITRE ATT&CK (MITRE, n.d.), with behavioral rules: a burst of {S['rules']['burst_per_minute']} or more requests a minute, volume outliers by robust z-score (Iglewicz & Hoaglin, 1993), {S['rules']['bruteforce_attempts']} login POSTs within {S['rules']['bruteforce_window_min']} minutes, and IPs whose requests were mostly 404s. An Isolation Forest (Liu et al., 2008) scored per-IP behavior independently of the rules.
"""

RESULTS = f"""
The baseline was {B['median requests per day']:,.0f} requests on a median day from {B['unique IPs']:,.0f} IPs; {pct(B['share of 2xx'])} of responses succeeded and {pct(B['share of 4xx'])} were client errors. Validation found {S['quality']['exact duplicate lines']:,} duplicate lines, kept as evidence,{" timestamps written out of order by Apache's logging," if S['backward_ts'] else ""} and {S['missing_days']} days with no entries (the longest gap {S['longest_gap']} days), which limit any conclusion about those periods (Figure 1).

In total, {n_att:,} requests ({pct(n_att / n_req)}) from {S['attack_ips']:,} IPs matched a signature, grouped into {S['sessions']:,} attack sessions (Table 1; Figure 2). By primary category: {", ".join(f"{k} {v:,}" for k, v in cats)}. The largest group, {cats[0][0]}, was automated reconnaissance. Attack traffic was not concentrated at night ({pct(S['night']['attack share at night (00–05)'])} of attacks against {pct(S['night']['all-traffic share at night'])} of all requests between midnight and 5 a.m.), consistent with round-the-clock automation. User agents could not be trusted: {pct(S['spoof']['share'])} of attack requests claimed to come from a search-engine crawler. The brute-force rule caught {S['bruteforce_ips']} IPs{", all posting to login pages that do not exist" if set(S['login_statuses']) <= {"404", "301", 404, 301} else ""}; the server returned no 401 or 403 responses, so there were no failed logins to record; and {S['scanners']} IPs behaved as scanners. Bursts of at least {S['rules']['burst_per_minute']} requests a minute came from {S['burst_ips']} IPs, {"but no site-wide spike suggested a distributed flood" if not S['spike_minutes'] else f"and {S['spike_minutes']} site-wide spike minutes were found"}. The Isolation Forest flagged {S['model']['flagged']} IPs, {S['model']['agree']} of them also caught by rules. Most attack requests came from addresses registered in {CC.get(top_cc, top_cc)} ({pct(cc_share)}), and the most targeted endpoint was {list(S['top_targets'])[0]} (Figure 3).
"""

ANALYSIS = f"""
The server's answers show the impact (Table 2). {IM.get('blocked (418)', 0):,} attack requests were apparently rejected by a server rule (HTTP 418), {IM.get('failed (4xx/5xx)', 0):,} failed, and {IM.get('answered, same as normal page', 0):,} received a response the size of the page's normal content, so the payload was most likely ignored. Only {S['review']} answered {"request" if S['review'] == 1 else "requests"} differed from normal and {"was" if S['review'] == 1 else "were"} referred for review. To correlate evidence, the {S['shell_check']['shell filenames named in RCE payloads']:,} PHP file names inside remote-code-execution payloads, where attackers try to plant shells, were traced through the logs: {S['shell_check']['later requests to them']:,} requests asked for files with those names{", and none was answered successfully" if not S['shell_check']['statuses'].get('200', S['shell_check']['statuses'].get(200, 0)) else ", some successfully, which needs review"}. No entry shows a successful compromise.

For legal use the findings rest on reproducible steps: hashed raw evidence, every line accounted for, written rules with their reasons, and exported artifacts that are hashed in a chain-of-custody log. Five limits must be stated. Access logs record requests, not what the application did. An IP address identifies a connection, not a person. Country data reflect today's registrations, not 2019's. Missing days cannot be examined. Signatures detect only what they describe, so the unsupervised model serves as a check, not as evidence on its own.
"""

REFERENCES = [
    "DB-IP. (2026). <i>IP to Country Lite</i> [Data set]. https://db-ip.com/db/download/ip-to-country-lite",
    "Iglewicz, B., &amp; Hoaglin, D. C. (1993). <i>How to detect and handle outliers</i>. ASQC Quality Press.",
    "Kent, K., Chevalier, S., Grance, T., &amp; Dang, H. (2006). <i>Guide to integrating forensic techniques into incident "
    "response</i> (NIST Special Publication 800-86). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.SP.800-86",
    "Liu, F. T., Ting, K. M., &amp; Zhou, Z.-H. (2008). Isolation forest. In <i>2008 Eighth IEEE International Conference on "
    "Data Mining</i> (pp. 413–422). IEEE. https://doi.org/10.1109/ICDM.2008.17",
    "MITRE. (n.d.). <i>MITRE ATT&amp;CK Enterprise matrix</i>. https://attack.mitre.org/",
    "OWASP Foundation. (2021). <i>OWASP Top 10: 2021</i>. https://owasp.org/Top10/",
    "Sconzo, M. (n.d.). <i>SecRepo: Samples of security related data</i>. https://www.secrepo.com/",
]


def body_word_count() -> int:
    return len(re.findall(r"\S+", re.sub(r"[*]", "", " ".join([INTRO, METHOD, RESULTS, ANALYSIS]))))


TABLE1 = [[k, f"{v['requests']:,}", f"{v['primary']:,}", f"{v['ips']:,}"] for k, v in SG.items()]
TABLE2 = [[k, f"{v:,}", pct(v / IM['total'])] for k, v in IM.items() if k != "total"]


def build_html() -> str:
    refs_html = "\n".join(f'<p class="ref">{r}</p>' for r in REFERENCES)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title>
<style>
  @page {{ size: letter; margin: 1in;
          @top-right {{ content: counter(page); font: 12pt "Times New Roman", serif; }} }}
  html {{ font: 12pt/2 "Times New Roman", Times, serif; color: #000; }}
  body {{ margin: 0; }}
  p {{ margin: 0; text-indent: 0.5in; text-align: left; }}
  h1 {{ font-size: 12pt; font-weight: bold; margin: 0; line-height: 2; break-after: avoid; text-align: center; }}
  .label, .ftitle {{ break-after: avoid; }}
  .title-page {{ text-align: center; page-break-after: always; padding-top: 2in; }}
  .title-page p {{ text-indent: 0; text-align: center; }}
  .title-page .t {{ font-weight: bold; margin-bottom: 2em; }}
  .paper-title {{ text-align: center; font-weight: bold; }}
  .figure, .table {{ break-inside: avoid; margin: 0 0 1em; }}
  .figure p, .table p {{ text-indent: 0; }}
  .figure img {{ max-width: 100%; max-height: 6.85in; display: block; margin: 0.15in auto; }}
  table {{ width: 100%; border-collapse: collapse; line-height: 1.4; margin: 0.1in 0; font-size: 10pt; }}
  th, td {{ text-align: left; vertical-align: top; padding: 3pt 5pt; }}
  thead th {{ border-top: 1px solid #000; border-bottom: 1px solid #000; font-weight: normal; }}
  tbody tr:last-child td {{ border-bottom: 1px solid #000; }}
  .refs, .float-page {{ page-break-before: always; }}
  .ref {{ text-indent: -0.5in; padding-left: 0.5in; }}
</style></head><body>

<section class="title-page">
  <p class="t">{html.escape(TITLE)}</p>
  <p>{html.escape(AUTHOR)}</p>
  <p>{html.escape(AFFILIATION)}</p>
  <p>{html.escape(COURSE)}</p>
  <p>{html.escape(INSTRUCTOR)}</p>
  <p>{html.escape(DUE_DATE)}</p>
</section>
<p class="paper-title" style="text-indent:0">{html.escape(TITLE)}</p>
{paras(INTRO)}
<h1>Method</h1>
{paras(METHOD)}
<h1>Results</h1>
{paras(RESULTS)}
<h1>Impact and Evidentiary Value</h1>
{paras(ANALYSIS)}
<section class="refs">
  <h1>References</h1>
  {refs_html}
</section>
<section class="float-page">
{table(1, "Signature Rule Matches", ["Rule", "Requests matched (any)", "Primary category", "Distinct IPs"], TABLE1,
       "A request can match more than one rule; its primary category is the first rule it matches in this order. Rules run on URLs decoded twice; the scanner rule runs on the user agent.")}
{table(2, "How the Server Answered Attack Requests", ["Outcome", "Requests", "Share"], TABLE2,
       "HTTP 418 marks requests rejected by a server rule. “Same as normal page” means the response size fell within the "
       "1st–99th percentile (±2%) of normal responses for that page.")}
</section>
<section class="float-page">
{figure(1, "Baseline Traffic", FIGS["fig_baseline"], "Top: requests per day; the flat stretch is a gap in the logs. Middle: requests by server-local hour. Bottom: requests per IP over the year.")}
</section>
<section class="float-page">
{figure(2, "Forensic Timeline of Attack Events", FIGS["fig_timeline"], "Each marker is one week of attack requests in a primary category; marker size grows with the number of requests. The empty stretch is the gap in the logs.")}
</section>
<section class="float-page">
{figure(3, "Attack Sources, Frequency and Targets", FIGS["fig_attacks"], "Top: country of the source IP from DB-IP Lite (DB-IP, 2026), current registrations. Middle: attack requests per month. Bottom: most targeted endpoints.")}
</section>
</body></html>"""


def main() -> None:
    html_path = HERE / "Module13_Lab_Report_APA.html"
    html_path.write_text(build_html(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={OUT_PDF}", html_path.as_uri()],
                   check=True, capture_output=True)
    print(f"Source notebook: {NOTEBOOK.name}")
    print(f"Body word count: {body_word_count()}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
