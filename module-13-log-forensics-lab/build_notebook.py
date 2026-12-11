"""Build the Module 13 lab notebook (cells defined here; executed with nbconvert or in Colab).

Usage:  python build_notebook.py
Output: Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "Bandari_Ruthvik_Nath_AI_IDS_lab3.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s, tag=None):
    cell = nbf.v4.new_code_cell(s.strip("\n"))
    if tag:
        cell.metadata["tags"] = [tag]
    cells.append(cell)


md(r"""
# Forensic Analysis of a Year of Apache Access Logs: Parsing, Attack Detection and Evidence Handling

**AI for Cybersecurity, Module 13 Lab** · Ruthvik Nath Bandari · Northeastern University

This notebook investigates real web-server logs the way an incident responder would: it acquires the evidence and
records hashes, parses and validates every line, sets a baseline of normal traffic, detects attacks with documented
rules (plus an unsupervised model as a second opinion), extracts payloads and indicators of compromise (IOCs), and ends
with a timeline, an incident summary and a chain-of-custody record.

**Data.** The brief points to `https://www.secrepo.com/apache/access.log.gz`. That file now returns HTTP 404, so the
notebook tries it first and otherwise uses the same site's published daily Apache logs
(`https://www.secrepo.com/self.logs/`, SecRepo, Sconzo, n.d.) for **calendar year 2019**: the same kind of real access
logs, from the same server, over a full year. Country lookups use the free DB-IP Lite database (DB-IP, 2026).

**Runtime:** Google Colab, *Runtime → Run all*. CPU only; about 3–5 minutes, mostly downloading.

| Brief item | Where |
|---|---|
| Download and parse with regex: timestamp, IP, method, URL, status, user agent | 1.1–1.2 |
| Normalization and timestamp conversion | 1.3 |
| Data-quality checks and validation for forensic integrity | 1.4 |
| Baseline: request patterns, common IPs, user agents, status codes; structured DataFrame and statistics | 1.5 |
| High-volume IPs (potential DDoS) | 2.1 |
| Attack signatures: SQL injection, traversal, brute-force logins and more | 2.2–2.3 |
| Temporal patterns: unusual hours, rapid requests, bots | 2.4 |
| Unsupervised second opinion (Isolation Forest) | 2.5 |
| Evidence: payloads, failed authentication, error-code patterns | 2.6 |
| IOCs: IPs, signatures, malicious URLs | 2.7 |
| Forensic timeline | 3.1 |
| Incident summary and impact | 3.2 |
| Visualizations: countries, attacks over time, targeted endpoints | 3.3 |
| Evidence preservation and chain of custody | 3.4 |
| Court-ready forensic report | 3.5 |
""")

md(r"""
## Setup

All detection thresholds are collected here, each with its reason, so that a reviewer can see and challenge them in one
place.
""")

code(r'''
import gzip, hashlib, io, ipaddress, json, platform, re, time, urllib.parse, warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import sklearn
from IPython.display import Markdown, display
from sklearn.ensemble import IsolationForest

T0 = time.time()
warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
SEED = 42
CASE_ID = "AAI6680-M13-2019-SECREPO"
EXAMINER = "Ruthvik Nath Bandari"
EVIDENCE_DIR = Path("evidence")          # raw downloads and exported artifacts
EVIDENCE_DIR.mkdir(exist_ok=True)
pd.set_option("display.width", 170)
pd.set_option("display.max_colwidth", 90)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

# Detection thresholds and their justification
RULES = {
    "burst_per_minute": 60,     # one request a second for a full minute: well above a person browsing this static site
    "robust_z": 3.5,            # modified z-score cut-off for outliers (Iglewicz & Hoaglin, 1993)
    "bruteforce_attempts": 10,  # login POSTs from one IP ...
    "bruteforce_window_min": 10,  # ... within this many minutes
    "scanner_404_share": 0.5,   # an IP whose requests mostly hit missing pages is enumerating, not browsing
    "scanner_min_requests": 20,  # ... judged only once it has made enough requests
    "regular_cv": 0.1,          # inter-arrival times this regular (coefficient of variation) suggest a script
    "regular_min_requests": 50,
}
VERSIONS = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "scikit-learn": sklearn.__version__}
print(json.dumps(VERSIONS), "\n", json.dumps(RULES, indent=1))
''')

md(r"""
## Step 1 · Log parsing and baseline analysis

### 1.1 Acquiring the evidence

Each raw file is downloaded once, never modified, and hashed with SHA-256 at acquisition. The hashes go into the
chain-of-custody log (Step 3.4), so anyone can later prove that the analysis used exactly these bytes (Kent et al., 2006).
""")

code(r'''
BRIEF_URL = "https://www.secrepo.com/apache/access.log.gz"
DAILY_BASE = "https://www.secrepo.com/self.logs/"
CUSTODY = []                     # chain-of-custody entries


def custody(action, item, sha256=None, detail=""):
    CUSTODY.append({"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "examiner": EXAMINER,
                    "action": action, "item": item, "sha256": sha256, "detail": detail})


def fetch(url, tries=5):
    """Download with retries: the server occasionally drops connections under parallel load."""
    for k in range(tries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code in (200, 404):
                return r.status_code, r.content
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    return 0, b""


status, blob = fetch(BRIEF_URL)
if status == 200 and blob[:2] == b"\x1f\x8b":
    SOURCES = {"access.log.gz": (BRIEF_URL, blob)}
    DATA_NOTE = "the file named in the brief"
else:
    print(f"{BRIEF_URL} returned HTTP {status}; using the server's daily logs for 2019 instead")
    index = fetch(DAILY_BASE)[1].decode("utf-8", errors="replace")
    names = sorted(set(re.findall(r"access\.log\.2019-\d\d-\d\d\.gz", index)))
    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda n: (n, fetch(DAILY_BASE + n)), names))
    SOURCES = {n: (DAILY_BASE + n, b) for n, (s, b) in got if s == 200}
    missing = [n for n, (s, _) in got if s != 200]
    if missing:
        print(f"WARNING: {len(missing)} daily files could not be downloaded: {missing[:5]}")
    DATA_NOTE = f"{len(SOURCES)} daily 2019 logs from {DAILY_BASE}"

for name, (url, b) in SOURCES.items():
    (EVIDENCE_DIR / name).write_bytes(b)
    custody("acquired", name, hashlib.sha256(b).hexdigest(), url)
ALL_HASH = hashlib.sha256("".join(c["sha256"] for c in CUSTODY).encode()).hexdigest()
print(f"acquired {len(SOURCES)} file(s), {sum(len(b) for _, b in SOURCES.values()) / 1e6:.1f} MB compressed; "
      f"combined SHA-256 of all file hashes: {ALL_HASH[:16]}…")
display(pd.DataFrame(CUSTODY).head(3))
''')

md(r"""
### 1.2 Parsing with a regular expression

Apache's *combined* log format is `IP ident user [time] "request" status size "referrer" "user agent"` (Apache Software
Foundation, n.d.). The request field is parsed in a second step, because attackers put quotes, spaces and backslashes
inside URLs. Lines that do not match are **kept aside, not deleted**: a forensic parser must account for every line.
""")

code(r'''
LOG_RE = re.compile(
    r'^(?P<ip>\S+) (?P<ident>\S+) (?P<user>\S+) \[(?P<time>[^\]]+)\] '
    r'"(?P<request>(?:[^"\\]|\\.)*)" (?P<status>\d{3}) (?P<size>\S+)'
    r'(?: "(?P<referrer>(?:[^"\\]|\\.)*)" "(?P<ua>(?:[^"\\]|\\.)*)")?')
REQ_RE = re.compile(r"^(?P<method>[A-Z]{3,10}) (?P<url>.+?)(?: (?P<protocol>HTTP/\d(?:\.\d)?))?$")

records, rejected = [], []
for name, (url, blob) in SOURCES.items():
    for n, line in enumerate(gzip.decompress(blob).decode("utf-8", errors="replace").splitlines(), 1):
        m = LOG_RE.match(line)
        if m:
            rec = m.groupdict()
            rec.update({"source_file": name, "line_no": n, "raw": line})
            records.append(rec)
        elif line.strip():
            rejected.append({"source_file": name, "line_no": n, "raw": line})
logs = pd.DataFrame(records)
req = logs["request"].str.extract(REQ_RE)
logs = pd.concat([logs, req], axis=1)
TOTAL_LINES = len(logs) + len(rejected)
print(f"{TOTAL_LINES:,} non-empty lines; parsed {len(logs):,} ({len(logs) / TOTAL_LINES:.3%}); "
      f"rejected {len(rejected):,}; requests without a valid method/URL: {req['method'].isna().sum():,}")
display(pd.DataFrame(rejected).head(3))
''')

md(r"""
### 1.3 Normalization

- **Time:** the server logged local time with its UTC offset (−0800 in winter, −0700 in summer). Everything is
  converted to UTC so events sort correctly across the daylight-saving change. The local hour is kept for time-of-day
  analysis.
- **URL:** attackers encode payloads (`%27` for `'`, `%2e%2e` for `..`, sometimes twice), so each URL is decoded up to
  twice into `url_decoded`. Rules run on the decoded text and the original is kept as evidence.
- **Other fields:** size `-` becomes 0, missing referrer or user agent `-` becomes empty, and the path and query are
  split apart.
""")

code(r'''
logs["ts_utc"] = pd.to_datetime(logs["time"], format="%d/%b/%Y:%H:%M:%S %z", errors="coerce", utc=True)
logs["hour_local"] = logs["time"].str.slice(12, 14).astype(int)
logs["status"] = logs["status"].astype(int)
logs["size"] = pd.to_numeric(logs["size"].replace("-", "0"), errors="coerce").fillna(0).astype(int)
for col in ["referrer", "ua"]:
    logs[col] = logs[col].fillna("").replace("-", "")
logs["url"] = logs["url"].fillna("")


def decode(u):
    once = urllib.parse.unquote_plus(u)
    return urllib.parse.unquote_plus(once)


logs["url_decoded"] = logs["url"].map(decode)
logs["path"] = logs["url"].str.split("?", n=1).str[0]
logs["query"] = logs["url"].str.split("?", n=1).str[1].fillna("")
logs = logs.sort_values(["ts_utc", "source_file", "line_no"]).reset_index(drop=True)
logs["event_id"] = [f"E{i:06d}" for i in range(len(logs))]
print(logs[["event_id", "ts_utc", "ip", "method", "path", "status", "size", "ua"]].head(3).to_string())
print("\ntime span (UTC):", logs["ts_utc"].min(), "to", logs["ts_utc"].max())
''')

md(r"""
### 1.4 Data quality and validation

Each check below either confirms that a field can be trusted or counts the records that need care in the analysis.
None of them deletes evidence.
""")

code(r'''
def valid_ip(x):
    try:
        ipaddress.ip_address(x)
        return True
    except ValueError:
        return False


within_file_backsteps = int(sum((pd.to_datetime(g.sort_values("line_no")["time"], format="%d/%b/%Y:%H:%M:%S %z",
                                                utc=True).diff().dt.total_seconds() < 0).sum()
                                for _, g in logs.groupby("source_file")))
span_days = pd.date_range(logs["ts_utc"].min().normalize(), logs["ts_utc"].max().normalize(), freq="D")
seen_days = set(logs["ts_utc"].dt.normalize())
missing_days = [d for d in span_days if d not in seen_days]
gaps_txt = []
for d in missing_days:
    if gaps_txt and (d - gaps_txt[-1][1]).days == 1:
        gaps_txt[-1][1] = d
    else:
        gaps_txt.append([d, d])
LOG_GAPS = [(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"), (b - a).days + 1) for a, b in gaps_txt]
QUALITY = pd.Series({
    "days in the period with no log entries": len(missing_days),
    "lines rejected by the parser": len(rejected),
    "requests with no valid method/URL": int(logs["method"].isna().sum()),
    "invalid IP addresses": int((~logs["ip"].map(valid_ip)).sum()),
    "unparseable timestamps": int(logs["ts_utc"].isna().sum()),
    "timestamps going backwards inside a file": within_file_backsteps,
    "exact duplicate lines": int(logs["raw"].duplicated().sum()),
    "missing user agent": int((logs["ua"] == "").sum()),
    "missing referrer": int((logs["referrer"] == "").sum()),
    "non-standard methods (not GET/POST/HEAD)": int((~logs["method"].isin(["GET", "POST", "HEAD"]) &
                                                    logs["method"].notna()).sum()),
}, name="records")
display(QUALITY.to_frame())
logs["method"] = logs["method"].fillna("INVALID")
print("Gaps in the record (first day, last day, days):", [g for g in LOG_GAPS if g[2] >= 2])
print("A gap means no evidence for that period, not that nothing happened; it is reported as a limitation.\n")
print("Duplicates are kept: two identical requests in the same second are plausible for bots and are evidence too.\n"
      "Backward steps are expected: Apache stamps each line with the time a request ARRIVED but writes it when the\n"
      "response FINISHES, so a slow download is logged after faster requests that started later. Sorting by the\n"
      "timestamp (Step 1.3) restores the true order without changing any record.")
''')

md(r"""
### 1.5 Baseline: what normal traffic looks like

The baseline describes the whole year before any detection: volume per day and per hour, the busiest IPs and user
agents, methods and status codes, and the distribution of requests per IP. Later rules are judged against it.
""")

code(r'''
daily = logs.set_index("ts_utc").resample("D").size()
per_ip = logs.groupby("ip").size().sort_values(ascending=False)
BASE = {
    "requests": len(logs), "unique IPs": logs["ip"].nunique(), "days with data": int((daily > 0).sum()),
    "median requests per day": float(daily[daily > 0].median()),
    "median requests per IP": float(per_ip.median()), "95th pct requests per IP": float(per_ip.quantile(0.95)),
    "share of 2xx": float((logs["status"] // 100 == 2).mean()), "share of 4xx": float((logs["status"] // 100 == 4).mean()),
}
display(pd.Series(BASE).to_frame("value").round(3))
display(pd.concat([logs["status"].value_counts().head(8).rename("count"),
                   logs["status"].value_counts(normalize=True).head(8).rename("share").round(4)], axis=1).T)
display(logs["method"].value_counts().to_frame("requests").T)
top_ua = logs["ua"].replace("", "(none)").value_counts().head(8)
display(top_ua.to_frame("requests"))

fig, ax = plt.subplots(3, 1, figsize=(7.6, 10))
ax[0].plot(daily.index, daily.values, lw=0.9)
ax[0].set_title("Requests per day, 2019")
ax[0].set_ylabel("requests")
ax[1].bar(range(24), logs.groupby("hour_local").size().reindex(range(24), fill_value=0), color="#4c72b0")
ax[1].set_title("Requests by local hour of day")
ax[1].set_xlabel("hour (server local time)")
ax[1].set_ylabel("requests")
ax[2].hist(np.log10(per_ip.values), bins=50, color="#55a868")
ax[2].set_title("Requests per IP over the year (log₁₀ scale)")
ax[2].set_xlabel("log₁₀(requests)")
ax[2].set_ylabel("IPs")
plt.tight_layout()
plt.show()
''', tag="fig_baseline")

md(r"""
## Step 2 · Anomaly detection and evidence extraction

### 2.1 High-volume sources (potential DoS)

Two complementary tests look for floods:
- **Burst rate.** An IP that sends at least 60 requests in a single minute is flagged; no person reading this static
  site needs one page a second for a full minute.
- **Yearly volume.** An IP is flagged when its total volume is an outlier by the robust modified z-score
  (Iglewicz & Hoaglin, 1993), computed on log volume with the median and MAD. These are not distorted by the very
  outliers being searched for, unlike the mean and standard deviation.

The site-wide request rate per minute is also checked, because a *distributed* flood would show up there without any
single IP standing out.
""")

code(r'''
ua_mode = logs.groupby("ip")["ua"].agg(lambda s: s.mode().iat[0] if len(s) else "")   # each IP's usual user agent
CRAWLER_RE = r"bot|crawl|spider|slurp|fetcher"
minute = logs["ts_utc"].dt.floor("min")
ip_min = logs.groupby(["ip", minute]).size()
burst = ip_min[ip_min >= RULES["burst_per_minute"]].reset_index(name="requests")
burst_ips = burst.groupby("ip")["requests"].agg(["max", "size"]).rename(columns={"max": "peak/min", "size": "burst minutes"})


def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 0.6745 * (x - med) / mad if mad else np.zeros_like(x)


z = pd.Series(robust_z(np.log10(per_ip.values)), index=per_ip.index)
volume_ips = z[z > RULES["robust_z"]]
site_min = logs.groupby(minute).size()
site_z = pd.Series(robust_z(site_min.values.astype(float)), index=site_min.index)
spikes = site_min[site_z > 10]
top_share = (logs.assign(m=minute)[minute.isin(spikes.index)].groupby("m")["ip"]
             .agg(lambda s: s.value_counts(normalize=True).iloc[0]))
HIGH_VOLUME = burst_ips.join(per_ip.rename("year total"), how="outer").join(z.rename("robust z"))
HIGH_VOLUME = HIGH_VOLUME[HIGH_VOLUME.index.isin(burst_ips.index) | HIGH_VOLUME.index.isin(volume_ips.index)].copy()
HIGH_VOLUME["declared crawler"] = ua_mode.reindex(HIGH_VOLUME.index).str.contains(CRAWLER_RE, case=False, regex=True)
print(f"{HIGH_VOLUME['declared crawler'].sum()} of the {len(HIGH_VOLUME)} heavy IPs declare themselves search-engine or SEO "
      "crawlers; they are recorded but not treated as attackers unless other evidence implicates them.")
print(f"IPs with a burst of ≥{RULES['burst_per_minute']} requests/minute: {len(burst_ips)}; "
      f"yearly-volume outliers (robust z > {RULES['robust_z']}): {len(volume_ips)}")
if len(spikes):
    print(f"site-wide spike minutes (robust z > 10): {len(spikes)}; in {(top_share > 0.5).mean():.0%} of them one IP "
          "sent most of the traffic.")
else:
    print("site-wide spike minutes (robust z > 10): none, so there is no sign of a distributed flood; the heavy "
          "sources are individual clients.")

display(HIGH_VOLUME.sort_values("year total", ascending=False).head(10))
''')

md(r"""
### 2.2 Attack signatures

Each rule targets one technique, is matched against the decoded URL, and is mapped to OWASP (2021) and MITRE ATT&CK
(MITRE, n.d.). The patterns are deliberately specific: for example, SQL injection needs SQL *syntax* such as
`UNION SELECT`, `' OR 1=` or `SLEEP(`, not just the word "select", so that ordinary URLs do not match. A request can
match more than one rule; its primary category is the first match in the table's order.
""")

code(r'''
SIGNATURES = pd.DataFrame([
    ("SQL injection", r"union[\s/*+()]+(all[\s/*+]+)?select|'\s*(or|and)\s*['(\d]|\bsleep\s*\(\s*\d|benchmark\s*\(|"
     r"information_schema|extractvalue\s*\(|updatexml\s*\(|concat\s*\(.*0x[0-9a-f]+|;\s*drop\s+table",
     "A03 Injection", "T1190", "SQL syntax in a parameter: attempt to read or alter the database"),
    ("Remote code execution", r"<\?php|\beval\s*\(|\bassert\s*\(|call_user_func|invokefunction|passthru|"
     r"shell_exec|system\s*\(|base64_decode\s*\(|\$_(get|post|request)\[",
     "A03 Injection", "T1190", "PHP or framework code in the request: attempt to run commands (e.g. ThinkPHP RCE)"),
    ("Command injection", r";\s*(wget|curl|cat|sh|bash|nc|chmod)\b|\|\s*(sh|bash)\b|/bin/(sh|bash)|\$\([a-z]",
     "A03 Injection", "T1059", "Shell syntax in a parameter: attempt to run OS commands"),
    ("Path traversal", r"\.\./|\.\.\\|/etc/passwd|/etc/shadow|boot\.ini|win\.ini|/proc/self",
     "A01 Broken Access Control", "T1083", "Climbing out of the web root to read system files"),
    ("Cross-site scripting", r"<script|javascript:|onerror\s*=|onload\s*=|<svg[^>]*on\w+=",
     "A03 Injection", "T1189", "Script injected into a parameter to run in a visitor's browser"),
    ("Sensitive file probe", r"/\.env\b|/\.git/|wp-config|/\.aws/|/\.ssh/|\.(bak|old|sql|swp)$|/phpinfo\.php|"
     r"/server-status|/web\.config",
     "A05 Security Misconfiguration", "T1083", "Looking for leaked configuration, credentials or source code"),
    ("Admin/CMS probe", r"phpmyadmin|/wp-admin|/wp-login|xmlrpc\.php|/administrator|/manager/html|/admin(\.php|/|$)|"
     r"/cgi-bin/|/plus/|/dede/|/install/",
     "A05 Security Misconfiguration", "T1595", "Searching for admin panels or CMS components to attack"),
    ("Scanner tool", r"__UA__", "—", "T1595.002", "User agent of a known attack scanner (sqlmap, Nikto, Nmap, ...)"),
], columns=["category", "pattern", "OWASP 2021", "MITRE ATT&CK", "why it matters"])
SCANNER_UA = r"sqlmap|nikto|nmap|masscan|zgrab|nuclei|dirbuster|gobuster|wpscan|acunetix|nessus|openvas|w3af|morfeus|zmeu"

text = logs["url_decoded"].str.lower()
hits = {}
for _, r in SIGNATURES.iterrows():
    if r["pattern"] == "__UA__":
        hits[r["category"]] = logs["ua"].str.contains(SCANNER_UA, case=False, regex=True)
    else:
        hits[r["category"]] = text.str.contains(r["pattern"], regex=True)
HITS = pd.DataFrame(hits)
CAT_COLORS = dict(zip(HITS.columns, plt.cm.tab10.colors))       # one color per category in every figure
logs["attack_type"] = HITS.idxmax(axis=1).where(HITS.any(axis=1), "")
logs["n_rules"] = HITS.sum(axis=1)
sig_summary = pd.DataFrame({"requests": HITS.sum(), "unique IPs": [logs.loc[HITS[c], "ip"].nunique() for c in HITS],
                            "primary-category requests": logs["attack_type"].value_counts().reindex(HITS.columns,
                                                                                                    fill_value=0)})
display(SIGNATURES.drop(columns="pattern").merge(sig_summary, left_on="category", right_index=True))
print(f"{(logs['attack_type'] != '').sum():,} requests ({(logs['attack_type'] != '').mean():.2%}) matched at least one "
      "signature.\nOne decoded example per category, to show what each rule catches:")
for _, r in SIGNATURES.iterrows():
    c = r["category"]
    ex = logs.loc[HITS[c], "url_decoded" if c != "Scanner tool" else "ua"]
    if not len(ex):
        continue
    sample = ex.iloc[len(ex) // 2]
    m = re.search(SCANNER_UA if r["pattern"] == "__UA__" else r["pattern"], sample.lower())
    a = max(0, m.start() - 35) if m else 0
    print(f"  {c:22s} …{sample[a:a + 100]}…")
''')

md(r"""
### 2.3 Brute-force login attempts and failed authentication

A brute-force attack shows up as many POST requests to a login endpoint from one IP in a short window. The rule flags
an IP that sends at least 10 login POSTs within 10 minutes. Failed authentication is read from the status codes:
401 (unauthorized) and 403 (forbidden). This site runs no CMS, so login attempts land on pages that do not exist. That
is itself evidence that the attempts were automated: a real user would not try to log in to a site without a login
page.
""")

code(r'''
LOGIN_RE = r"wp-login\.php|xmlrpc\.php|/login|/signin|/user/login|/administrator/index\.php|/admin/login|/auth\b"
login_posts = logs[(logs["method"] == "POST") & logs["path"].str.contains(LOGIN_RE, case=False, regex=True)].copy()
window = f"{RULES['bruteforce_window_min']}min"
bf_rows = []
for ip, g in login_posts.groupby("ip"):
    counts = g.set_index("ts_utc").sort_index()["path"].rolling(window).count()
    if counts.max() >= RULES["bruteforce_attempts"]:
        bf_rows.append({"ip": ip, "login POSTs": len(g), f"max in {window}": int(counts.max()),
                        "first": g["ts_utc"].min(), "last": g["ts_utc"].max(),
                        "statuses": dict(g["status"].value_counts())})
BRUTE = pd.DataFrame(bf_rows).set_index("ip") if bf_rows else pd.DataFrame()
failed_auth = logs[logs["status"].isin([401, 403])]
print(f"login POSTs: {len(login_posts):,} from {login_posts['ip'].nunique()} IPs; brute-force IPs "
      f"(≥{RULES['bruteforce_attempts']} in {window}): {len(BRUTE)}")
print(f"failed-authentication responses (401/403): {len(failed_auth):,}")
print("status codes returned to login POSTs:", dict(login_posts["status"].value_counts()))
display(BRUTE.sort_values("login POSTs", ascending=False).head(10) if len(BRUTE) else "no brute-force IPs")
''')

md(r"""
### 2.4 Temporal patterns: unusual hours, rapid requests and bots

- **Unusual hours.** Attack requests are compared with all traffic by local hour of day.
- **Rapid successive requests.** For each IP, the shortest gaps between consecutive requests show machine speed.
- **Automated behavior.** An IP is labeled a bot when one of these holds:
  - it declares itself in the user agent (bot, crawler, spider);
  - it sends no user agent at all;
  - its timing is machine-regular, with a coefficient of variation of the gaps below 0.1 over at least 50 requests.
""")

code(r'''
att = logs["attack_type"] != ""
hour_all = logs.groupby("hour_local").size() / len(logs)
hour_att = logs[att].groupby("hour_local").size().reindex(range(24), fill_value=0) / max(att.sum(), 1)
night = [0, 1, 2, 3, 4, 5]
order = logs.sort_values(["ip", "ts_utc"]).index          # keep the chronological row order of `logs` intact
logs.loc[order, "gap_s"] = logs.loc[order].groupby("ip")["ts_utc"].diff().dt.total_seconds()
gaps = logs.groupby("ip")["gap_s"].agg(["count", "median", "mean", "std"])
gaps["cv"] = gaps["std"] / gaps["mean"]
bot_declared = ua_mode.str.contains(CRAWLER_RE, case=False, regex=True)
no_ua = ua_mode == ""
regular = (gaps["count"] >= RULES["regular_min_requests"]) & (gaps["cv"] < RULES["regular_cv"])
rapid = gaps[(gaps["count"] >= 20) & (gaps["median"] < 1)]
crawler_attack = logs.loc[att, "ua"].str.contains(CRAWLER_RE, case=False, regex=True)
SPOOF = {"attack requests with a crawler user agent": int(crawler_attack.sum()),
         "share": float(crawler_attack.mean()),
         "top claimed": logs.loc[att & logs["ua"].str.contains(CRAWLER_RE, case=False, regex=True), "ua"]
         .str.extract(r"(\w*(?:bot|spider|crawl)\w*)", flags=re.I)[0].value_counts().head(3).to_dict()}
print(f"User agents are self-reported: {SPOOF['share']:.0%} of attack requests claimed to be a search-engine crawler "
      f"({SPOOF['top claimed']}). Real crawlers do not send exploits, so these are spoofed; a crawler label never clears an IP here.")
TEMPORAL = {"attack share at night (00–05)": float(hour_att[night].sum()), "all-traffic share at night": float(hour_all[night].sum()),
            "IPs with median gap < 1 s (≥20 req)": int(len(rapid)), "declared bots": int(bot_declared.sum()),
            "IPs with no user agent": int(no_ua.sum()), "machine-regular IPs": int(regular.sum())}
display(pd.Series(TEMPORAL).to_frame("value").round(3))
print(f"Attacks are {'not ' if TEMPORAL['attack share at night (00–05)'] <= TEMPORAL['all-traffic share at night'] else ''}"
      f"concentrated at night ({TEMPORAL['attack share at night (00–05)']:.1%} vs {TEMPORAL['all-traffic share at night']:.1%} "
      "of all traffic): automated scanners run around the clock, so time of day is a weak signal here.")
''')

md(r"""
### 2.5 Second opinion: an unsupervised model

Rules only find what they were written for. To look for IPs that behave oddly in ways no rule anticipated, an Isolation
Forest (Liu et al., 2008) scores every IP with at least 10 requests on eight behavioral features:
- volume
- distinct paths
- share of 404s
- share of POSTs
- share at night
- median gap between requests
- share with no user agent
- share of 418 (blocked) responses

The features deliberately exclude the signature hits. The model has no labels, so its 1% most isolated IPs are
compared with the rule-based findings: agreement raises confidence, and IPs flagged only by the model are leads for an
analyst, not conclusions.
""")

code(r'''
g = logs.groupby("ip")
FEAT = pd.DataFrame({
    "log_requests": np.log10(g.size()), "distinct_paths": np.log10(g["path"].nunique()),
    "share_404": g["status"].apply(lambda s: (s == 404).mean()), "share_post": g["method"].apply(lambda s: (s == "POST").mean()),
    "share_night": g["hour_local"].apply(lambda h: h.isin(night).mean()),
    "log_median_gap": np.log10(gaps["median"].fillna(86400).clip(lower=0.01)),
    "share_no_ua": g["ua"].apply(lambda u: (u == "").mean()), "share_418": g["status"].apply(lambda s: (s == 418).mean()),
})
FEAT = FEAT[g.size() >= 10]
iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=SEED).fit(FEAT)
FEAT["anomaly_score"] = -iso.score_samples(FEAT)
FEAT["model_flag"] = iso.predict(FEAT.drop(columns="anomaly_score")) == -1
sig_ips = set(logs.loc[att, "ip"])
HEAVY = HIGH_VOLUME.index[~HIGH_VOLUME["declared crawler"] | HIGH_VOLUME.index.isin(sig_ips)]   # no exemption if it attacked
rule_ips = set(logs.loc[att, "ip"]) | set(HEAVY) | set(BRUTE.index if len(BRUTE) else [])
FEAT["rule_flag"] = FEAT.index.isin(rule_ips)
AGREE = pd.crosstab(FEAT["model_flag"], FEAT["rule_flag"], rownames=["Isolation Forest flag"], colnames=["rule flag"])
display(AGREE)
MODEL_ONLY = FEAT[FEAT["model_flag"] & ~FEAT["rule_flag"]].sort_values("anomaly_score", ascending=False)
print(f"{FEAT['model_flag'].sum()} IPs flagged by the model, {(FEAT['model_flag'] & FEAT['rule_flag']).sum()} of them "
      f"also flagged by rules; {len(MODEL_ONLY)} model-only leads:")
display(MODEL_ONLY.head(5).round(3))
''')

md(r"""
### 2.6 Evidence extraction: payloads, failed authentication and error patterns

The decoded payloads of every signature match are extracted together with their event ID, time, IP, status and
response size, ready for the timeline and the IOC list. Error-code patterns per IP separate *scanners*, which mostly hit
missing pages, from ordinary visitors who occasionally follow a broken link.
""")

code(r'''
EVIDENCE = logs[att][["event_id", "ts_utc", "ip", "method", "url", "url_decoded", "status", "size", "ua",
                      "attack_type", "source_file", "line_no"]].copy()
errors = logs.groupby("ip")["status"].agg(requests="size", share_404=lambda s: (s == 404).mean(),
                                          share_418=lambda s: (s == 418).mean(), share_5xx=lambda s: (s >= 500).mean())
SCANNERS = errors[(errors["requests"] >= RULES["scanner_min_requests"]) & (errors["share_404"] >= RULES["scanner_404_share"])]
crawler_ips = set(ua_mode.index[ua_mode.str.contains(CRAWLER_RE, case=False, regex=True)])
SCANNERS = SCANNERS[~SCANNERS.index.isin(crawler_ips - sig_ips)]   # crawlers following stale links are not scanners
print(f"evidence records: {len(EVIDENCE):,}; scanner-like IPs (≥{RULES['scanner_404_share']:.0%} 404s over "
      f"≥{RULES['scanner_min_requests']} requests): {len(SCANNERS)}")
print("\nResponse codes to attack requests (how the server answered):")
display(pd.crosstab(EVIDENCE["attack_type"], EVIDENCE["status"]).loc[:, lambda d: d.sum() > 5])
print("Five most common decoded payloads:")
display(EVIDENCE["url_decoded"].str.slice(0, 100).value_counts().head(5).to_frame("requests"))
''')

md(r"""
### 2.7 Indicators of compromise

The IOC list combines every finding per IP:
- signature categories, with counts;
- the burst and volume flags;
- brute force;
- scanner behavior;
- the model flag;
- first and last seen.

The rules themselves and the distinct malicious URLs are also exported as IOCs.
""")

code(r'''
ioc = EVIDENCE.groupby("ip").agg(attack_requests=("event_id", "size"), first_seen=("ts_utc", "min"),
                                 last_seen=("ts_utc", "max"),
                                 attack_types=("attack_type", lambda s: "; ".join(f"{k} ({v})" for k, v in s.value_counts().items())))
for ip in set(HEAVY) | set(SCANNERS.index) | set(BRUTE.index if len(BRUTE) else []):
    if ip not in ioc.index:
        ioc.loc[ip, ["attack_requests", "attack_types"]] = [0, ""]
ioc["high_volume"] = ioc.index.isin(HEAVY)
ioc["brute_force"] = ioc.index.isin(BRUTE.index if len(BRUTE) else [])
ioc["scanner_404s"] = ioc.index.isin(SCANNERS.index)
ioc["model_flag"] = ioc.index.isin(FEAT.index[FEAT["model_flag"]])
ioc["total_requests"] = per_ip.reindex(ioc.index).values
ioc["tier"] = np.where(ioc["attack_requests"] > 0, "confirmed attack traffic", "behavioral lead only")
# score: signature hits count most (capped so one noisy scanner cannot dominate), brute force is weighted double
ioc["evidence_score"] = (ioc["attack_requests"].clip(upper=50) / 10 + 2 * ioc["brute_force"] + ioc["scanner_404s"]
                         + ioc["high_volume"] + ioc["model_flag"]).round(2)
IOC_IPS = ioc.sort_values(["evidence_score", "attack_requests"], ascending=False)
IOC_URLS = EVIDENCE.groupby("url_decoded").agg(requests=("event_id", "size"), ips=("ip", "nunique"),
                                               attack_type=("attack_type", "first")).sort_values("requests", ascending=False)
print(f"IOC IPs: {len(IOC_IPS):,}; distinct malicious URLs: {len(IOC_URLS):,}; signatures: {len(SIGNATURES)}")
print(IOC_IPS["tier"].value_counts().to_dict())
display(IOC_IPS.head(10)[["tier", "evidence_score", "attack_requests", "attack_types", "high_volume", "brute_force", "scanner_404s",
                          "model_flag", "first_seen", "last_seen"]])
''')

md(r"""
## Step 3 · Forensic reporting and visualization

### 3.1 Forensic timeline

Every attack event is placed on one chronological timeline, which links it to the evidence by event ID, source file
and line number. Events from the same IP within 30 minutes are grouped into an **incident session**, so a scan of
hundreds of URLs reads as one episode rather than hundreds of rows.
""")

code(r'''
tl = EVIDENCE.sort_values(["ip", "ts_utc"]).copy()
tl["new_session"] = (tl["ip"] != tl["ip"].shift()) | (tl["ts_utc"].diff() > pd.Timedelta("30min"))
tl["session"] = tl["new_session"].cumsum()
SESSIONS = tl.groupby("session").agg(ip=("ip", "first"), start=("ts_utc", "min"), end=("ts_utc", "max"),
                                     events=("event_id", "size"), first_event=("event_id", "min"),
                                     attack_types=("attack_type", lambda s: ", ".join(sorted(set(s)))),
                                     statuses=("status", lambda s: ", ".join(map(str, sorted(set(s))))))
SESSIONS = SESSIONS.sort_values("start").reset_index(drop=True)
SESSIONS["duration"] = (SESSIONS["end"] - SESSIONS["start"]).dt.total_seconds().round().astype(int)
print(f"{len(EVIDENCE):,} attack events grouped into {len(SESSIONS):,} sessions. The ten largest sessions:")
display(SESSIONS.sort_values("events", ascending=False).head(10))

cats = [c for c in HITS.columns if (EVIDENCE["attack_type"] == c).any()]
weekly = (EVIDENCE.assign(w=EVIDENCE["ts_utc"].dt.tz_localize(None).dt.to_period("W").dt.start_time)
          .groupby(["attack_type", "w"]).size().unstack(fill_value=0).reindex(cats))
fig, ax = plt.subplots(figsize=(7.6, 5.0))
for k, c in enumerate(cats):
    row = weekly.loc[c]
    nz = row[row > 0]
    ax.scatter(nz.index, np.full(len(nz), k), s=8 + 3 * np.sqrt(nz.values), color=CAT_COLORS[c], alpha=0.7)
ax.set_yticks(range(len(cats)))
ax.set_yticklabels(cats)
ax.set_title("Forensic timeline: attack requests per week (marker size = count)")
ax.set_xlabel("week (UTC)")
plt.tight_layout()
plt.show()
busiest = SESSIONS.sort_values("events", ascending=False).iloc[0]
print(f"Reading the timeline: CMS probes and remote-code-execution attempts recur almost every week, so this is constant "
      f"background scanning rather than one campaign; the largest single session was {busiest['ip']} with "
      f"{busiest['events']} events in {busiest['duration'] // 60} minutes. The empty stretch is the gap in the logs (Step 1.4).")
''', tag="fig_timeline")

md(r"""
### 3.2 Incident summary and impact assessment

Impact is judged from the server's answer to each attack request:
- **Blocked or failed:** status 4xx or 5xx. The 418 responses show a server-side rule rejecting requests.
- **Answered:** status 200. That alone does not mean success: a static site usually ignores unknown parameters and
  returns its normal page. An answered attack is therefore compared with the usual response size for the same path,
  and only answers that differ are marked for manual review.
""")

code(r'''
normal = logs[~att & (logs["status"] == 200)].groupby("path")["size"].quantile([0.01, 0.99]).unstack()
ev = EVIDENCE.copy()
ev["path"] = ev["url"].str.split("?", n=1).str[0]
lo_hi = normal.reindex(ev["path"]).to_numpy()
ev["normal_lo"], ev["normal_hi"] = lo_hi[:, 0], lo_hi[:, 1]
same_as_normal = ev["size"].between(ev["normal_lo"] * 0.98, ev["normal_hi"] * 1.02) & ev["normal_lo"].notna()
ev["outcome"] = np.select(
    [ev["status"] == 418, ev["status"] >= 400, (ev["status"] < 300) & same_as_normal, ev["status"] < 300],
    ["blocked (418)", "failed (4xx/5xx)", "answered, same as normal page", "answered, needs review"], "redirect (3xx)")
IMPACT = pd.crosstab(ev["attack_type"], ev["outcome"], margins=True, margins_name="total")
display(IMPACT)
REVIEW = ev[ev["outcome"] == "answered, needs review"]
TARGETS = ev.groupby("path").size().sort_values(ascending=False)
print(f"answered attacks outside the normal response size for their page, referred for review: {len(REVIEW):,} "
      f"(most common paths: {', '.join(REVIEW['path'].value_counts().head(3).index)})")
# Correlation: RCE payloads try to drop web shells; did any later request reach one?
shells = set()
for u in EVIDENCE.loc[EVIDENCE["attack_type"] == "Remote code execution", "url_decoded"]:
    shells |= set(re.findall(r"([\w\-]+\.php)", u.split("?", 1)[-1]))
shell_hits = logs[logs["path"].str.rsplit("/", n=1).str[-1].isin(shells)]
SHELL_CHECK = {"shell filenames named in RCE payloads": len(shells), "later requests to them": len(shell_hits),
               "statuses": {int(k): int(v) for k, v in shell_hits["status"].value_counts().items()}}
print("Web-shell correlation:", SHELL_CHECK, "- a 200 here would suggest a planted file was reached.")
display(REVIEW.groupby(["attack_type", "path"]).agg(requests=("event_id", "size"), sizes=("size", lambda s: sorted(set(s))[:3]))
        .sort_values("requests", ascending=False).head(8))
''')

md(r"""
### 3.3 Visualizing the attacks

Three views: where the attacking IPs are registered, how attacks were spread over the year, and which endpoints they
targeted. Country lookups use the DB-IP Lite database (DB-IP, 2026). It maps an address to the country it is
registered in *today*, which may differ from 2019, and it says nothing about who was behind the address (proxies,
VPNs and compromised hosts are common).
""")

code(r'''
def load_dbip():
    now = datetime.now(timezone.utc)
    for months_back in range(3):
        y, m = now.year, now.month - months_back
        if m <= 0:
            y, m = y - 1, m + 12
        url = f"https://download.db-ip.com/free/dbip-country-lite-{y}-{m:02d}.csv.gz"
        try:
            r = requests.get(url, timeout=120)
        except requests.RequestException:
            continue
        if r.status_code == 200:
            custody("acquired", url.rsplit("/", 1)[1], hashlib.sha256(r.content).hexdigest(), url)
            df = pd.read_csv(io.BytesIO(r.content), compression="gzip", header=None, names=["start", "end", "cc"])
            df = df[~df["start"].str.contains(":")]
            df["s"] = df["start"].map(lambda x: int(ipaddress.IPv4Address(x)))
            df["e"] = df["end"].map(lambda x: int(ipaddress.IPv4Address(x)))
            return df.sort_values("s"), url
    return None, None


GEO, GEO_URL = load_dbip()


def country(ip):
    try:
        n = int(ipaddress.IPv4Address(ip))
    except ValueError:
        return "IPv6/unknown"
    i = np.searchsorted(GEO["s"].values, n, side="right") - 1
    return GEO["cc"].iat[i] if i >= 0 and GEO["e"].iat[i] >= n else "unknown"


attack_ips = EVIDENCE["ip"].unique()
COUNTRY = pd.Series({ip: country(ip) for ip in attack_ips}) if GEO is not None else pd.Series(dtype=str)
by_country = EVIDENCE.assign(cc=EVIDENCE["ip"].map(COUNTRY)).groupby("cc").agg(requests=("event_id", "size"),
                                                                                ips=("ip", "nunique"))
by_country = by_country.sort_values("requests", ascending=False)
if GEO is None:   # database unavailable: keep the run going and say so
    by_country = pd.DataFrame({"requests": [len(EVIDENCE)], "ips": [EVIDENCE["ip"].nunique()]}, index=["unknown"])
    print("DB-IP Lite could not be downloaded; country analysis skipped.")
monthly = EVIDENCE.assign(m=EVIDENCE["ts_utc"].dt.tz_localize(None).dt.to_period("M")).groupby(["m", "attack_type"]).size().unstack(fill_value=0)

fig, ax = plt.subplots(3, 1, figsize=(7.6, 11))
top = by_country.head(12)
ax[0].barh(top.index[::-1], top["requests"][::-1], color="#c44e52")
for y, (r, n) in enumerate(zip(top["requests"][::-1], top["ips"][::-1])):
    ax[0].text(r, y, f"  {r:,} req · {n} IPs", va="center", fontsize=10)
ax[0].set_title("Attack requests by country of the source IP (DB-IP Lite)")
ax[0].set_xlabel("attack requests")
ax[0].set_xlim(0, top["requests"].max() * 1.35)
bottom = np.zeros(len(monthly))
for col in monthly.columns:
    ax[1].bar(range(len(monthly)), monthly[col].values, bottom=bottom, label=col, width=0.8, color=CAT_COLORS[col])
    bottom += monthly[col].values
ax[1].set_xticks(range(len(monthly)))
ax[1].set_xticklabels([p.strftime("%b") + ("\n" + str(p.year) if p.month == 1 else "") for p in monthly.index], fontsize=9)
ax[1].set_title("Attack requests per month (UTC), by type")
ax[1].set_ylabel("requests")
ax[1].legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.08))
tt = TARGETS.head(12)
ax[2].barh([p[:45] for p in tt.index[::-1]], tt.values[::-1], color="#8172b2")
ax[2].set_title("Most targeted endpoints")
ax[2].set_xlabel("attack requests")
plt.tight_layout()
plt.show()
peak = monthly.sum(axis=1).idxmax()
print(f"Reading the figure: {by_country.index[0]} accounts for {by_country['requests'].iloc[0] / len(EVIDENCE):.0%} of attack "
      f"requests; the busiest month was {peak.strftime('%b %Y')} ({monthly.sum(axis=1).max():,} requests); "
      f"{TARGETS.index[0]} alone drew {TARGETS.iloc[0] / len(EVIDENCE):.0%} of attacks, probes for software this site does not run.")
''', tag="fig_attacks")

md(r"""
### 3.4 Evidence preservation and chain of custody

The extracted artifacts are written to files, hashed, and logged, and the raw files are hashed again to verify that
nothing changed during the analysis. Anyone holding the raw logs can re-run this notebook and get the same hashes and
the same findings.
""")

code(r'''
artifacts = {"evidence_events.csv": EVIDENCE, "ioc_ips.csv": IOC_IPS, "ioc_urls.csv": IOC_URLS,
             "timeline_sessions.csv": SESSIONS, "rejected_lines.csv": pd.DataFrame(rejected)}
for name, df in artifacts.items():
    path = EVIDENCE_DIR / name
    df.to_csv(path)
    custody("exported", name, hashlib.sha256(path.read_bytes()).hexdigest(), f"{len(df):,} rows")
(EVIDENCE_DIR / "ioc_signatures.json").write_text(SIGNATURES.to_json(orient="records", indent=1))
custody("exported", "ioc_signatures.json", hashlib.sha256((EVIDENCE_DIR / "ioc_signatures.json").read_bytes()).hexdigest())
recheck = [hashlib.sha256((EVIDENCE_DIR / c["item"]).read_bytes()).hexdigest() == c["sha256"]
           for c in CUSTODY if c["action"] == "acquired" and (EVIDENCE_DIR / c["item"]).exists()]
custody("verified", "all acquired files", None, f"{sum(recheck)}/{len(recheck)} SHA-256 hashes unchanged")
COC = pd.DataFrame(CUSTODY)
(EVIDENCE_DIR / "chain_of_custody.json").write_text(COC.to_json(orient="records", indent=1))
print(f"raw files re-verified: {sum(recheck)}/{len(recheck)} unchanged")
display(COC[COC["action"] != "acquired"])
display(COC[COC["action"] == "acquired"].head(3))
''')

md(r"""
### 3.5 Forensic report

The report below is generated from the results above, so every figure in it matches this run. It follows the
structure of NIST SP 800-86 (Kent et al., 2006): scope, evidence and method, findings, impact, limitations.
""")

code(r'''
n_att = len(EVIDENCE)
cat_counts = EVIDENCE["attack_type"].value_counts()
out = IMPACT.drop(index="total")
blocked = int(out.get("blocked (418)", pd.Series(0)).sum()) if "blocked (418)" in out else 0
failed = int(out.get("failed (4xx/5xx)", pd.Series(0)).sum()) if "failed (4xx/5xx)" in out else 0
same = int(out.get("answered, same as normal page", pd.Series(0)).sum()) if "answered, same as normal page" in out else 0
top_ip = IOC_IPS.index[0]
top_cc = by_country.index[0] if len(by_country) else "n/a"
both = int((FEAT["model_flag"] & FEAT["rule_flag"]).sum())
REPORT = f"""
**Case {CASE_ID} · Examiner: {EXAMINER} · Report generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC**

**Scope and evidence.** Apache access logs of www.secrepo.com for {logs['ts_utc'].min():%d %b %Y}–{logs['ts_utc'].max():%d %b %Y}
({DATA_NOTE}). {len(SOURCES)} files were acquired and hashed with SHA-256 (combined digest {ALL_HASH[:16]}…); all hashes
were re-verified after analysis ({sum(recheck)}/{len(recheck)} unchanged). {"All " + f"{TOTAL_LINES:,}" + " lines were parsed" if not rejected else f"{len(logs):,} of {TOTAL_LINES:,} lines were parsed and {len(rejected)} malformed lines were preserved separately"}.

**Method.** {len(SIGNATURES)} documented signature rules (OWASP and MITRE ATT&CK mapped) on decoded URLs; burst and
robust-z volume tests; a brute-force window rule; scanner and bot heuristics; and an Isolation Forest as an independent
check, which agreed with the rules on {both} of its {int(FEAT['model_flag'].sum())} flagged IPs.

**Findings.** {n_att:,} requests ({n_att / len(logs):.2%} of traffic) from {EVIDENCE['ip'].nunique():,} IPs matched an
attack signature, grouped into {len(SESSIONS):,} sessions: {", ".join(f"{k} {v:,}" for k, v in cat_counts.items())}.
{len(BRUTE)} IPs met the brute-force rule and {len(SCANNERS)} behaved as scanners. The highest-scoring source was
{top_ip} ({IOC_IPS.loc[top_ip, 'attack_types']}). The most common source country of attack requests was {top_cc}.
{len(burst_ips)} IPs sent bursts of ≥{RULES['burst_per_minute']} requests per minute ({int(HIGH_VOLUME['declared crawler'].sum())} of the {len(HIGH_VOLUME)} heavy sources declared crawler user agents, and {SPOOF['share']:.0%} of attack requests carried spoofed crawler user agents); {"no distributed flood was seen" if not len(spikes) else f"{len(spikes)} site-wide spike minutes were found"}.

**Impact.** {blocked:,} attack requests were blocked with HTTP 418 and {failed:,} failed with other errors;
{same:,} were answered with a response the size of the page's normal content, so the payload was most likely ignored.
{len(REVIEW):,} answered {"request" if len(REVIEW) == 1 else "requests"} fell outside the normal size and {"is" if len(REVIEW) == 1 else "are"} referred for manual review. No log entry proves a
successful compromise.

**Limitations.** Access logs record requests, not what the application did with them, so success cannot be ruled out
from logs alone; IP addresses identify connections, not people; country data reflect today's registrations; and
signatures miss attacks they were not written for, which the unsupervised model only partly offsets. The record
has {len(missing_days)} days with no log entries (longest gap {max((g[2] for g in LOG_GAPS), default=0)} days), for which no
conclusion is possible.
"""
display(Markdown(REPORT))
(EVIDENCE_DIR / "forensic_report.md").write_text(REPORT)
custody("exported", "forensic_report.md", hashlib.sha256((EVIDENCE_DIR / "forensic_report.md").read_bytes()).hexdigest())
''', tag="assessment")

md("### Machine-readable summary (the PDF report is built from this)")

code(r'''
summary = {
    "versions": VERSIONS, "rules": RULES, "data_note": DATA_NOTE, "files": len(SOURCES), "all_hash": ALL_HASH,
    "missing_days": len(missing_days), "longest_gap": max((g[2] for g in LOG_GAPS), default=0),
    "gaps": [g for g in LOG_GAPS if g[2] >= 2],
    "total_lines": TOTAL_LINES, "parsed": len(logs), "rejected": len(rejected), "quality": {k: int(v) for k, v in QUALITY.items()},
    "span": [str(logs["ts_utc"].min()), str(logs["ts_utc"].max())], "baseline": {k: float(v) for k, v in BASE.items()},
    "status_top": {int(k): int(v) for k, v in logs["status"].value_counts().head(6).items()},
    "burst_ips": len(burst_ips), "volume_ips": len(volume_ips), "spike_minutes": len(spikes),
    "signatures": {c: {"requests": int(HITS[c].sum()), "ips": int(logs.loc[HITS[c], "ip"].nunique()),
                       "primary": int((logs["attack_type"] == c).sum())} for c in HITS.columns},
    "attack_requests": n_att, "attack_ips": int(EVIDENCE["ip"].nunique()), "sessions": len(SESSIONS),
    "login_posts": len(login_posts), "login_ips": int(login_posts["ip"].nunique()), "bruteforce_ips": len(BRUTE),
    "failed_auth": len(failed_auth), "scanners": len(SCANNERS), "temporal": TEMPORAL,
    "model": {"scored_ips": len(FEAT), "flagged": int(FEAT["model_flag"].sum()), "agree": both, "model_only": len(MODEL_ONLY)},
    "impact": {k: int(v) for k, v in out.sum().items()}, "review": len(REVIEW),
    "ioc_ips": len(IOC_IPS), "ioc_urls": len(IOC_URLS), "top_ip": top_ip, "top_ip_types": IOC_IPS.loc[top_ip, "attack_types"],
    "countries": {k: int(v) for k, v in by_country["requests"].head(5).items()}, "geo_source": GEO_URL,
    "spoof": SPOOF, "shell_check": SHELL_CHECK, "login_statuses": {int(k): int(v) for k, v in login_posts["status"].value_counts().items()},
    "backward_ts": int(QUALITY["timestamps going backwards inside a file"]), "night": TEMPORAL,
    "ioc_tiers": IOC_IPS["tier"].value_counts().to_dict(), "n_signatures": len(SIGNATURES),
    "top_targets": {k: int(v) for k, v in TARGETS.head(5).items()}, "custody_entries": len(CUSTODY),
    "verified": f"{sum(recheck)}/{len(recheck)}", "runtime_min": round((time.time() - T0) / 60, 1),
}
print(json.dumps(summary, indent=1, default=str))
''', tag="summary")

md(r"""
## References

Apache Software Foundation. (n.d.). *Log files*. Apache HTTP Server Version 2.4 Documentation.
https://httpd.apache.org/docs/2.4/logs.html

DB-IP. (2026). *IP to Country Lite* [Data set]. https://db-ip.com/db/download/ip-to-country-lite

Iglewicz, B., & Hoaglin, D. C. (1993). *How to detect and handle outliers*. ASQC Quality Press.

Kent, K., Chevalier, S., Grance, T., & Dang, H. (2006). *Guide to integrating forensic techniques into incident response*
(NIST Special Publication 800-86). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.SP.800-86

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *2008 Eighth IEEE International Conference on Data
Mining* (pp. 413–422). IEEE. https://doi.org/10.1109/ICDM.2008.17

MITRE. (n.d.). *MITRE ATT&CK Enterprise matrix*. https://attack.mitre.org/

OWASP Foundation. (2021). *OWASP Top 10: 2021*. https://owasp.org/Top10/

Sconzo, M. (n.d.). *SecRepo: Samples of security related data*. https://www.secrepo.com/
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": []}
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
