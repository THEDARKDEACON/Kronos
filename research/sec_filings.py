"""
SEC EDGAR 8-K text for the FinBERT study (research/PREREGISTRATION.md, stage 3).

Usage (resumable; outputs under $KRONOS_STATE_DIR/experiments/finbert/):
  python -m research.sec_filings index   # CIKs + 8-K filing list for PIT S&P 500 members
  python -m research.sec_filings text    # press-release text -> kept sentences per filing

Requires SEC_USER_AGENT ("Name email") in the environment or .env. Requests are
throttled to 8/s (SEC fair-access limit is 10/s) and back off on 429/503.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import CACHE_DIR, EXPERIMENTS_DIR  # noqa: E402

OUT = EXPERIMENTS_DIR / "finbert"
TEXT_DIR = OUT / "text_v2"   # v1 picked exhibits by filename and missed ~57%
START, END = "2009-12-01", "2026-11-09"
ALL_ITEMS_FROM = "2024-05-01"     # all 8-K items only in the recent window (secondary 2)
MAX_SENTENCES = 60
MIN_INTERVAL = 1 / 8.0
WORKERS = 4


class Edgar:
    def __init__(self):
        from dotenv import dotenv_values
        ua = (os.getenv("SEC_USER_AGENT") or dotenv_values(REPO / ".env").get("SEC_USER_AGENT") or "").strip()
        if not re.search(r"\S+@\S+\.\S+", ua):
            raise SystemExit("SEC_USER_AGENT must be set to 'Name email' (SEC fair-access policy)")
        self.ua = ua
        self._local = threading.local()
        self._lock = threading.Lock()
        self._next = 0.0  # earliest time the next request may start (shared by all threads)
        self.n = 0

    @property
    def s(self) -> requests.Session:
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
            self._local.s.headers.update({"User-Agent": self.ua, "Accept-Encoding": "gzip, deflate"})
        return self._local.s

    def _throttle(self):
        # Global limit across threads: request starts are spaced >= MIN_INTERVAL apart
        with self._lock:
            now = time.time()
            start = max(now, self._next)
            self._next = start + MIN_INTERVAL
            self.n += 1
        if start > now:
            time.sleep(start - now)

    def get(self, url: str) -> Optional[requests.Response]:
        for attempt in range(4):
            self._throttle()
            r = self.s.get(url, timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):  # rate limit or transient server error
                pause = 60 * (attempt + 1)
                print(f"  SEC returned {r.status_code}; pausing all workers {pause}s", flush=True)
                with self._lock:  # every worker waits, not just this one
                    self._next = max(self._next, time.time() + pause)
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        raise RuntimeError(f"SEC kept refusing {url}; stopping to respect fair access")


def _pit_tickers() -> List[str]:
    files = sorted(CACHE_DIR.glob("sp500_universe_*.parquet"))
    tickers = set()
    for f in files:
        tickers |= {t.replace(".", "-") for t in pd.read_parquet(f)["Ticker"]}
    return sorted(tickers)


def stage_index():
    OUT.mkdir(parents=True, exist_ok=True)
    ed = Edgar()
    ct = ed.get("https://www.sec.gov/files/company_tickers.json").json()
    cik_of = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in ct.values()}
    tickers = _pit_tickers()
    mapped = {t: cik_of[t] for t in tickers if t in cik_of}
    print(f"{len(mapped)}/{len(tickers)} PIT tickers have a current SEC CIK")

    out_path = OUT / "filings.parquet"
    done = set(pd.read_parquet(out_path)["cik"]) if out_path.exists() else set()
    rows = []
    for k, (ticker, cik) in enumerate(sorted(mapped.items())):
        if cik in done:
            continue
        base = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
        j = ed.get(base).json()
        blocks = [j["filings"]["recent"]]
        for extra in j["filings"].get("files", []):
            if extra.get("filingTo", "9999") >= START:
                r = ed.get(f"https://data.sec.gov/submissions/{extra['name']}")
                if r is not None:
                    blocks.append(r.json())
        for b in blocks:
            for i, form in enumerate(b["form"]):
                if form != "8-K":
                    continue
                fdate = b["filingDate"][i]
                items = b.get("items", [""] * len(b["form"]))[i] or ""
                if not (START <= fdate <= END):
                    continue
                if "2.02" not in items and fdate < ALL_ITEMS_FROM:
                    continue
                rows.append({
                    "ticker": ticker, "cik": cik, "accession": b["accessionNumber"][i],
                    "filing_date": fdate, "accepted": b["acceptanceDateTime"][i],
                    "items": items, "primary_doc": b["primaryDocument"][i],
                })
        if (k + 1) % 50 == 0 or k + 1 == len(mapped):
            _append(out_path, rows)
            rows = []
            print(f"  indexed {k + 1}/{len(mapped)} companies ({ed.n} requests)", flush=True)
    _append(out_path, rows)
    f = pd.read_parquet(out_path)
    print(f"{len(f)} 8-K filings; with Item 2.02: {f['items'].str.contains('2.02').sum()}")


def _append(path: Path, rows: List[Dict]):
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True).drop_duplicates("accession")
    new.to_parquet(path, index=False)


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


def extract_sentences(html: str, limit: int = MAX_SENTENCES) -> List[str]:
    """Pre-registered cleaning: >= 6 alphabetic words, >= 50% alphabetic chars, no 'forward-looking'."""
    import lxml.html
    try:
        root = lxml.html.fromstring(html)
        # Hidden inline-XBRL header and other display:none blocks are not prose
        for el in root.xpath('//*[contains(translate(@style, " ", ""), "display:none")]'):
            el.drop_tree()
        for el in [e for e in root.iter() if isinstance(e.tag, str) and e.tag.lower() == "ix:header"]:
            el.drop_tree()
        text = root.text_content()
    except Exception:
        text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text.replace("\xa0", " "))
    # SGML wrapper some exhibits carry: "EX-99.1 2 file.htm EX-99.1 Document"
    text = re.sub(r"^\s*EX-[\d.]+\s+\d+\s+\S+\s+EX-[\d.]+\s*(Document)?\s*", "", text)
    kept = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if len(re.findall(r"[A-Za-z]{2,}", s)) < 6:
            continue
        if sum(c.isalpha() for c in s) < 0.5 * max(len(s), 1):
            continue
        if "forward-looking" in s.lower():
            continue
        kept.append(s[:1000])
        if len(kept) >= limit:
            break
    return kept


def _pick_document(index_html: str, primary: str) -> str:
    """Pick the press release by its declared document type (EX-99.x) on the filing index page."""
    import lxml.html
    try:
        root = lxml.html.fromstring(index_html)
    except Exception:
        return primary
    found = []
    for tr in root.xpath('//table[contains(@class, "tableFile")]//tr'):
        cells = tr.xpath("./td")
        if len(cells) < 4:
            continue
        name = cells[2].text_content().strip().split()[0] if cells[2].text_content().strip() else ""
        doc_type = cells[3].text_content().strip().upper()
        if doc_type.startswith("EX-99") and name.lower().endswith((".htm", ".html", ".txt")):
            found.append((doc_type, name))
    # EX-99.1 before EX-99.2 etc.
    return sorted(found)[0][1] if found else primary


def stage_text():
    ed = Edgar()
    filings = pd.read_parquet(OUT / "filings.parquet")
    # Recent window first so H4 can start before the long history finishes
    filings = filings.assign(recent=filings["filing_date"] >= "2024-05-01").sort_values(
        ["recent", "filing_date"], ascending=[False, True])
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [r for r in filings.itertuples() if not (TEXT_DIR / f"{r.accession}.json").exists()]
    print(f"{len(filings) - len(todo)} done, {len(todo)} to fetch")
    t0 = time.time()
    done_count = [0]
    count_lock = threading.Lock()

    def fetch(r):
        folder = f"https://www.sec.gov/Archives/edgar/data/{r.cik}/{r.accession.replace('-', '')}"
        idx = ed.get(f"{folder}/{r.accession}-index.html")
        doc = _pick_document(idx.text, r.primary_doc) if idx is not None else r.primary_doc
        resp = ed.get(f"{folder}/{doc}")
        sentences = extract_sentences(resp.text) if resp is not None else []
        tmp = TEXT_DIR / f"{r.accession}.json.tmp"
        tmp.write_text(json.dumps({"doc": doc, "sentences": sentences}))
        tmp.replace(TEXT_DIR / f"{r.accession}.json")  # atomic: no half-written files on restart
        with count_lock:
            done_count[0] += 1
            k = done_count[0]
        if k % 500 == 0:
            rate = k / (time.time() - t0)
            print(f"  {k}/{len(todo)} filings ({rate:.1f}/s, ~{(len(todo) - k) / rate / 60:.0f} min left)", flush=True)

    # Parallel workers hide request latency; the shared throttle still caps the total at 8/s
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for fut in [pool.submit(fetch, r) for r in todo]:
            fut.result()
    print("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["index", "text"])
    a = ap.parse_args()
    {"index": stage_index, "text": stage_text}[a.stage]()


if __name__ == "__main__":
    main()
