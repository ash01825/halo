"""SEC EDGAR 10-K/10-Q statement extractor with Decimal ULP pre-screening."""

import argparse
from decimal import Decimal
import json
import logging
import os
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
import zlib

from bs4 import BeautifulSoup, Tag
import requests

from scripts.competition.numeric_parsing import (
    check_column_sum_ulp,
    count_nontrivial_numbers,
    parse_financial_number,
)
from scripts.competition.table_grid import expand_table_grid

logger = logging.getLogger(__name__)

_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_SUBMISSIONS_URL_TMPL = "https://data.sec.gov/submissions/CIK{cik}.json"
_ARCHIVES_BASE_URL = "https://www.sec.gov/Archives/edgar/data"

_MAX_REQ_INTERVAL_SEC = 0.16  # <= 6.25 req/s, safely below SEC's 10 req/s ceiling
_CURRENCY_SCALE_RE = re.compile(
    r"\$\s+in\s+(thousands|millions|billions|ones|dollars)\b",
    re.IGNORECASE,
)
_UNIT_SCALE_RE = re.compile(
    r"\b(?:amounts?\s+in|in)\s+(thousands|millions|billions|ones|dollars)\b",
    re.IGNORECASE,
)
_RECONCILIATION_RE = re.compile(
    r"\b(?:non-gaap|adjusted\s+ebitda|adjusted\s+net|reconciliation|as\s+reported|pro\s+forma)\b",
    re.IGNORECASE,
)
_PER_SHARE_ROW_RE = re.compile(
    r"\b(?:per\s+share|eps|weighted[\s-]average|shares\s+outstanding|in\s+shares|ratio|margin|percent|%)\b",
    re.IGNORECASE,
)
_MAJOR_SECTION_RE = re.compile(
    r"\b(?:liabilities\s+and\s+(?:stockholders|shareholders)|(?:stockholders|shareholders)['’]?\s+equity|"
    r"cash\s+flows\s+from\s+(?:operating|investing|financing)|operating\s+activities|"
    r"investing\s+activities|financing\s+activities)\b",
    re.IGNORECASE,
)


def resolve_user_agent(cli_user_agent: str | None) -> str:
    """Resolve SEC EDGAR compliant User-Agent from CLI flag or SEC_EDGAR_USER_AGENT env."""
    ua = (cli_user_agent or os.environ.get("SEC_EDGAR_USER_AGENT", "")).strip()
    if not ua or "@" not in ua:
        raise ValueError(
            "SEC EDGAR requires a User-Agent with contact email. "
            "Pass --user-agent or set SEC_EDGAR_USER_AGENT."
        )
    return ua


def resolve_sec_split(cik: str, filing_year: int) -> str | None:
    """Assign deterministic zero-leakage split by (CIK, filing_year)."""
    bucket = zlib.crc32(cik.encode("utf-8")) % 5
    if bucket == 0 and filing_year == 2025:
        return "test"
    if bucket != 0 and filing_year in (2022, 2023, 2024):
        return "train_val"
    return None


class _RateLimitedSecClient:
    """HTTP client enforcing SEC EDGAR User-Agent and rate limits."""

    def __init__(self, user_agent: str, min_interval: float = _MAX_REQ_INTERVAL_SEC) -> None:
        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
            }
        )
        self._min_interval = min_interval
        self._last_request_ts = 0.0

    def get_text(self, url: str, timeout: float = 20.0) -> str | None:
        """Fetch URL text with rate limiting and transient retry on 429/5xx."""
        for attempt in range(3):
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_request_ts = time.monotonic()
            try:
                resp = self._session.get(url, timeout=timeout)
            except requests.RequestException as exc:
                logger.warning("SEC request error for %s: %s", url, exc)
                time.sleep(0.5 * (attempt + 1))
                continue
            if resp.status_code == 200:
                return resp.text
            if resp.status_code in (429, 500, 502, 503, 504):
                logger.warning("SEC HTTP %d for %s (attempt %d)", resp.status_code, url, attempt + 1)
                time.sleep(1.5 * (attempt + 1))
                continue
            logger.debug("SEC HTTP %d for %s", resp.status_code, url)
            return None
        return None

    def get_json(self, url: str) -> dict | list | None:
        """Fetch and decode JSON from SEC EDGAR."""
        raw = self.get_text(url)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("Failed to decode JSON from %s: %s", url, exc)
            return None


def _clean_cell_text(cell: Tag) -> str:
    """Extract cell text after stripping superscript footnote markers."""
    clone = BeautifulSoup(str(cell), "lxml")
    for sup in clone.find_all("sup"):
        sup.decompose()
    text = clone.get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    # Clean standalone trailing footnote tag like "[1]" while keeping "(1,420)".
    text = re.sub(r"\s*\[\d+\]\s*$", "", text).strip()
    return text


def _extract_raw_row_cells(tr: Tag) -> list[tuple[str, int, int]]:
    """Extract (text, colspan, rowspan) tuples from an HTML table row."""
    cells: list[tuple[str, int, int]] = []
    for cell in tr.find_all(["th", "td"], recursive=False):
        text = _clean_cell_text(cell)
        try:
            colspan = int(cell.get("colspan", 1))
        except (TypeError, ValueError):
            colspan = 1
        try:
            rowspan = int(cell.get("rowspan", 1))
        except (TypeError, ValueError):
            rowspan = 1
        cells.append((text, colspan, rowspan))
    return cells


def _detect_unit_scale(text_blobs: list[str]) -> str:
    for regex in (_CURRENCY_SCALE_RE, _UNIT_SCALE_RE):
        for blob in text_blobs:
            match = regex.search(blob)
            if match:
                return f"in {match.group(1).lower()}"
    return "unspecified"


def _parse_statement_html(html: str) -> dict[str, object] | None:
    """Parse an SEC FilingSummary statement R*.htm table into structured headers, rows, footnotes."""
    soup = BeautifulSoup(html, "lxml")
    report_table = soup.find("table", class_="report") or soup.find("table")
    if report_table is None:
        return None

    raw_headers: list[list[tuple[str, int, int]]] = []
    raw_rows: list[list[tuple[str, int, int]]] = []
    for tr in report_table.find_all("tr"):
        if tr.find_parent("table") is not report_table:
            continue
        cells = _extract_raw_row_cells(tr)
        if not any(text for text, _, _ in cells):
            continue
        has_th = bool(tr.find("th", recursive=False))
        tr_classes = " ".join(tr.get("class", [])).lower()
        has_body_numbers = any(parse_financial_number(text) is not None for text, _, _ in cells[1:])
        if not raw_rows and (has_th or "rh" in tr_classes or not has_body_numbers):
            raw_headers.append(cells)
            continue
        raw_rows.append(cells)

    if len(raw_rows) < 3:
        return None

    headers = expand_table_grid(raw_headers, repeat_rowspan=True, repeat_colspan=True)
    rows = expand_table_grid(raw_rows, repeat_rowspan=False)

    # Normalize column width across headers and rows.
    max_cols = max([len(r) for r in headers + rows], default=0)
    if max_cols < 2:
        return None
    headers = [r + [""] * (max_cols - len(r)) for r in headers]
    rows = [r + [""] * (max_cols - len(r)) for r in rows]

    # Collect footnotes from outer table/div notes if present.
    footnotes: list[str] = []
    for fn_tag in soup.select("div.footnote, table.outerFootnotes tr, div#footnotes p"):
        txt = re.sub(r"\s+", " ", fn_tag.get_text(" ", strip=True)).strip()
        if txt and txt not in footnotes:
            footnotes.append(txt)

    unit_scale = _detect_unit_scale([" ".join(h) for h in headers] + footnotes[:2])
    return {
        "headers": headers,
        "rows": rows,
        "footnotes": footnotes[:10],
        "unit_scale": unit_scale,
    }


def _prescreen_statement_ulp(rows: list[list[str]]) -> dict[str, object]:
    """Check Total rows against contiguous addends or unconsumed subtotals within +-1 ULP."""
    max_cols = len(rows[0]) if rows else 0
    checks: list[dict[str, object]] = []
    passed = True
    any_ulp_trap = False

    for col_idx in range(1, max_cols):
        block_addends: list[tuple[Decimal, int]] = []
        unconsumed_totals: list[tuple[Decimal, int]] = []

        for row in rows:
            label = row[0].strip()
            label_lower = label.lower()
            is_empty_data_row = all(not c.strip() for c in row[1:])
            parsed = parse_financial_number(row[col_idx])

            if parsed is None:
                if label and is_empty_data_row:
                    block_addends = []
                    if _MAJOR_SECTION_RE.search(label):
                        unconsumed_totals = []
                continue

            if _PER_SHARE_ROW_RE.search(label):
                continue

            is_total = label_lower.startswith("total ") or label_lower == "total"
            if is_total:
                candidates: list[tuple[int, list[tuple[Decimal, int]]]] = []
                if len(block_addends) >= 2:
                    candidates.append((0, block_addends))
                if len(unconsumed_totals) >= 2:
                    for tail_len in range(2, len(unconsumed_totals) + 1):
                        candidates.append((tail_len, unconsumed_totals[-tail_len:]))
                if unconsumed_totals and block_addends:
                    candidates.append((len(unconsumed_totals), unconsumed_totals + block_addends))

                if candidates:
                    results = [
                        (consumed_n, check_column_sum_ulp(cands, parsed, extra_ulp_slack=1))
                        for consumed_n, cands in candidates
                    ]
                    consumed_n, best = min(results, key=lambda item: Decimal(item[1]["abs_diff"]))
                    checks.append({"col": col_idx, "label": label, **best})
                    if not best["is_rounding_consistent"]:
                        passed = False
                    else:
                        if best["is_benign_ulp_trap"]:
                            any_ulp_trap = True
                        if consumed_n > 0:
                            unconsumed_totals = unconsumed_totals[:-consumed_n] + [parsed]
                        else:
                            unconsumed_totals.append(parsed)
                else:
                    unconsumed_totals.append(parsed)
                block_addends = []
            else:
                block_addends.append(parsed)

    return {
        "passed": passed,
        "num_checks": len(checks),
        "has_ulp_rounding_trap": any_ulp_trap,
        "checks": checks[:12],
    }


def _render_plain_summary(report_name: str, parsed: dict[str, object]) -> str:
    lines = [report_name, f"Unit scale: {parsed['unit_scale']}"]
    for h in parsed["headers"]:
        lines.append(" | ".join(h))
    for r in parsed["rows"]:
        lines.append(" | ".join(r))
    for fn in parsed["footnotes"]:
        lines.append(fn)
    return "\n".join(lines)


def _select_statement_reports(filing_summary_xml: str) -> list[dict[str, str]]:
    """Return Statement report entries from SEC FilingSummary.xml."""
    try:
        root = ET.fromstring(filing_summary_xml)
    except ET.ParseError:
        return []
    reports: list[dict[str, str]] = []
    for report in root.findall(".//Report"):
        category = (report.findtext("MenuCategory") or "").strip()
        short_name = (report.findtext("ShortName") or "").strip()
        html_file = (report.findtext("HtmlFileName") or "").strip()
        if category.lower() != "statements" or not html_file:
            continue
        if "parenthetical" in short_name.lower():
            continue
        reports.append({"short_name": short_name, "html_file": html_file})
    return reports


def extract_sec_statements(
    out_dir: Path,
    user_agent: str,
    split_filter: str = "both",
    max_ciks: int = 80,
    max_docs_per_split: int = 100,
    max_docs_per_cik: int = 4,
) -> dict[str, int]:
    """Ingest SEC 10-K/10-Q statement tables, pre-screen ULP, and write split JSONLs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    client = _RateLimitedSecClient(user_agent)

    tickers_raw = client.get_json(_COMPANY_TICKERS_URL)
    if not isinstance(tickers_raw, dict):
        raise RuntimeError("Failed to fetch SEC company_tickers.json")

    companies = list(tickers_raw.values())
    counts = {"train_val": 0, "test": 0, "discarded_ulp": 0, "discarded_small": 0, "discarded_long": 0}
    writers = {}
    if split_filter in ("both", "train_val"):
        writers["train_val"] = (out_dir / "sec_train_val.jsonl").open("w", encoding="utf-8")
    if split_filter in ("both", "test"):
        writers["test"] = (out_dir / "sec_test.jsonl").open("w", encoding="utf-8")

    try:
        processed_ciks = 0
        for comp in companies:
            if processed_ciks >= max_ciks:
                break
            if all(counts[s] >= max_docs_per_split for s in writers):
                break
            cik_num = int(comp["cik_str"])
            cik = f"{cik_num:010d}"
            company_name = str(comp.get("title", "")).strip()

            # Pre-route by CIK bucket so we don't fetch submissions for full splits.
            cik_bucket_split = "test" if (zlib.crc32(cik.encode("utf-8")) % 5 == 0) else "train_val"
            if cik_bucket_split not in writers or counts[cik_bucket_split] >= max_docs_per_split:
                continue

            sub = client.get_json(_SUBMISSIONS_URL_TMPL.format(cik=cik))
            if not isinstance(sub, dict):
                continue
            processed_ciks += 1
            cik_docs = 0

            recent = sub.get("filings", {}).get("recent", {})
            forms = recent.get("form", [])
            dates = recent.get("filingDate", [])
            accessions = recent.get("accessionNumber", [])

            for form, fdate, acc in zip(forms, dates, accessions):
                if cik_docs >= max_docs_per_cik or counts[cik_bucket_split] >= max_docs_per_split:
                    break
                if form not in ("10-K", "10-Q"):
                    continue
                try:
                    fyear = int(str(fdate)[:4])
                except ValueError:
                    continue
                split = resolve_sec_split(cik, fyear)
                if split is None or split not in writers or counts[split] >= max_docs_per_split:
                    continue

                acc_nodash = str(acc).replace("-", "")
                base_filing_url = f"{_ARCHIVES_BASE_URL}/{cik_num}/{acc_nodash}"
                summary_xml = client.get_text(f"{base_filing_url}/FilingSummary.xml")
                if not summary_xml:
                    continue

                reports = _select_statement_reports(summary_xml)
                for rep in reports[:4]:
                    if cik_docs >= max_docs_per_cik or counts[split] >= max_docs_per_split:
                        break
                    stmt_url = f"{base_filing_url}/{rep['html_file']}"
                    stmt_html = client.get_text(stmt_url)
                    if not stmt_html:
                        continue
                    parsed = _parse_statement_html(stmt_html)
                    if parsed is None:
                        continue

                    ulp_audit = _prescreen_statement_ulp(parsed["rows"])
                    if not ulp_audit["passed"]:
                        counts["discarded_ulp"] += 1
                        continue

                    plain_text = _render_plain_summary(rep["short_name"], parsed)
                    nontrivial = count_nontrivial_numbers(plain_text)
                    if len(nontrivial) < 4:
                        counts["discarded_small"] += 1
                        continue

                    est_tokens = max(1, len(plain_text) // 4)
                    if est_tokens > 8000:
                        counts["discarded_long"] += 1
                        continue
                    length_bucket = "long" if est_tokens > 3200 else "standard"

                    record = {
                        "doc_id": f"sec_{cik}_{acc_nodash}_{rep['html_file']}",
                        "source": "sec_edgar",
                        "split": split,
                        "cik": cik,
                        "company_name": company_name,
                        "form": form,
                        "filing_date": fdate,
                        "filing_year": fyear,
                        "accession_number": acc,
                        "report_name": rep["short_name"],
                        "unit_scale": parsed["unit_scale"],
                        "headers": parsed["headers"],
                        "rows": parsed["rows"],
                        "footnotes": parsed["footnotes"],
                        "ulp_audit": ulp_audit,
                        "has_ulp_rounding_trap": bool(ulp_audit["has_ulp_rounding_trap"]),
                        "has_reconciliation_trap": bool(_RECONCILIATION_RE.search(plain_text)),
                        "nontrivial_number_count": len(nontrivial),
                        "est_tokens": est_tokens,
                        "length_bucket": length_bucket,
                        "source_url": stmt_url,
                    }
                    writers[split].write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[split] += 1
                    cik_docs += 1
    finally:
        for w in writers.values():
            w.close()

    return counts


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for SEC EDGAR extraction."""
    parser = argparse.ArgumentParser(description="Extract and pre-screen SEC EDGAR 10-K/10-Q statements.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for sec_*.jsonl.")
    parser.add_argument("--user-agent", type=str, default=None, help="Compliant SEC EDGAR User-Agent.")
    parser.add_argument("--split", choices=["both", "train_val", "test"], default="both")
    parser.add_argument("--max-ciks", type=int, default=80)
    parser.add_argument("--max-docs-per-split", type=int, default=100)
    parser.add_argument("--max-docs-per-cik", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    """Run SEC EDGAR statement extraction."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    ua = resolve_user_agent(args.user_agent)
    counts = extract_sec_statements(
        out_dir=args.out_dir,
        user_agent=ua,
        split_filter=args.split,
        max_ciks=args.max_ciks,
        max_docs_per_split=args.max_docs_per_split,
        max_docs_per_cik=args.max_docs_per_cik,
    )
    logger.info("SEC extraction finished: %s", counts)


if __name__ == "__main__":
    main()
