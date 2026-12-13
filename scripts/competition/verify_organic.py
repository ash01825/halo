"""Cross-source verifier for mined organic PMC error candidates against S3 article text."""

import argparse
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from scripts.competition.numeric_parsing import COL_N_RE, N_PCT_CELL_RE
from scripts.competition.pmc_oa import PMC_BUCKET, build_anonymous_s3_client, extract_s3_key_from_url
from scripts.competition.pmc_organic_miner import EXACT_PERM_RE, POSTHOC_RE
from scripts.competition.table_grid import get_innermost_header_cell, join_col_header

logger = logging.getLogger(__name__)

_ARTICLE_MISSING_CUE_RE = re.compile(
    r"\b(?:missing|excluded|available\s+for|data\s+were\s+available|unknown|not\s+reported|"
    r"complete[\s-]case|complete\s+data|valid\s+cases?|lost\s+to\s+follow[\s-]?up|denominators?\s+vary|"
    r"subsample|drop[\s-]?outs?|among\s+\d+\s+patients|survivors?|unique\s+drugs?|"
    r"stratified\s+subgroups?|per\s+(?:vessel|lesion))\b",
    re.IGNORECASE,
)
_DELIVERY_SUBSET_RE = re.compile(r"\b(?:live\s+births?|deliver(?:y|ies)|pregnanc(?:y|ies))\b", re.IGNORECASE)


def _fetch_article_text(s3_client, pmcid: str) -> str | None:
    """Fetch full rendered PMC article .txt from anonymous S3."""
    try:
        body = s3_client.get_object(Bucket=PMC_BUCKET, Key=f"{pmcid}.1/{pmcid}.1.txt")["Body"].read()
        return body.decode("utf-8", errors="replace")
    except (ClientError, BotoCoreError):
        pass
    try:
        meta_raw = s3_client.get_object(Bucket=PMC_BUCKET, Key=f"metadata/{pmcid}.1.json")["Body"].read()
        key = extract_s3_key_from_url(str(json.loads(meta_raw.decode("utf-8")).get("text_url") or ""))
        if key:
            return s3_client.get_object(Bucket=PMC_BUCKET, Key=key)["Body"].read().decode("utf-8", errors="replace")
    except (ClientError, BotoCoreError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.debug("Failed to fetch .txt for %s: %s", pmcid, exc)
    return None


def _is_verbatim_in_text(claim_text: str, normalized_txt: str) -> bool:
    """Check whether the core reported snippet from claim_text exists verbatim in article .txt."""
    if not normalized_txt:
        return False
    if "): " in claim_text:
        head, cell = claim_text.rsplit("): ", 1)
        row_lbl = head.split(" (", 1)[0].strip()
        cell_norm = re.sub(r"\s+", " ", cell).strip()
        if cell_norm not in normalized_txt and cell_norm.replace(" ", "") not in normalized_txt.replace(" ", ""):
            return False
        if len(row_lbl) >= 4:
            return row_lbl.lower() in normalized_txt.lower()
        return True
    snippet = re.sub(r"\s+", " ", claim_text).strip()
    return snippet in normalized_txt or snippet.replace(" ", "") in normalized_txt.replace(" ", "")


def _has_local_missing_cue(tbl: dict[str, object] | None, normalized_txt: str) -> str | None:
    """Check table caption, footnotes, row labels, and nearby article .txt context for exclusions."""
    if tbl is None:
        return None
    row_labels = " ".join(str(r[0]) for r in tbl.get("rows", []) if r)
    blob = f"{tbl.get('label', '')} {tbl.get('caption', '')} {' '.join(str(f) for f in tbl.get('footnotes', []))} {row_labels}"
    m = _ARTICLE_MISSING_CUE_RE.search(blob)
    if m:
        return f"Table text mentions '{m.group(0)}'"
    tbl_label = str(tbl.get("label") or "").strip().rstrip(".")
    if tbl_label and normalized_txt:
        for m_lbl in list(re.finditer(re.escape(tbl_label), normalized_txt, re.IGNORECASE))[:3]:
            pos = m_lbl.start()
            window = normalized_txt[max(0, pos - 200) : pos + 1400]
            m_win = _ARTICLE_MISSING_CUE_RE.search(window)
            if m_win:
                return f"Near {tbl_label} in .txt: '{m_win.group(0)}'"
    return None


def _find_small_missing_k(claim_text: str) -> int | None:
    """Check whether subtracting k in 1..5 missing subjects from header N explains reported p% within 0.15 pp."""
    if "): " not in claim_text:
        return None
    head, cell = claim_text.rsplit("): ", 1)
    n_matches = COL_N_RE.findall(head)
    m_cell = N_PCT_CELL_RE.match(cell.strip())
    if not n_matches or m_cell is None:
        return None
    denom = int(n_matches[-1].replace(",", ""))
    n_val = int(m_cell.group(2).replace(",", ""))
    p_rep = float(m_cell.group(4))
    for k in range(1, 6):
        adj = denom - k
        if adj <= 0 or n_val > adj or n_val == 0:
            continue
        if abs((100.0 * n_val / adj) - p_rep) <= 0.15:
            return k
    return None


def _has_systematic_positive_offset(tbl: dict[str, object] | None, claim_text: str) -> bool:
    """Detect registry columns where multiple n (p%) rows all exceed 100*n/N (undocumented missingness)."""
    if tbl is None or "): " not in claim_text:
        return False
    headers, rows = tbl.get("headers", []), tbl.get("rows", [])
    ncols = max([len(r) for r in headers + rows], default=0)
    for c in range(1, ncols):
        col_hdr = join_col_header(headers, c)
        if not col_hdr or f"({col_hdr}): " not in claim_text:
            continue
        n_matches = COL_N_RE.findall(get_innermost_header_cell(headers, c))
        if not n_matches:
            continue
        denom = int(n_matches[-1].replace(",", ""))
        diffs = []
        for row in rows:
            m = N_PCT_CELL_RE.match(row[c].strip() if c < len(row) else "")
            if m is None:
                continue
            n_val, p_rep = int(m.group(2).replace(",", "")), float(m.group(4))
            if 0 < n_val <= denom and p_rep <= 100.0:
                diffs.append(p_rep - (100.0 * n_val / denom))
        pos = sum(1 for d in diffs if d > 0.05)
        neg = sum(1 for d in diffs if d < -0.15)
        if pos >= 3 and neg == 0:
            return True
    return False


def _audit_candidate(s3_client, cand: dict[str, object]) -> dict[str, object]:
    """Audit one mined organic candidate against full S3 .txt and return verdict details."""
    pmcid = str(cand["pmcid"])
    raw_txt = _fetch_article_text(s3_client, pmcid)
    norm_txt = re.sub(r"\s+", " ", raw_txt).strip() if raw_txt else ""
    tables = cand.get("record", {}).get("tables", [])

    audited_findings: list[dict[str, object]] = []
    for f in cand["raw_findings"]:
        t_idx = f.get("table_index")
        tbl = tables[t_idx] if (isinstance(t_idx, int) and 0 <= t_idx < len(tables)) else None

        if not raw_txt:
            status, reason = "BORDERLINE", "S3 .txt unavailable; requires manual PMC HTML/PDF check"
        elif not _is_verbatim_in_text(f["claim_text"], norm_txt):
            status, reason = "REJECTED", "Claim/cell not matched verbatim in rendered S3 .txt"
        else:
            missing_cue = _has_local_missing_cue(tbl, norm_txt)
            if missing_cue:
                status, reason = "REJECTED", missing_cue
            elif f["rule"] == "RULE_3_STATCHECK":
                claim_l = f["claim_text"].lstrip()
                diff_p = abs(float(f["reported_value"]) - float(f["computed_value"]))
                if claim_l[:1].lower() == "t" and POSTHOC_RE.search(norm_txt):
                    status, reason = "REJECTED", "Article mentions post-hoc/adjusted p-values"
                elif claim_l[:1].lower() == "z" and diff_p <= 0.05 and EXACT_PERM_RE.search(norm_txt):
                    status, reason = "REJECTED", "Article uses Wilcoxon/exact permutation test (small exact-p diff)"
                else:
                    status, reason = "CONFIRMED", "Verbatim in .txt with no post-hoc/exact-p cue"
            elif f["rule"] == "RULE_2_N_PCT":
                if float(f["reported_value"]) == 100.0 and _DELIVERY_SUBSET_RE.search(norm_txt):
                    status, reason = "REJECTED", "100% rate likely reflects delivery/live-birth subset"
                elif _has_systematic_positive_offset(tbl, f["claim_text"]):
                    status = "BORDERLINE"
                    reason = "Column exhibits systematic positive (p - n/N) offset suggestive of undocumented missingness"
                else:
                    k_miss = _find_small_missing_k(f["claim_text"])
                    if k_miss is not None:
                        status = "BORDERLINE"
                        reason = f"Plausible {k_miss}-patient missing denominator explains reported %; verify manually"
                    else:
                        status, reason = "CONFIRMED", "Verbatim in .txt, no missing-data cues, unexplained by k<=5 missingness"
            else:
                status, reason = "CONFIRMED", "Verbatim in .txt with zero missing-data/exclusion cues"

        audited_findings.append({**f, "verification_status": status, "verification_reason": reason})

    statuses = {f["verification_status"] for f in audited_findings}
    if "BORDERLINE" in statuses:
        overall = "BORDERLINE"
    elif "CONFIRMED" in statuses:
        overall = "CONFIRMED"
    else:
        overall = "REJECTED"
    return {**cand, "verification_status": overall, "audited_findings": audited_findings}


def audit_organic_candidates(
    in_jsonl: Path,
    out_verified_jsonl: Path,
    out_review_md: Path,
    workers: int = 12,
) -> dict[str, int]:
    """Cross-verify mined organic candidates and write verified JSONL + human QA markdown."""
    candidates = [json.loads(line) for line in in_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    s3_client = build_anonymous_s3_client(max_pool_connections=max(16, workers * 2))

    audited: list[dict[str, object]] = []
    if candidates:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_audit_candidate, s3_client, c) for c in candidates]
            for fut in as_completed(futures):
                audited.append(fut.result())

    order = {"CONFIRMED": 0, "BORDERLINE": 1, "REJECTED": 2}
    audited.sort(key=lambda c: (order[c["verification_status"]], c["doc_id"]))

    out_verified_jsonl.parent.mkdir(parents=True, exist_ok=True)
    counts = {"total": len(audited), "CONFIRMED": 0, "BORDERLINE": 0, "REJECTED": 0}

    with out_verified_jsonl.open("w", encoding="utf-8") as fout:
        for cand in audited:
            counts[cand["verification_status"]] += 1
            if cand["verification_status"] != "CONFIRMED":
                continue
            confirmed_raw = [f for f in cand["audited_findings"] if f["verification_status"] == "CONFIRMED"]
            if not confirmed_raw:
                continue
            gt_findings = []
            for f in confirmed_raw:
                gt_item: dict[str, object] = {
                    "error_type": f["error_type"],
                    "claim_text": f["claim_text"],
                    "reported_value": f["reported_value"],
                    "computed_value": f["computed_value"],
                    "tolerance": f["tolerance"],
                }
                if f.get("alt_computed_values"):
                    gt_item["alt_computed_values"] = f["alt_computed_values"]
                gt_findings.append(gt_item)
            verified_rec = {
                **{k: v for k, v in cand.items() if k != "audited_findings"},
                "origin": "organic_verified_auto",
                "verified_auto": True,
                "verified_manual": False,
                "rules_triggered": sorted({str(f["rule"]) for f in confirmed_raw}),
                "raw_findings": confirmed_raw,
                "ground_truth": {"verdict": "ERROR_FOUND", "findings": gt_findings},
            }
            fout.write(json.dumps(verified_rec, ensure_ascii=False) + "\n")

    md_lines = [
        "# Organic PMC Error Candidate Review",
        "",
        f"Total scanned candidates: **{counts['total']}** | "
        f"CONFIRMED: **{counts['CONFIRMED']}** | "
        f"BORDERLINE: **{counts['BORDERLINE']}** | "
        f"REJECTED: **{counts['REJECTED']}**",
        "",
    ]
    for cand in audited:
        md_lines.append(
            f"## [{cand['verification_status']}] {cand['pmcid']} (PMID {cand['pmid']}, {cand['pub_year']})"
        )
        md_lines.append(f"- **Title:** {cand['title']}")
        md_lines.append(f"- **Link:** {cand['source_url']}")
        for f in cand["audited_findings"]:
            md_lines.append(
                f"- `[ ]` **[{f['verification_status']}]** `{f['rule']}` — `{f['claim_text']}` | "
                f"{f['evidence']} (*{f['verification_reason']}*)"
            )
        md_lines.append("")

    out_review_md.parent.mkdir(parents=True, exist_ok=True)
    out_review_md.write_text("\n".join(md_lines), encoding="utf-8")
    return counts


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for organic candidate verification."""
    parser = argparse.ArgumentParser(description="Cross-verify mined organic PMC errors against S3 article text.")
    parser.add_argument("--in-jsonl", type=Path, required=True)
    parser.add_argument("--out-verified-jsonl", type=Path, required=True)
    parser.add_argument("--out-review-md", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    """Run organic PMC candidate cross-verification."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    counts = audit_organic_candidates(args.in_jsonl, args.out_verified_jsonl, args.out_review_md, args.workers)
    logger.info("Organic verification finished: %s", counts)


if __name__ == "__main__":
    main()
