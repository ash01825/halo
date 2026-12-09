"""Three-rule zero-ambiguity organic error miner for PMC OA clinical trials (no GRIM)."""

import argparse
import json
import logging
import math
from pathlib import Path
import re

from scipy import stats

from scripts.competition.table_grid import join_col_header

logger = logging.getLogger(__name__)

_MISSING_DATA_RE = re.compile(
    r"\b(?:missing|excluded|exclusion|unknown|not\s+reported|not\s+available|"
    r"not\s+applicable|unclassified|declined|unspecified|subset|"
    r"check\s+all|more\s+than\s+one|multiple\s+responses?|overlapping|overlap|"
    r"complete[\s-]case|denominator[s]?\s+vary|different\s+denominators)\b",
    re.IGNORECASE,
)
_CONTINUOUS_CUE_RE = re.compile(
    r"\b(?:mean|median|iqr|sd|standard\s+deviation|range|score|age|bmi|weight|"
    r"height|mg/dl|mmol|mmhg|hours?|days?|weeks?|months?|years?|rate|ratio|"
    r"odds|hazard|index|duration|volume|dosage|dose|subtotal)\b",
    re.IGNORECASE,
)
_PCT_CUE_RE = re.compile(r"(?:\(\s*%\s*\)|n\s*\(\s*%\s*\)|percent|%)", re.IGNORECASE)
_INT_ONLY_RE = re.compile(r"^\s*(\d{1,3}(?:,\d{3})*|\d+)\s*$")
_N_PCT_CELL_RE = re.compile(
    r"^\s*(\d{1,3}(?:,\d{3})*|\d+)\s*\(\s*(\d+(?:\.\d+)?)\s*%?\s*\)\s*$"
)
_COL_N_RE = re.compile(r"\b[Nn]\s*=\s*(\d{1,3}(?:,\d{3})*|\d+)\b")
_TOTAL_LABEL_RE = re.compile(r"^(?:total(?:\s+(?:patients|subjects|participants|cases|events|n))?|all\s+(?:patients|subjects|participants)|overall)\b", re.IGNORECASE)

_STAT_PATTERNS = (
    (
        "t",
        re.compile(
            r"\bt\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*([-−+]?\d+(?:\.\d+)?)\s*[,;]\s*p\s*([<=>≤≥])\s*(0?\.\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "F",
        re.compile(
            r"\bF\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*(\d+(?:\.\d+)?)\s*[,;]\s*p\s*([<=>≤≥])\s*(0?\.\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chi2",
        re.compile(
            r"(?:\bchi2\b|\bchi[\s-]?square[d]?\b|χ2|X2)\s*\(\s*(\d+(?:\.\d+)?)(?:\s*,\s*[Nn]\s*=\s*\d+)?\s*\)\s*=\s*(\d+(?:\.\d+)?)\s*[,;]\s*p\s*([<=>≤≥])\s*(0?\.\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "r",
        re.compile(
            r"\br\s*\(\s*(\d+)\s*\)\s*=\s*([-−+]?(?:0?\.\d+|1(?:\.0+)?))\s*[,;]\s*p\s*([<=>≤≥])\s*(0?\.\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "z",
        re.compile(
            r"\b[zZ]\s*=\s*([-−+]?\d+(?:\.\d+)?)\s*[,;]\s*p\s*([<=>≤≥])\s*(0?\.\d+)\b"
        ),
    ),
)


def _decimal_places(num_str: str) -> int:
    s = num_str.strip()
    return len(s.split(".", 1)[1]) if "." in s else 0


def _innermost_header_cell(headers: list[list[str]], col_idx: int) -> str:
    for h_row in reversed(headers):
        if col_idx < len(h_row) and h_row[col_idx].strip():
            return h_row[col_idx].strip()
    return ""


def _parse_int_count_cell(cell: str, allow_n_pct: bool) -> int | None:
    txt = cell.strip()
    if "±" in txt or "/" in txt:
        return None
    m_int = _INT_ONLY_RE.match(txt)
    if m_int:
        return int(m_int.group(1).replace(",", ""))
    if allow_n_pct:
        m_npct = _N_PCT_CELL_RE.match(txt)
        if m_npct:
            return int(m_npct.group(1).replace(",", ""))
    return None


def _mine_rule1_total_sums(record: dict[str, object], tbl: dict[str, object], tbl_idx: int) -> list[dict[str, object]]:
    """Rule 1: Explicit Total row/column integer count sum off by >= 2 with no missing-data cues."""
    findings: list[dict[str, object]] = []
    caption = str(tbl.get("caption") or "")
    footnotes = " ".join(str(f) for f in tbl.get("footnotes", []))
    if _MISSING_DATA_RE.search(caption) or _MISSING_DATA_RE.search(footnotes):
        return findings

    headers = tbl.get("headers", [])
    rows = tbl.get("rows", [])
    if len(rows) < 4:
        return findings
    ncols = max([len(r) for r in headers + rows], default=0)

    # Check column-wise Total row within contiguous blocks.
    for col_idx in range(1, ncols):
        col_hdr = join_col_header(headers, col_idx)
        if _CONTINUOUS_CUE_RE.search(col_hdr) or _MISSING_DATA_RE.search(col_hdr):
            continue
        allow_n_pct = bool(_PCT_CUE_RE.search(col_hdr))
        block: list[tuple[str, int, str]] = []

        for row in rows:
            label = row[0].strip() if row else ""
            cell = row[col_idx].strip() if col_idx < len(row) else ""
            is_blank_row = all(not (row[c].strip() if c < len(row) else "") for c in range(1, ncols))
            if is_blank_row:
                block = []
                continue
            if _MISSING_DATA_RE.search(label) or _CONTINUOUS_CUE_RE.search(label):
                block = []
                continue
            row_allow_npct = allow_n_pct or bool(_PCT_CUE_RE.search(label)) or ("%" in cell)
            val = _parse_int_count_cell(cell, allow_n_pct=row_allow_npct)
            if val is None:
                # Reset block when encountering non-integer cells (e.g. percentages/means) to avoid partial blocks.
                block = []
                continue

            if _TOTAL_LABEL_RE.match(label):
                if len(block) >= 3:
                    computed = sum(v for _, v, _ in block)
                    if computed > 0 and abs(computed - val) >= 2:
                        # Guard against sub-tables where Total already equals a small header N or repeats an item.
                        if val > 0 and max(computed, val) / max(1, min(computed, val)) < 3.0:
                            findings.append(
                                {
                                    "rule": "RULE_1_TOTAL_SUM",
                                    "table_index": tbl_idx,
                                    "error_type": "ARITHMETIC_SUM",
                                    "claim_text": f"{label} ({col_hdr}): {cell}",
                                    "reported_value": float(val),
                                    "computed_value": float(computed),
                                    "tolerance": 0.0,
                                    "evidence": f"Sum of {len(block)} rows = {computed} vs reported {val} (diff={abs(computed - val)})",
                                }
                            )
                block = []
            else:
                block.append((label, val, cell))

    # Check horizontal Total column when present as col 1 or rightmost data col.
    if ncols >= 4:
        skip_col_re = re.compile(
            r"(?:^p$|\bp[\s-]*val|^%$|^(?:percent(?:age)?|pct)$|\b(?:cor|or|rr|hr)\b|95%\s*ci|\bci\b)",
            re.IGNORECASE,
        )
        candidate_total_cols = []
        for tcol in (1, ncols - 1):
            hdr = join_col_header(headers, tcol)
            if _TOTAL_LABEL_RE.match(hdr.split("/")[-1].strip()) and not _CONTINUOUS_CUE_RE.search(hdr):
                candidate_total_cols.append((tcol, hdr))
        for total_col, total_hdr in candidate_total_cols:
            other_cols = [
                c for c in range(1, ncols)
                if c != total_col
                and not skip_col_re.search(join_col_header(headers, c).split("/")[-1].strip())
                and not skip_col_re.search(join_col_header(headers, c).strip())
            ]
            if len(other_cols) < 2:
                continue
            # Partition columns by top-row super-header span only when every subgroup has >= 2 columns.
            col_groups: list[list[int]] = []
            if len(headers) >= 2:
                raw_groups: list[list[int]] = []
                current_group: list[int] = []
                prev_top_lbl = ""
                for c in other_cols:
                    top_lbl = headers[0][c].strip() if c < len(headers[0]) else ""
                    is_new_span = bool(top_lbl) and top_lbl != prev_top_lbl
                    if is_new_span and current_group:
                        raw_groups.append(current_group)
                        current_group = [c]
                    else:
                        current_group.append(c)
                    if top_lbl:
                        prev_top_lbl = top_lbl
                if current_group:
                    raw_groups.append(current_group)
                if len(raw_groups) >= 2 and all(len(g) >= 2 for g in raw_groups):
                    col_groups = raw_groups
                elif len(raw_groups) >= 2 and any(len(g) >= 2 for g in raw_groups):
                    # Ambiguous mixed single-col + multi-col spans: skip rather than dropping a column.
                    continue
            if not col_groups:
                col_groups = [other_cols]

            allow_n_pct = bool(_PCT_CUE_RE.search(total_hdr))
            for grp in col_groups:
                grp_hdrs = [join_col_header(headers, c) for c in grp]
                if any(_MISSING_DATA_RE.search(h) or _CONTINUOUS_CUE_RE.search(h) or _TOTAL_LABEL_RE.match(h) for h in grp_hdrs):
                    continue
                for row in rows:
                    label = row[0].strip() if row else ""
                    if _MISSING_DATA_RE.search(label) or _CONTINUOUS_CUE_RE.search(label):
                        continue
                    row_allow = allow_n_pct or bool(_PCT_CUE_RE.search(label))
                    addends = [_parse_int_count_cell(row[c] if c < len(row) else "", row_allow) for c in grp]
                    tot = _parse_int_count_cell(row[total_col] if total_col < len(row) else "", row_allow)
                    if tot is not None and all(a is not None for a in addends):
                        computed = sum(a for a in addends if a is not None)
                        if computed > 0 and abs(computed - tot) >= 2:
                            findings.append(
                                {
                                    "rule": "RULE_1_TOTAL_SUM",
                                    "table_index": tbl_idx,
                                    "error_type": "ARITHMETIC_SUM",
                                    "claim_text": f"{label} ({total_hdr}): {row[total_col].strip()}",
                                    "reported_value": float(tot),
                                    "computed_value": float(computed),
                                    "tolerance": 0.0,
                                    "evidence": f"Row sum across {len(addends)} columns ({', '.join(grp_hdrs)}) = {computed} vs reported {tot}",
                                }
                            )

    return findings


def _is_row_percentage_row(row: list[str], ncols: int) -> bool:
    """Detect rows reporting horizontal row percentages (p_c = 100 * n_c / sum(n_c)) summing to ~100%."""
    pairs: list[tuple[int, float]] = []
    for c in range(1, ncols):
        cell = row[c].strip() if c < len(row) else ""
        m = _N_PCT_CELL_RE.match(cell)
        if m is not None:
            pairs.append((int(m.group(1).replace(",", "")), float(m.group(2))))
    if len(pairs) < 2:
        return False
    row_n_sum = sum(n for n, _ in pairs)
    row_p_sum = sum(p for _, p in pairs)
    if row_n_sum <= 0 or not (98.0 <= row_p_sum <= 102.0):
        return False
    return all(abs(p - (100.0 * n / row_n_sum)) <= 1.5 for n, p in pairs)


def _mine_rule2_n_pct(record: dict[str, object], tbl: dict[str, object], tbl_idx: int) -> list[dict[str, object]]:
    """Rule 2: Explicit n (p%) vs column header N off by > 1.5 percentage points."""
    findings: list[dict[str, object]] = []
    caption = str(tbl.get("caption") or "")
    footnotes = " ".join(str(f) for f in tbl.get("footnotes", []))
    if _MISSING_DATA_RE.search(caption) or _MISSING_DATA_RE.search(footnotes):
        return findings

    headers = tbl.get("headers", [])
    rows = tbl.get("rows", [])
    if not headers or not rows:
        return findings
    ncols = max([len(r) for r in headers + rows], default=0)
    if any(_is_row_percentage_row(r, ncols) for r in rows):
        return findings

    for col_idx in range(1, ncols):
        col_hdr = join_col_header(headers, col_idx)
        inner_hdr = _innermost_header_cell(headers, col_idx)
        if _MISSING_DATA_RE.search(col_hdr) or _CONTINUOUS_CUE_RE.search(col_hdr):
            continue
        # Only trust N= from the innermost header cell to avoid super-header combined-N attribution.
        n_matches = _COL_N_RE.findall(inner_hdr)
        if not n_matches:
            continue
        denom = int(n_matches[-1].replace(",", ""))
        if denom < 10:
            continue
        hdr_has_pct = bool(_PCT_CUE_RE.search(col_hdr))

        valid_count = 0
        col_mismatches: list[dict[str, object]] = []
        for row in rows:
            label = row[0].strip() if row else ""
            cell = row[col_idx].strip() if col_idx < len(row) else ""
            if _MISSING_DATA_RE.search(label) or _CONTINUOUS_CUE_RE.search(label) or _COL_N_RE.search(label):
                continue
            m_cell = _N_PCT_CELL_RE.match(cell)
            if m_cell is None:
                continue
            cell_has_pct = "%" in cell or hdr_has_pct or bool(_PCT_CUE_RE.search(label))
            if not cell_has_pct:
                continue
            n_val = int(m_cell.group(1).replace(",", ""))
            p_rep = float(m_cell.group(2))
            if n_val > denom or p_rep > 100.0:
                continue
            p_expected = 100.0 * n_val / denom
            diff = abs(p_rep - p_expected)
            if diff <= 1.5:
                if not (n_val == 0 and p_rep == 0.0):
                    valid_count += 1
            else:
                col_mismatches.append(
                    {
                        "rule": "RULE_2_N_PCT",
                        "table_index": tbl_idx,
                        "error_type": "PERCENTAGE_OR_RATIO",
                        "claim_text": f"{label} ({col_hdr}): {cell}",
                        "reported_value": round(p_rep, 4),
                        "computed_value": round(p_expected, 4),
                        "tolerance": 1.5,
                        "evidence": f"{n_val}/{denom} = {p_expected:.2f}% vs reported {p_rep}% (diff={diff:.2f} pp)",
                    }
                )
        total_cells = valid_count + len(col_mismatches)
        if col_mismatches and valid_count >= 3 and len(col_mismatches) <= max(1, int(0.20 * total_cells)):
            findings.extend(col_mismatches)
    return findings


def _compute_p_interval(test_type: str, stat_str: str, df_vals: tuple[float, ...]) -> tuple[float, float] | None:
    """Compute [p_min, p_max] across both one- and two-tailed hypotheses within half-ULP stat rounding."""
    stat_val = float(stat_str.replace("−", "-"))
    dp = _decimal_places(stat_str)
    half_ulp = 0.5 * (10.0 ** (-dp))
    lo = stat_val - half_ulp
    hi = stat_val + half_ulp

    p_candidates: list[float] = []
    if test_type == "t":
        df = df_vals[0]
        if df <= 0:
            return None
        for s in (abs(lo), abs(hi), 0.0 if lo <= 0 <= hi else abs(stat_val)):
            sf = float(stats.t.sf(s, df))
            p_candidates.extend([sf, min(1.0, 2.0 * sf)])
    elif test_type == "F":
        df1, df2 = df_vals
        if df1 <= 0 or df2 <= 0:
            return None
        for s in (max(0.0, lo), max(0.0, hi)):
            p_candidates.append(float(stats.f.sf(s, df1, df2)))
    elif test_type == "chi2":
        df = df_vals[0]
        if df <= 0:
            return None
        for s in (max(0.0, lo), max(0.0, hi)):
            p_candidates.append(float(stats.chi2.sf(s, df)))
    elif test_type == "z":
        for s in (abs(lo), abs(hi), 0.0 if lo <= 0 <= hi else abs(stat_val)):
            sf = float(stats.norm.sf(s))
            p_candidates.extend([sf, min(1.0, 2.0 * sf)])
    elif test_type == "r":
        df = df_vals[0]
        if df < 1 or abs(stat_val) > 1.0:
            return None
        r_cands = [max(-0.999999, min(0.999999, lo)), max(-0.999999, min(0.999999, hi))]
        if lo <= 0.0 <= hi:
            r_cands.append(0.0)
        for r_val in r_cands:
            t_stat = abs(r_val) * math.sqrt(df / max(1e-12, 1.0 - r_val * r_val))
            sf = float(stats.t.sf(t_stat, df))
            p_candidates.extend([sf, min(1.0, 2.0 * sf)])
    else:
        return None

    return min(p_candidates), max(p_candidates)


def _check_p_contradiction(p_interval: tuple[float, float], op: str, p_rep_str: str) -> tuple[bool, float]:
    """Return (is_contradiction, representative_computed_p)."""
    p_min, p_max = p_interval
    p_rep = float(p_rep_str)
    dp_p = _decimal_places(p_rep_str)
    half_ulp_p = 0.5 * (10.0 ** (-dp_p))
    rep_lo = max(0.0, p_rep - half_ulp_p)
    rep_hi = min(1.0, p_rep + half_ulp_p)

    if op == "=":
        disjoint = p_max < rep_lo or p_min > rep_hi
        gap = min(abs(p_max - p_rep), abs(p_min - p_rep))
        rep_computed = p_max if p_max < p_rep else p_min
        return (disjoint and gap > 0.01), rep_computed
    if op in ("<", "≤"):
        # Reported p < val contradicts computed only if even p_min exceeds val by > 0.01.
        return (p_min > p_rep + 0.01), p_min
    if op in (">", "≥"):
        # Reported p > val contradicts computed only if even p_max is below val by > 0.01.
        return (p_max < p_rep - 0.01), p_max
    return False, p_min


def _mine_rule3_statcheck(text: str) -> list[dict[str, object]]:
    """Rule 3: statcheck-style (test_type, df, stat, p) contradictions with rounding intervals."""
    findings: list[dict[str, object]] = []
    if not text:
        return findings

    for test_type, pattern in _STAT_PATTERNS:
        for match in pattern.finditer(text):
            groups = match.groups()
            if test_type == "F":
                df_vals = (float(groups[0]), float(groups[1]))
                stat_str, op, p_str = groups[2], groups[3], groups[4]
            elif test_type == "z":
                df_vals = ()
                stat_str, op, p_str = groups[0], groups[1], groups[2]
            else:
                df_vals = (float(groups[0]),)
                stat_str, op, p_str = groups[1], groups[2], groups[3]

            p_interval = _compute_p_interval(test_type, stat_str, df_vals)
            if p_interval is None:
                continue
            is_bad, comp_p = _check_p_contradiction(p_interval, op, p_str)
            if is_bad:
                findings.append(
                    {
                        "rule": "RULE_3_STATCHECK",
                        "table_index": None,
                        "error_type": "STAT_CONSISTENCY",
                        "claim_text": match.group(0),
                        "reported_value": float(p_str),
                        "computed_value": round(comp_p, 6),
                        "tolerance": 0.01,
                        "evidence": (
                            f"{match.group(0)} yields p in [{p_interval[0]:.6f}, {p_interval[1]:.6f}]"
                        ),
                    }
                )
    return findings


def mine_pmc_record(record: dict[str, object]) -> list[dict[str, object]]:
    """Run all 3 zero-ambiguity organic error rules on one parsed PMC record."""
    findings: list[dict[str, object]] = []
    tables = record.get("tables", [])
    for idx, tbl in enumerate(tables):
        findings.extend(_mine_rule1_total_sums(record, tbl, idx))
        findings.extend(_mine_rule2_n_pct(record, tbl, idx))
    prose = str(record.get("results_prose") or "")
    findings.extend(_mine_rule3_statcheck(prose))
    return findings


def mine_organic_candidates(in_jsonl: Path, out_jsonl: Path) -> dict[str, int]:
    """Mine zero-ambiguity organic error candidates from raw PMC JSONL."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rule_counts = {"RULE_1_TOTAL_SUM": 0, "RULE_2_N_PCT": 0, "RULE_3_STATCHECK": 0}
    docs_scanned = 0
    docs_with_findings = 0

    with in_jsonl.open("r", encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            docs_scanned += 1
            rec = json.loads(line)
            findings = mine_pmc_record(rec)
            if not findings:
                continue
            docs_with_findings += 1
            for f in findings:
                rule_counts[f["rule"]] += 1

            # Format clean ground_truth matching IDEA.md §4A schema.
            gt_findings = [
                {
                    "error_type": f["error_type"],
                    "claim_text": f["claim_text"],
                    "reported_value": f["reported_value"],
                    "computed_value": f["computed_value"],
                    "tolerance": f["tolerance"],
                }
                for f in findings
            ]
            candidate = {
                "doc_id": rec["doc_id"],
                "source": "pmc_oa",
                "origin": "organic_candidate",
                "split": rec["split"],
                "pmcid": rec["pmcid"],
                "pmid": rec["pmid"],
                "journal_issn": rec["journal_issn"],
                "journal_title": rec["journal_title"],
                "pub_year": rec["pub_year"],
                "title": rec["title"],
                "source_url": rec["source_url"],
                "verified_manual": False,
                "rules_triggered": sorted({f["rule"] for f in findings}),
                "raw_findings": findings,
                "ground_truth": {"verdict": "ERROR_FOUND", "findings": gt_findings},
                "record": rec,
            }
            fout.write(json.dumps(candidate, ensure_ascii=False) + "\n")

    return {"docs_scanned": docs_scanned, "docs_with_findings": docs_with_findings, **rule_counts}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for organic PMC error mining."""
    parser = argparse.ArgumentParser(description="Mine 3-rule zero-ambiguity organic errors from PMC JSONL.")
    parser.add_argument("--in-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run organic PMC error miner."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    stats_out = mine_organic_candidates(args.in_jsonl, args.out_jsonl)
    logger.info("PMC organic mining finished: %s", stats_out)


if __name__ == "__main__":
    main()
