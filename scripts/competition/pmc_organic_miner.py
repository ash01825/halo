"""Three-rule zero-ambiguity organic error miner for PMC OA clinical trials (no GRIM)."""

import argparse
import json
import logging
import math
import re
from pathlib import Path

from scipy import stats

from scripts.competition.numeric_parsing import (
    COL_N_RE,
    N_PCT_CELL_RE,
    TOTAL_LABEL_RE,
    count_decimal_places,
)
from scripts.competition.table_grid import get_innermost_header_cell, join_col_header

logger = logging.getLogger(__name__)

_MISSING_DATA_RE = re.compile(
    r"\b(?:missing|excluded|exclusion|unknown|not\s+reported|not\s+available|"
    r"not\s+applicable|unclassified|declined|unspecified|subset|among\s+\d+\s+patients|"
    r"check\s+all|more\s+than\s+one|multiple\s+responses?|overlapping|overlap|"
    r"complete[\s-]case|complete\s+data|denominator[s]?\s+vary|different\s+denominators|"
    r"unique\s+drugs?|distinct\s+drugs?|stratif\w*|subgroups?|moderat\w*)\b",
    re.IGNORECASE,
)
_SUBSET_SLASH_CELL_RE = re.compile(r"\b\d+\s*/\s*\d+\s*\(")
_SECTION_OVERRIDE_RE = re.compile(
    r"(?:\b[Nn]\s*=\s*\d+|\bsurvivors?\b|\bper\s+(?:vessel|lesion|eye|tooth|teeth|segment|sample|biopsy|procedure|cycle|visit)\b)",
    re.IGNORECASE,
)
CONTINUOUS_CUE_RE = re.compile(
    r"\b(?:mean|median|iqr|sd|standard\s+deviation|range|score|age|bmi|weight|"
    r"height|mg/dl|mmol|mmhg|hours?|days?|weeks?|months?|years?|rate|ratio|"
    r"odds|hazard|index|duration|volume|dosage|dose|subtotal)\b",
    re.IGNORECASE,
)
_PCT_CUE_RE = re.compile(r"(?:\(\s*%\s*\)|n\s*\(\s*%\s*\)|percent|%)", re.IGNORECASE)
_INT_ONLY_RE = re.compile(r"^\s*(\d{1,3}(?:,\d{3})*|\d+)\s*$")
_SKIP_TOTAL_COL_RE = re.compile(
    r"(?:^p$|\bp[\s-]*val|^%$|^(?:percent(?:age)?|pct)$|\b(?:cor|or|rr|hr)\b|95%\s*ci|\bci\b)",
    re.IGNORECASE,
)
_EMPTY_SECTION_CELLS = frozenset({"", "-", "—", "–", "…", "..."})
POSTHOC_RE = re.compile(
    r"\b(?:tukey|bonferroni|holm|hochberg|sidak|scheffe|dunnett|post[\s-]?hoc|adjusted\s+p)\b",
    re.IGNORECASE,
)
EXACT_PERM_RE = re.compile(
    r"\b(?:wilcoxon|mann[\s-]?whitney|signed[\s-]?rank|exact\s+sig|permutation)\b",
    re.IGNORECASE,
)

STAT_PATTERNS = (
    (
        "t",
        re.compile(
            r"(?P<prefix>\bt\s*\(\s*(?P<df1>\d+(?:\.\d+)?)\s*\)\s*=\s*(?P<stat>[-−+]?\d+(?:\.\d+)?)\s*[,;]\s*p\s*)(?P<op>[<=>≤≥])\s*(?P<pval>0?\.\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "F",
        re.compile(
            r"(?P<prefix>\bF\s*\(\s*(?P<df1>\d+(?:\.\d+)?)\s*,\s*(?P<df2>\d+(?:\.\d+)?)\s*\)\s*=\s*(?P<stat>\d+(?:\.\d+)?)\s*[,;]\s*p\s*)(?P<op>[<=>≤≥])\s*(?P<pval>0?\.\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chi2",
        re.compile(
            r"(?P<prefix>(?:\bchi2\b|\bchi[\s-]?square[d]?\b|χ2|X2)\s*\(\s*(?P<df1>\d+(?:\.\d+)?)(?:\s*,\s*[Nn]\s*=\s*\d+)?\s*\)\s*=\s*(?P<stat>\d+(?:\.\d+)?)\s*[,;]\s*p\s*)(?P<op>[<=>≤≥])\s*(?P<pval>0?\.\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "r",
        re.compile(
            r"(?P<prefix>\br\s*\(\s*(?P<df1>\d+)\s*\)\s*=\s*(?P<stat>[-−+]?(?:0?\.\d+|1(?:\.0+)?))\s*[,;]\s*p\s*)(?P<op>[<=>≤≥])\s*(?P<pval>0?\.\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "z",
        re.compile(
            r"(?P<prefix>\b[zZ]\s*=\s*(?P<stat>[-−+]?\d+(?:\.\d+)?)\s*[,;]\s*p\s*)(?P<op>[<=>≤≥])\s*(?P<pval>0?\.\d+)\b"
        ),
    ),
)


def _parse_int_count_cell(cell: str, allow_n_pct: bool) -> int | None:
    txt = cell.strip()
    if "±" in txt or "/" in txt:
        return None
    m_int = _INT_ONLY_RE.match(txt)
    if m_int:
        return int(m_int.group(1).replace(",", ""))
    if allow_n_pct:
        m_npct = N_PCT_CELL_RE.match(txt)
        if m_npct:
            return int(m_npct.group(2).replace(",", ""))
    return None


def _group_super_headers(headers: list[list[str]], other_cols: list[int]) -> list[list[int]] | None:
    """Group other_cols by headers[0] super-header spans when every subgroup has >= 2 columns."""
    if len(headers) < 2:
        return [other_cols]
    raw_groups: list[list[int]] = []
    current_group: list[int] = []
    prev_top_lbl = ""
    for c in other_cols:
        top_lbl = headers[0][c].strip() if c < len(headers[0]) else ""
        if top_lbl and top_lbl != prev_top_lbl and current_group:
            raw_groups.append(current_group)
            current_group = [c]
        else:
            current_group.append(c)
        if top_lbl:
            prev_top_lbl = top_lbl
    if current_group:
        raw_groups.append(current_group)
    if len(raw_groups) >= 2 and all(len(g) >= 2 for g in raw_groups):
        return raw_groups
    if len(raw_groups) >= 2 and any(len(g) >= 2 for g in raw_groups):
        return None
    return [other_cols]


def _mine_rule1_total_sums(tbl: dict[str, object], tbl_idx: int) -> list[dict[str, object]]:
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

    for col_idx in range(1, ncols):
        col_hdr = join_col_header(headers, col_idx)
        if CONTINUOUS_CUE_RE.search(col_hdr) or _MISSING_DATA_RE.search(col_hdr):
            continue
        allow_n_pct = bool(_PCT_CUE_RE.search(col_hdr))
        block: list[tuple[str, int, str]] = []

        for row in rows:
            label = row[0].strip() if row else ""
            cell = row[col_idx].strip() if col_idx < len(row) else ""
            if all(not (row[c].strip() if c < len(row) else "") for c in range(1, ncols)):
                block = []
                continue
            if _MISSING_DATA_RE.search(label) or CONTINUOUS_CUE_RE.search(label):
                block = []
                continue
            row_allow_npct = allow_n_pct or bool(_PCT_CUE_RE.search(label)) or ("%" in cell)
            val = _parse_int_count_cell(cell, allow_n_pct=row_allow_npct)
            if val is None:
                block = []
                continue
            if TOTAL_LABEL_RE.match(label):
                if len(block) >= 3:
                    computed = sum(v for _, v, _ in block)
                    if computed > 0 and abs(computed - val) >= 2 and val > 0 and max(computed, val) / max(1, min(computed, val)) < 3.0:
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

    if ncols >= 4:
        col_hdrs = {c: join_col_header(headers, c) for c in range(1, ncols)}
        for total_col in (1, ncols - 1):
            total_hdr = col_hdrs[total_col]
            if not TOTAL_LABEL_RE.match(total_hdr.split("/")[-1].strip()) or CONTINUOUS_CUE_RE.search(total_hdr):
                continue
            other_cols = [
                c for c in range(1, ncols)
                if c != total_col
                and not _SKIP_TOTAL_COL_RE.search(col_hdrs[c].split("/")[-1].strip())
                and not _SKIP_TOTAL_COL_RE.search(col_hdrs[c])
            ]
            if len(other_cols) < 2:
                continue
            col_groups = _group_super_headers(headers, other_cols)
            if col_groups is None:
                continue
            allow_n_pct = bool(_PCT_CUE_RE.search(total_hdr))

            for row in rows:
                label = row[0].strip() if row else ""
                if _MISSING_DATA_RE.search(label) or CONTINUOUS_CUE_RE.search(label):
                    continue
                row_allow = allow_n_pct or bool(_PCT_CUE_RE.search(label))
                tot = _parse_int_count_cell(row[total_col] if total_col < len(row) else "", row_allow)
                if tot is None or tot <= 0:
                    continue

                # Multi-group super-headers can represent either repeated stratifications (each group sums to Total)
                # or partitioned arms whose full sum equals Total. Pick the matching interpretation.
                all_vals = [_parse_int_count_cell(row[c] if c < len(row) else "", row_allow) for c in other_cols]
                if not all(v is not None for v in all_vals):
                    continue
                if len(col_groups) >= 2:
                    grp_sums = [sum(_parse_int_count_cell(row[c], row_allow) or 0 for c in grp) for grp in col_groups]
                    full_sum = sum(v for v in all_vals if v is not None)
                    is_stratified = any(abs(gs - tot) <= 0.25 * tot for gs in grp_sums) and abs(full_sum - tot) > 0.4 * tot
                    target_groups = col_groups if is_stratified else [other_cols]
                else:
                    target_groups = [other_cols]

                for grp in target_groups:
                    grp_hdrs = [col_hdrs[c] for c in grp]
                    if any(_MISSING_DATA_RE.search(h) or CONTINUOUS_CUE_RE.search(h) or TOTAL_LABEL_RE.match(h.split("/")[-1].strip()) for h in grp_hdrs):
                        continue
                    computed = sum(_parse_int_count_cell(row[c], row_allow) or 0 for c in grp)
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
                                "evidence": f"Row sum across {len(grp)} columns ({', '.join(grp_hdrs)}) = {computed} vs reported {tot}",
                            }
                        )
    return findings


def is_row_percentage_table(headers: list[list[str]], rows: list[list[str]]) -> bool:
    """Detect tables reporting horizontal row percentages that diverge from column header N."""
    if not headers or not rows:
        return False
    ncols = max([len(r) for r in headers + rows], default=0)
    col_denoms: dict[int, int] = {}
    for c in range(1, ncols):
        m_n = COL_N_RE.findall(get_innermost_header_cell(headers, c))
        if m_n:
            col_denoms[c] = int(m_n[-1].replace(",", ""))

    for row in rows:
        entries: list[tuple[int, int, float]] = []
        for c in range(1, ncols):
            cell = row[c].strip() if c < len(row) else ""
            m = N_PCT_CELL_RE.match(cell)
            if m is not None:
                entries.append((c, int(m.group(2).replace(",", "")), float(m.group(4))))
        if len(entries) < 2:
            continue
        row_n_sum = sum(n for _, n, _ in entries)
        row_p_sum = sum(p for _, _, p in entries)
        if row_n_sum <= 0 or not (98.0 <= row_p_sum <= 102.0):
            continue
        matches_row_pct = all(abs(p - (100.0 * n / row_n_sum)) <= 1.5 for _, n, p in entries)
        # Only classify as row-percentage if row_n_sum differs from at least one column header N
        # (so equal-N RCT binary splits where n/N == n/row_sum are never falsely rejected).
        differs_from_col_n = any(c in col_denoms and row_n_sum != col_denoms[c] for c, _, _ in entries)
        if matches_row_pct and differs_from_col_n:
            return True
    return False


def _mine_rule2_n_pct(tbl: dict[str, object], tbl_idx: int) -> list[dict[str, object]]:
    """Rule 2: Explicit n (p%) vs innermost column header N off by > 1.5 percentage points."""
    findings: list[dict[str, object]] = []
    caption = str(tbl.get("caption") or "")
    footnotes = " ".join(str(f) for f in tbl.get("footnotes", []))
    if _MISSING_DATA_RE.search(caption) or _MISSING_DATA_RE.search(footnotes):
        return findings

    headers = tbl.get("headers", [])
    rows = tbl.get("rows", [])
    if not headers or not rows or is_row_percentage_table(headers, rows):
        return findings
    # Skip tables that explicitly annotate subset denominators (e.g. "193/209 (92.3)") or have "Not reported" rows.
    for row in rows:
        row_lbl = row[0].strip() if row else ""
        if _MISSING_DATA_RE.search(row_lbl) or any(_SUBSET_SLASH_CELL_RE.search(c) for c in row[1:]):
            return findings
    ncols = max([len(r) for r in headers + rows], default=0)

    for col_idx in range(1, ncols):
        col_hdr = join_col_header(headers, col_idx)
        inner_hdr = get_innermost_header_cell(headers, col_idx)
        if _MISSING_DATA_RE.search(col_hdr) or CONTINUOUS_CUE_RE.search(col_hdr):
            continue
        n_matches = COL_N_RE.findall(inner_hdr)
        if not n_matches:
            continue
        denom = int(n_matches[-1].replace(",", ""))
        if denom < 10:
            continue
        hdr_has_pct = bool(_PCT_CUE_RE.search(col_hdr))

        valid_count = 0
        col_mismatches: list[dict[str, object]] = []
        section_override = False
        # Track contiguous categorical sub-blocks to detect complete-case missingness (sum(p) ~ 100% at sum(n) < N).
        block_np: list[tuple[int, float]] = []

        def _is_complete_case_block(entries: list[tuple[int, float]], col_denom: int = denom) -> bool:
            if len(entries) < 2:
                return False
            sub_n = sum(n for n, _ in entries)
            sub_p = sum(p for _, p in entries)
            if sub_n <= 0 or sub_n >= col_denom or not (98.0 <= sub_p <= 102.0):
                return False
            return all(abs(p - (100.0 * n / sub_n)) <= 1.5 for n, p in entries)

        pending_mismatches: list[dict[str, object]] = []
        has_complete_case_block = False
        for row in rows:
            label = row[0].strip() if row else ""
            cell = row[col_idx].strip() if col_idx < len(row) else ""
            is_section_row = all((row[c].strip() if c < len(row) else "") in _EMPTY_SECTION_CELLS for c in range(1, ncols))
            if is_section_row:
                if _is_complete_case_block(block_np):
                    has_complete_case_block = True
                    break
                block_np = []
                section_override = bool(_SECTION_OVERRIDE_RE.search(label))
                continue
            if section_override:
                continue
            if _MISSING_DATA_RE.search(label) or CONTINUOUS_CUE_RE.search(label) or COL_N_RE.search(label):
                if _is_complete_case_block(block_np):
                    has_complete_case_block = True
                    break
                block_np = []
                continue
            m_cell = N_PCT_CELL_RE.match(cell)
            if m_cell is None:
                if _is_complete_case_block(block_np):
                    has_complete_case_block = True
                    break
                block_np = []
                continue
            if "%" not in cell and not hdr_has_pct and not _PCT_CUE_RE.search(label):
                continue
            n_val = int(m_cell.group(2).replace(",", ""))
            p_rep = float(m_cell.group(4))
            if n_val > denom or p_rep > 100.0:
                continue
            block_np.append((n_val, p_rep))
            p_expected = 100.0 * n_val / denom
            diff = abs(p_rep - p_expected)
            if diff <= 1.5:
                if not (n_val == 0 and p_rep == 0.0):
                    valid_count += 1
            else:
                pending_mismatches.append(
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

        if has_complete_case_block or _is_complete_case_block(block_np):
            continue
        col_mismatches = pending_mismatches
        total_cells = valid_count + len(col_mismatches)
        if col_mismatches and valid_count >= 3 and len(col_mismatches) <= max(1, int(0.20 * total_cells)):
            findings.extend(col_mismatches)
    return findings


def compute_stat_p_interval(test_type: str, stat_str: str, df_vals: tuple[float, ...]) -> tuple[float, float, float] | None:
    """Compute (p_min, p_max, exact_two_tailed_p) using scipy.stats and half-ULP stat bounds."""
    stat_val = float(stat_str.replace("−", "-"))
    if any(d <= 0 for d in df_vals):
        return None
    dp = count_decimal_places(stat_str)
    half_ulp = 0.5 * (10.0 ** (-dp))
    lo, hi = stat_val - half_ulp, stat_val + half_ulp

    p_candidates: list[float] = []
    if test_type == "t" and len(df_vals) == 1:
        df = df_vals[0]
        exact_p = float(min(1.0, 2.0 * stats.t.sf(abs(stat_val), df)))
        for s in (abs(lo), abs(hi), 0.0 if lo <= 0 <= hi else abs(stat_val)):
            sf = float(stats.t.sf(s, df))
            p_candidates.extend([sf, min(1.0, 2.0 * sf)])
    elif test_type == "F" and len(df_vals) == 2:
        df1, df2 = df_vals
        exact_p = float(stats.f.sf(max(0.0, stat_val), df1, df2))
        for s in (max(0.0, lo), max(0.0, hi)):
            p_candidates.append(float(stats.f.sf(s, df1, df2)))
    elif test_type == "chi2" and len(df_vals) == 1:
        df = df_vals[0]
        exact_p = float(stats.chi2.sf(max(0.0, stat_val), df))
        for s in (max(0.0, lo), max(0.0, hi)):
            p_candidates.append(float(stats.chi2.sf(s, df)))
    elif test_type == "z" and not df_vals:
        exact_p = float(min(1.0, 2.0 * stats.norm.sf(abs(stat_val))))
        for s in (abs(lo), abs(hi), 0.0 if lo <= 0 <= hi else abs(stat_val)):
            sf = float(stats.norm.sf(s))
            p_candidates.extend([sf, min(1.0, 2.0 * sf)])
    elif test_type == "r" and len(df_vals) == 1 and df_vals[0] >= 1 and abs(stat_val) <= 1.0:
        df = df_vals[0]
        r_cands = [max(-0.999999, min(0.999999, lo)), max(-0.999999, min(0.999999, hi))]
        if lo <= 0.0 <= hi:
            r_cands.append(0.0)
        r_clamped = max(-0.999999, min(0.999999, stat_val))
        exact_p = float(min(1.0, 2.0 * stats.t.sf(abs(r_clamped) * math.sqrt(df / max(1e-12, 1.0 - r_clamped * r_clamped)), df)))
        for r_val in r_cands:
            sf = float(stats.t.sf(abs(r_val) * math.sqrt(df / max(1e-12, 1.0 - r_val * r_val)), df))
            p_candidates.extend([sf, min(1.0, 2.0 * sf)])
    else:
        return None

    if not math.isfinite(exact_p) or not all(math.isfinite(x) for x in p_candidates):
        return None
    return min(p_candidates), max(p_candidates), exact_p


def check_p_contradiction(p_interval: tuple[float, float], op: str, p_rep_str: str) -> tuple[bool, float]:
    """Return (reported p contradicts the half-ULP p interval by > 0.01, nearest interval endpoint)."""
    p_min, p_max = p_interval
    p_rep = float(p_rep_str)
    half_ulp_p = 0.5 * (10.0 ** (-count_decimal_places(p_rep_str)))
    rep_lo, rep_hi = max(0.0, p_rep - half_ulp_p), min(1.0, p_rep + half_ulp_p)

    if op == "=":
        disjoint = p_max < rep_lo or p_min > rep_hi
        gap = min(abs(p_max - p_rep), abs(p_min - p_rep))
        return (disjoint and gap > 0.01), (p_max if p_max < p_rep else p_min)
    if op in ("<", "≤"):
        return (p_min > p_rep + 0.01), p_min
    if op in (">", "≥"):
        return (p_max < p_rep - 0.01), p_max
    return False, p_min


def _mine_rule3_statcheck(text: str) -> list[dict[str, object]]:
    """Rule 3: statcheck-style (test_type, df, stat, p) contradictions with rounding intervals."""
    findings: list[dict[str, object]] = []
    if not text:
        return findings

    has_posthoc = bool(POSTHOC_RE.search(text))
    has_exact = bool(EXACT_PERM_RE.search(text))
    for test_type, pattern in STAT_PATTERNS:
        for match in pattern.finditer(text):
            gd = match.groupdict()
            if test_type == "t" and has_posthoc:
                continue
            df_vals = tuple(float(gd[k]) for k in ("df1", "df2") if gd.get(k) is not None)
            res = compute_stat_p_interval(test_type, gd["stat"], df_vals)
            if res is None:
                continue
            p_min, p_max, exact_p = res
            is_bad, _ = check_p_contradiction((p_min, p_max), gd["op"], gd["pval"])
            if not is_bad:
                continue
            if test_type == "z" and has_exact and abs(float(gd["pval"]) - exact_p) <= 0.05:
                continue
            finding: dict[str, object] = {
                "rule": "RULE_3_STATCHECK",
                "table_index": None,
                "error_type": "STAT_CONSISTENCY",
                "claim_text": match.group(0),
                "reported_value": float(gd["pval"]),
                "computed_value": round(exact_p, 6),
                "tolerance": 0.01,
                "evidence": f"{match.group(0)} yields p in [{p_min:.6f}, {p_max:.6f}] (exact {exact_p:.6f})",
            }
            if test_type in ("t", "z", "r"):
                finding["alt_computed_values"] = [round(exact_p / 2.0, 6)]
            findings.append(finding)
    return findings


def mine_pmc_record(record: dict[str, object]) -> list[dict[str, object]]:
    """Run all 3 zero-ambiguity organic error rules on one parsed PMC record."""
    findings: list[dict[str, object]] = []
    for idx, tbl in enumerate(record.get("tables", [])):
        findings.extend(_mine_rule1_total_sums(tbl, idx))
        findings.extend(_mine_rule2_n_pct(tbl, idx))
    findings.extend(_mine_rule3_statcheck(str(record.get("results_prose") or "")))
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

            gt_findings = []
            for f in findings:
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
            candidate = {
                "doc_id": rec["doc_id"],
                "source": "pmc_oa",
                "origin": "organic_candidate",
                "split": rec["split"],
                "pmcid": rec["pmcid"],
                "pmid": rec["pmid"],
                "journal_issn": rec["journal_issn"],
                "journal_key": rec.get("journal_key", ""),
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
