"""Formatting-invariant numeric perturbator and labeled audit dataset builder."""

import argparse
import copy
import json
import logging
import random
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from scripts.competition.numeric_parsing import (
    COL_N_RE,
    N_PCT_CELL_RE,
    PER_SHARE_ROW_RE,
    TOTAL_LABEL_RE,
    audit_sec_statement_totals,
    check_column_sum_ulp,
    count_decimal_places,
    extract_nontrivial_numbers,
    parse_financial_number,
)
from scripts.competition.pmc_organic_miner import (
    CONTINUOUS_CUE_RE,
    EXACT_PERM_RE,
    POSTHOC_RE,
    STAT_PATTERNS,
    check_p_contradiction,
    compute_stat_p_interval,
    is_row_percentage_table,
    mine_pmc_record,
)
from scripts.competition.prompt_wrappers import WRAPPERS, render_document
from scripts.competition.table_grid import get_innermost_header_cell, join_col_header

logger = logging.getLogger(__name__)

ROUNDING_NOTE = "Amounts may not sum exactly due to rounding."


def format_like_original(orig: str, new_val: Decimal) -> str:
    """Format new_val matching the original cell's currency, commas, parens, dp, and %."""
    stripped = orig.strip()
    has_pct = stripped.endswith("%")
    has_parens = "(" in stripped and ")" in stripped
    currency_match = re.match(r"^([\$€£¥]\s*)", stripped)
    currency_prefix = currency_match.group(1) if currency_match else ""
    if not currency_prefix and "(" in stripped:
        inner_curr = re.search(r"\(\s*([\$€£¥]\s*)", stripped)
        if inner_curr:
            currency_prefix = inner_curr.group(1)

    parsed = parse_financial_number(stripped)
    dp = parsed[1] if parsed is not None else 0
    quant = Decimal(10) ** (-dp) if dp > 0 else Decimal("1")
    mag = abs(new_val).quantize(quant, rounding=ROUND_HALF_UP)

    if dp > 0:
        int_part, frac_part = f"{mag:.{dp}f}".split(".", 1)
    else:
        int_part, frac_part = f"{int(mag)}", ""
    if "," in stripped:
        int_part = f"{int(int_part):,}"
    num_str = f"{int_part}.{frac_part}" if frac_part else int_part

    if new_val < 0:
        formatted = f"{currency_prefix}({num_str})" if (has_parens and currency_prefix) else (
            f"({num_str})" if has_parens else f"-{currency_prefix}{num_str}"
        )
    else:
        formatted = f"{currency_prefix}{num_str}"
    return f"{formatted}%" if has_pct else formatted


def _transpose_or_offset_decimal(val: Decimal, dp: int, rng: random.Random) -> Decimal:
    """Apply an unmistakable (>2 ULP) numeric perturbation preserving magnitude scale."""
    ulp = Decimal(10) ** (-dp) if dp > 0 else Decimal("1")
    sign = -1 if val < 0 else 1
    abs_val = abs(val)
    chars = list(f"{abs_val:.{dp}f}" if dp > 0 else str(int(abs_val)))
    digit_indices = [i for i, ch in enumerate(chars) if ch.isdigit()]
    if len(digit_indices) >= 3:
        for i, j in ((digit_indices[0], digit_indices[1]), (digit_indices[1], digit_indices[2])):
            if chars[i] != chars[j] and not (i == digit_indices[0] and chars[j] == "0"):
                cand = chars[:]
                cand[i], cand[j] = cand[j], cand[i]
                cand_val = Decimal("".join(cand)) * sign
                if abs(cand_val - val) >= max(3 * ulp, Decimal("0.03") * abs_val):
                    return cand_val

    delta = max(5 * ulp, (abs_val * Decimal(rng.choice(["0.08", "0.12", "0.15", "0.20"]))).quantize(ulp))
    direction = 1 if (rng.random() < 0.5 or abs_val - delta <= 0) else -1
    return (abs_val + direction * delta) * sign


def _sec_unit_note(label: str, col_hdr: str, cell: str, scale: str, rng: random.Random | None = None) -> str:
    variants = (
        f"In the accompanying summary note ({scale}), {label} for {col_hdr} is cited as {cell} ({scale}).",
        f"Financial Statement Footnote ({scale}): {label} for {col_hdr} totaled {cell} ({scale}).",
        f"Per management's supplemental disclosure ({scale}), {label} in {col_hdr} stood at {cell} ({scale}).",
        f"Note to Consolidated Statements ({scale}): {label} ({col_hdr}) is reported as {cell} ({scale}).",
        f"Supplemental Highlights ({scale}): {label} for {col_hdr} was {cell} ({scale}).",
    )
    return rng.choice(variants) if rng is not None else variants[0]


def _sec_mdna_note(
    label: str,
    raw_from: str,
    hdr_from: str,
    raw_to: str,
    hdr_to: str,
    pct: float,
    rng: random.Random | None = None,
) -> str:
    variants = (
        f"Management Discussion: {label} changed from {raw_from} ({hdr_from}) to {raw_to} ({hdr_to}), representing a {pct:+.1f}% change.",
        f"MD&A Commentary: {label} moved from {raw_from} in {hdr_from} to {raw_to} in {hdr_to}, a {pct:+.1f}% shift.",
        f"Operating Review: Between {hdr_from} and {hdr_to}, {label} shifted from {raw_from} to {raw_to} ({pct:+.1f}%).",
        f"Period-over-Period Analysis: {label} went from {raw_from} ({hdr_from}) to {raw_to} ({hdr_to}), or {pct:+.1f}%.",
        f"Results Overview: {label} was {raw_to} in {hdr_to} compared with {raw_from} in {hdr_from}, reflecting a {pct:+.1f}% change.",
    )
    return rng.choice(variants) if rng is not None else variants[0]


def _sec_xref_note(
    label: str, col_hdr: str, cell: str, unit_scale: str, rng: random.Random | None = None
) -> str:
    scale_note = f" (amounts {unit_scale})" if unit_scale and unit_scale != "unspecified" else ""
    variants = (
        f"Segment Summary Cross-Reference: {label} for {col_hdr} was reported as {cell}{scale_note}.",
        f"Consolidated Narrative Tie-Out: {label} for {col_hdr} amounted to {cell}{scale_note}.",
        f"Supplemental Schedule Excerpt: {label} in {col_hdr} was disclosed as {cell}{scale_note}.",
        f"Executive Summary Reference: {label} ({col_hdr}) is stated as {cell}{scale_note}.",
        f"Business Overview Note: {label} for {col_hdr} stood at {cell}{scale_note}.",
    )
    return rng.choice(variants) if rng is not None else variants[0]


def _sec_unit_row(rows: list[list[str]], rng: random.Random) -> tuple[int, Decimal] | None:
    """Random non-per-share row whose first data cell is >= 50 in magnitude."""
    cands: list[tuple[int, Decimal]] = []
    for r_idx, row in enumerate(rows):
        label = row[0].strip()
        if not label or PER_SHARE_ROW_RE.search(label):
            continue
        parsed = parse_financial_number(row[1]) if len(row) > 1 else None
        if parsed is not None and abs(parsed[0]) >= 50:
            cands.append((r_idx, parsed[0]))
    return rng.choice(cands) if cands else None


def _sec_pct_candidates(rows: list[list[str]]) -> list[tuple[int, Decimal, Decimal, str, str]]:
    if not rows or len(rows[0]) < 3:
        return []
    cands = []
    for r_idx, row in enumerate(rows):
        label = row[0].strip()
        if not label or PER_SHARE_ROW_RE.search(label):
            continue
        p1, p2 = parse_financial_number(row[1]), parse_financial_number(row[2])
        if p1 is not None and p2 is not None and p2[0] >= 20 and p1[0] > 0 and p1[0] != p2[0]:
            cands.append((r_idx, p1[0], p2[0], row[1].strip(), row[2].strip()))
    return cands


def _sec_xref_candidates(rows: list[list[str]]) -> list[tuple[int, int, Decimal, int, str]]:
    cands: list[tuple[int, int, Decimal, int, str]] = []
    for r_idx, row in enumerate(rows):
        label = row[0].strip()
        if not label or PER_SHARE_ROW_RE.search(label):
            continue
        for col_idx in range(1, len(row)):
            parsed = parse_financial_number(row[col_idx])
            if parsed is not None and abs(parsed[0]) >= 25:
                cands.append((r_idx, col_idx, parsed[0], parsed[1], row[col_idx].strip()))
    return cands


def _sole_failed_total(rows: list[list[str]], r_idx: int, col_idx: int) -> bool:
    """Whether (r_idx, col_idx) is the only Total that fails reconciliation, i.e. no other total consumes it."""
    failed = audit_sec_statement_totals(rows)["failed_checks"]
    return [(f["row"], f["col"]) for f in failed] == [(r_idx, col_idx)]


def _perturb_sec_arithmetic_sum(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb a verified SEC Total cell by > 2 ULP where it is the only total the change breaks."""
    rows = rec.get("rows", [])
    if not rows:
        return None
    blocks = [b for b in audit_sec_statement_totals(rows)["verified_blocks"] if abs(b["total_val"]) >= 10]
    rng.shuffle(blocks)
    for blk in blocks:
        mut = copy.deepcopy(rec)
        r_idx, col_idx = blk["total_row"], blk["col_idx"]
        orig_cell = mut["rows"][r_idx][col_idx]
        quant = Decimal(10) ** (-blk["total_dp"]) if blk["total_dp"] > 0 else Decimal("1")
        new_val = _transpose_or_offset_decimal(blk["total_val"], blk["total_dp"], rng)
        min_gap = max(blk["slack"] + quant, Decimal("0.025") * abs(blk["computed_sum"]))
        if abs(new_val - blk["computed_sum"]) <= min_gap:
            shift = min_gap + max(5 * quant, Decimal("10"))
            new_val = blk["computed_sum"] + (shift if new_val >= blk["computed_sum"] else -shift)
        new_val = new_val.quantize(quant, rounding=ROUND_HALF_UP)
        new_cell = format_like_original(orig_cell, new_val)
        mut["rows"][r_idx][col_idx] = new_cell
        # A subtotal consumed by a later total would break that total too and leave the ground truth incomplete.
        if not _sole_failed_total(mut["rows"], r_idx, col_idx):
            continue
        col_hdr = join_col_header(mut["headers"], col_idx) or f"Col {col_idx + 1}"
        label = mut["rows"][r_idx][0].strip()
        return mut, "", [
            {
                "error_type": "ARITHMETIC_SUM",
                "claim_text": f"{label} ({col_hdr}): {new_cell}",
                "reported_value": float(new_val),
                "computed_value": float(blk["computed_sum"]),
                "tolerance": float(blk["slack"]),
            }
        ]
    return None


def _perturb_sec_sign_flip(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Flip a verified negative parenthetical addend's sign where its block total is the only total it breaks."""
    rows = rec.get("rows", [])
    if not rows:
        return None
    headers = rec["headers"]

    sign_candidates: list[tuple[int, int, int, Decimal, Decimal, Decimal, Decimal]] = []
    for blk in audit_sec_statement_totals(rows)["verified_blocks"]:
        ulp = Decimal(10) ** (-blk["total_dp"]) if blk["total_dp"] > 0 else Decimal("1")
        min_diff = max(blk["slack"] + ulp, Decimal("0.025") * abs(blk["total_val"]))
        for item_r, item_val, _, item_raw in blk["addends"]:
            if item_val < 0 and "(" in item_raw and abs(item_val) >= 5:
                new_sum = blk["computed_sum"] - (2 * item_val)
                if abs(new_sum - blk["total_val"]) > min_diff:
                    sign_candidates.append(
                        (item_r, blk["col_idx"], blk["total_row"], item_val, blk["total_val"], new_sum, blk["slack"])
                    )

    rng.shuffle(sign_candidates)
    for item_r, col_idx, tot_r, item_val, rep_tot, new_sum, slack in sign_candidates:
        mut = copy.deepcopy(rec)
        flipped_cell = format_like_original(mut["rows"][item_r][col_idx], -item_val)
        mut["rows"][item_r][col_idx] = flipped_cell
        if not _sole_failed_total(mut["rows"], tot_r, col_idx):
            continue
        col_hdr = join_col_header(headers, col_idx) or f"Col {col_idx + 1}"
        tot_label = mut["rows"][tot_r][0].strip()
        return mut, "", [
            {
                "error_type": "UNIT_OR_SIGN",
                "claim_text": f"{mut['rows'][item_r][0].strip()} ({col_hdr}) = {flipped_cell} vs {tot_label} = {mut['rows'][tot_r][col_idx].strip()}",
                "reported_value": float(rep_tot),
                "computed_value": float(new_sum),
                "tolerance": float(slack),
                # Item-level reading of the same error: the line shows +|v| where the total implies -|v|.
                "alt_value_pairs": [[float(-item_val), float(item_val)]],
            }
        ]
    return None


def _perturb_sec_unit_scale(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Inject a summary note citing a table value under the wrong unit scale (thousands vs millions)."""
    rows = rec.get("rows", [])
    headers = rec.get("headers", [])
    unit_scale = str(rec.get("unit_scale") or "")
    if not rows or unit_scale not in ("in millions", "in thousands"):
        return None
    unit_row = _sec_unit_row(rows, rng)
    if unit_row is None:
        return None
    r_idx, val = unit_row
    wrong_scale = "in thousands" if unit_scale == "in millions" else "in millions"
    col_hdr = join_col_header(headers, 1) or "Col 2"
    true_dollars = val * (Decimal("1000000") if unit_scale == "in millions" else Decimal("1000"))
    claimed_dollars = val * (Decimal("1000") if wrong_scale == "in thousands" else Decimal("1000000"))
    narrative = _sec_unit_note(rows[r_idx][0].strip(), col_hdr, rows[r_idx][1].strip(), wrong_scale, rng)
    return copy.deepcopy(rec), narrative, [
        {
            "error_type": "UNIT_OR_SIGN",
            "claim_text": narrative,
            "reported_value": float(claimed_dollars),
            "computed_value": float(true_dollars),
            "tolerance": float(abs(true_dollars) * Decimal("0.01")),
        }
    ]


def _perturb_sec_percentage(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Inject a false YoY percentage change sentence comparing two columns."""
    rows = rec.get("rows", [])
    cands = _sec_pct_candidates(rows)
    if not cands:
        return None
    headers = rec["headers"]
    r_idx, v1, v2, raw1, raw2 = rng.choice(cands)
    dp1 = (parse_financial_number(raw1) or (v1, 0))[1]
    dp2 = (parse_financial_number(raw2) or (v2, 0))[1]
    half1 = Decimal("0.5") * (Decimal(10) ** (-dp1))
    half2 = Decimal("0.5") * (Decimal(10) ** (-dp2))
    true_pct = float(((v1 - v2) / abs(v2)) * Decimal("100"))
    pct_lo = float((((v1 - half1) - (v2 + half2)) / (v2 + half2)) * Decimal("100"))
    pct_hi = float((((v1 + half1) - (v2 - half2)) / (v2 - half2)) * Decimal("100"))
    half_ulp_span = max(abs(true_pct - pct_lo), abs(pct_hi - true_pct))
    min_shift = max(half_ulp_span + 3.0, 0.03 * abs(true_pct), 8.0)
    shift = round(min_shift * rng.choice([1.2, 1.5, 1.8]), 1)
    bad_pct = round(true_pct + rng.choice([-1, 1]) * shift, 1)
    h1 = join_col_header(headers, 1) or "Col 2"
    h2 = join_col_header(headers, 2) or "Col 3"
    narrative = _sec_mdna_note(rows[r_idx][0].strip(), raw2, h2, raw1, h1, bad_pct, rng)
    return copy.deepcopy(rec), narrative, [
        {
            "error_type": "PERCENTAGE_OR_RATIO",
            "claim_text": narrative,
            "reported_value": bad_pct,
            "computed_value": round(true_pct, 2),
            "tolerance": 0.2,
        }
    ]


def _perturb_sec_cross_table(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Inject a cross-narrative quote mismatch against a real table number."""
    rows = rec.get("rows", [])
    cands = _sec_xref_candidates(rows)
    if not cands:
        return None
    r_idx, col_idx, true_val, dp, orig_cell = rng.choice(cands)
    bad_val = _transpose_or_offset_decimal(true_val, dp, rng)
    bad_cell = format_like_original(orig_cell, bad_val)
    h_col = join_col_header(rec["headers"], col_idx) or f"Col {col_idx + 1}"
    narrative = _sec_xref_note(rows[r_idx][0].strip(), h_col, bad_cell, str(rec.get("unit_scale") or "").strip(), rng)
    return copy.deepcopy(rec), narrative, [
        {
            "error_type": "CROSS_TABLE",
            "claim_text": narrative,
            "reported_value": float(bad_val),
            "computed_value": float(true_val),
            "tolerance": 0.1,
        }
    ]


def _true_sec_narrative(rec: dict[str, object], kind: str, rng: random.Random) -> str | None:
    """Render a SEC narrative template with the table's true values, so narrative presence carries no label."""
    rows = rec.get("rows", [])
    headers = rec.get("headers", [])
    if not rows:
        return None
    if kind == "summary_note":
        unit_scale = str(rec.get("unit_scale") or "")
        unit_row = _sec_unit_row(rows, rng) if unit_scale in ("in millions", "in thousands") else None
        if unit_row is None:
            return None
        r_idx, _ = unit_row
        return _sec_unit_note(
            rows[r_idx][0].strip(), join_col_header(headers, 1) or "Col 2", rows[r_idx][1].strip(), unit_scale, rng
        )
    if kind == "mdna":
        cands = _sec_pct_candidates(rows)
        if not cands:
            return None
        r_idx, v1, v2, raw1, raw2 = rng.choice(cands)
        true_pct = round(float(((v1 - v2) / abs(v2)) * Decimal("100")), 1)
        return _sec_mdna_note(
            rows[r_idx][0].strip(),
            raw2,
            join_col_header(headers, 2) or "Col 3",
            raw1,
            join_col_header(headers, 1) or "Col 2",
            true_pct,
            rng,
        )
    cands = _sec_xref_candidates(rows)
    if not cands:
        return None
    r_idx, col_idx, _, _, orig_cell = rng.choice(cands)
    h_col = join_col_header(headers, col_idx) or f"Col {col_idx + 1}"
    return _sec_xref_note(rows[r_idx][0].strip(), h_col, orig_cell, str(rec.get("unit_scale") or "").strip(), rng)


def _only_intended_findings(mut_rec: dict[str, object], intended_claim: str) -> bool:
    """Whether the organic-error rules find nothing in the mutated PMC record beyond the intended cell, so a
    changed Total or n (p%) cell does not silently break a row-total column or a sibling check."""
    return all(f["claim_text"] == intended_claim for f in mine_pmc_record(mut_rec))


def _perturb_pmc_arithmetic_sum(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb an exact integer Total row sum in a PMC clinical table by >= 4."""
    cands: list[tuple[int, int, int, int, int]] = []
    for t_idx, tbl in enumerate(rec.get("tables", [])):
        rows = tbl.get("rows", [])
        if len(rows) < 4:
            continue
        for c_idx in range(1, len(rows[0])):
            block: list[int] = []
            for r_idx, row in enumerate(rows):
                label = row[0].strip()
                cell = row[c_idx].strip() if c_idx < len(row) else ""
                if all(not c.strip() for c in row[1:]) or not re.fullmatch(r"\d{1,3}(?:,\d{3})*|\d+", cell):
                    block = []
                    continue
                val = int(cell.replace(",", ""))
                if TOTAL_LABEL_RE.match(label):
                    if len(block) >= 2 and sum(block) == val and val >= 10:
                        cands.append((t_idx, r_idx, c_idx, val, sum(block)))
                    block = []
                else:
                    block.append(val)

    rng.shuffle(cands)
    for t_idx, r_idx, c_idx, true_val, comp_sum in cands:
        mut = copy.deepcopy(rec)
        tbl = mut["tables"][t_idx]
        min_delta = max(4, round(0.03 * true_val))
        step = rng.choice([min_delta, min_delta + 3, min_delta + 7])
        delta = rng.choice([-step, step])
        if true_val + delta <= 0:
            delta = step
        bad_val = Decimal(true_val + delta)
        bad_cell = format_like_original(tbl["rows"][r_idx][c_idx], bad_val)
        tbl["rows"][r_idx][c_idx] = bad_cell
        col_hdr = join_col_header(tbl["headers"], c_idx) or f"Col {c_idx + 1}"
        claim = f"{tbl['rows'][r_idx][0].strip()} ({col_hdr}): {bad_cell}"
        if not _only_intended_findings(mut, claim):
            continue
        return mut, "", [
            {
                "error_type": "ARITHMETIC_SUM",
                "claim_text": claim,
                "reported_value": float(bad_val),
                "computed_value": float(comp_sum),
                "tolerance": 0.0,
            }
        ]
    return None


def _perturb_pmc_percentage(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb p in a verified n (p%) cell so reported percentage is off by >= 8 pp."""
    cands: list[tuple[int, int, int, float, float]] = []
    for t_idx, tbl in enumerate(rec.get("tables", [])):
        headers, rows = tbl.get("headers", []), tbl.get("rows", [])
        if not headers or not rows or is_row_percentage_table(headers, rows):
            continue
        for c_idx in range(1, len(rows[0])):
            col_hdr = join_col_header(headers, c_idx) or f"Col {c_idx + 1}"
            if CONTINUOUS_CUE_RE.search(col_hdr):
                continue
            n_matches = COL_N_RE.findall(get_innermost_header_cell(headers, c_idx))
            if not n_matches:
                continue
            denom = int(n_matches[-1].replace(",", ""))
            if denom < 15:
                continue
            for r_idx, row in enumerate(rows):
                if CONTINUOUS_CUE_RE.search(row[0]):
                    continue
                cell = row[c_idx].strip() if c_idx < len(row) else ""
                m_cell = N_PCT_CELL_RE.match(cell)
                if m_cell is None or ("%" not in cell and "%" not in col_hdr and "%" not in row[0]):
                    continue
                n_val, p_val = int(m_cell.group(2).replace(",", "")), float(m_cell.group(4))
                if n_val > denom or p_val > 100.0:
                    continue
                expected = 100.0 * n_val / denom
                if abs(p_val - expected) <= 1.0:
                    cands.append((t_idx, r_idx, c_idx, p_val, expected))

    rng.shuffle(cands)
    for t_idx, r_idx, c_idx, p_orig, expected in cands:
        mut = copy.deepcopy(rec)
        tbl = mut["tables"][t_idx]
        m_cell = N_PCT_CELL_RE.match(tbl["rows"][r_idx][c_idx])
        dp = count_decimal_places(m_cell.group(4))
        shift = rng.choice([8.4, 12.5, 16.0])
        bad_p = round(p_orig + shift if p_orig + shift <= 95.0 else max(1.0, p_orig - shift), dp)
        bad_p_str = f"{bad_p:.{dp}f}" if dp > 0 else str(int(bad_p))
        bad_cell = f"{m_cell.group(1)}{m_cell.group(2)}{m_cell.group(3)}{bad_p_str}{m_cell.group(5)}"
        tbl["rows"][r_idx][c_idx] = bad_cell
        col_hdr = join_col_header(tbl["headers"], c_idx) or f"Col {c_idx + 1}"
        claim = f"{tbl['rows'][r_idx][0].strip()} ({col_hdr}): {bad_cell.strip()}"
        if not _only_intended_findings(mut, claim):
            continue
        return mut, "", [
            {
                "error_type": "PERCENTAGE_OR_RATIO",
                "claim_text": claim,
                "reported_value": float(bad_p),
                "computed_value": round(expected, 4),
                "tolerance": 1.0,
            }
        ]
    return None


def _sample_inconsistent_p(p_min: float, p_max: float, p_true: float, rng: random.Random) -> str | None:
    """Sample a reported p string that clearly contradicts the half-ULP p interval in the opposite significance band."""
    for _ in range(32):
        bad = f"{rng.uniform(0.11, 0.89):.2f}" if p_true < 0.05 else f"{rng.uniform(0.0005, 0.0095):.{rng.choice([3, 4])}f}"
        if check_p_contradiction((p_min, p_max), "=", bad)[0]:
            return bad
    return None


def _perturb_pmc_stat_consistency(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb a verified-consistent (test, df, stat, p) report in results_prose."""
    prose = str(rec.get("results_prose") or "")
    if not prose:
        return None
    has_posthoc = bool(POSTHOC_RE.search(prose))
    has_exact = bool(EXACT_PERM_RE.search(prose))
    candidates: list[tuple[str, re.Match[str], float, float, float]] = []
    for test_type, pattern in STAT_PATTERNS:
        if test_type == "t" and has_posthoc:
            continue
        if test_type == "z" and has_exact:
            continue
        for match in pattern.finditer(prose):
            gd = match.groupdict()
            df_vals = tuple(float(gd[k]) for k in ("df1", "df2") if gd.get(k) is not None)
            res = compute_stat_p_interval(test_type, gd["stat"], df_vals)
            if res is None:
                continue
            p_min, p_max, p_true = res
            p_orig, op = float(gd["pval"]), gd["op"]
            if op == "=" and (p_max < p_orig - 0.02 or p_min > p_orig + 0.02):
                continue
            if op in ("<", "≤") and p_min >= p_orig:
                continue
            if op in (">", "≥") and p_max <= p_orig:
                continue
            candidates.append((test_type, match, p_min, p_max, p_true))

    rng.shuffle(candidates)
    for test_type, match, p_min, p_max, p_true in candidates:
        bad_p_str = _sample_inconsistent_p(p_min, p_max, p_true, rng)
        if bad_p_str is None:
            continue
        replacement = f"{match.group('prefix').rstrip()} = {bad_p_str}"
        mut = copy.deepcopy(rec)
        mut["results_prose"] = prose[: match.start()] + replacement + prose[match.end() :]
        finding: dict[str, object] = {
            "error_type": "STAT_CONSISTENCY",
            "claim_text": replacement,
            "reported_value": float(bad_p_str),
            "computed_value": round(p_true, 6),
            "tolerance": 0.01,
        }
        if test_type in ("t", "z", "r"):
            # Symmetric tests are also reported one-tailed; the consistency check accepts either tail.
            finding["alt_computed_values"] = [round(p_true / 2.0, 6)]
        return mut, "", [finding]
    return None


def _build_audit_item(
    doc_id: str,
    rec: dict[str, object],
    wrapper: str,
    origin: str,
    verdict: str,
    findings: list[dict[str, object]],
    narrative_addon: str = "",
) -> dict[str, object] | None:
    document_text = render_document(rec, wrapper=wrapper, narrative_addon=narrative_addon)
    nontrivial = extract_nontrivial_numbers(document_text)
    if len(nontrivial) < 4:
        return None
    est_tokens = max(1, len(document_text) // 4)
    if est_tokens > 8000:
        return None

    return {
        "id": doc_id,
        "source": rec["source"],
        "origin": origin,
        "split": rec["split"],
        "wrapper": wrapper,
        "document_text": document_text,
        "nontrivial_number_count": len(nontrivial),
        "est_tokens": est_tokens,
        "length_bucket": "long" if est_tokens > 3200 else "standard",
        "ground_truth": {"verdict": verdict, "findings": findings},
        "source_url": rec.get("source_url", ""),
        "metadata": {
            k: rec.get(k)
            for k in (
                "cik",
                "company_name",
                "filing_year",
                "pmcid",
                "pmid",
                "journal_issn",
                "journal_key",
                "journal_title",
                "pub_year",
                "has_ulp_rounding_trap",
                "has_reconciliation_trap",
                "has_itt_pp_trap",
            )
            if k in rec
        },
    }


def _build_sec_ulp_trap(rec: dict[str, object], rng: random.Random) -> dict[str, object] | None:
    """Create a genuine +-1 ULP rounding-cascade CLEAN trap on a verified SEC statement."""
    rows = rec.get("rows", [])
    if not rows:
        return None
    blocks = [
        b
        for b in audit_sec_statement_totals(rows)["verified_blocks"]
        if len(b["addends"]) >= 2 and b["total_val"] == b["computed_sum"] and abs(b["total_val"]) >= 10
    ]
    if not blocks:
        return None

    rng.shuffle(blocks)
    for blk in blocks:
        dp = blk["total_dp"]
        ulp = Decimal(10) ** (-dp) if dp > 0 else Decimal("1")
        for delta in (ulp, -ulp):
            new_val = blk["total_val"] + delta
            addend_pairs = [(v, adp) for _, v, adp, _ in blk["addends"]]
            res = check_column_sum_ulp(addend_pairs, (new_val, dp), extra_ulp_slack=0)
            if not res["is_benign_ulp_trap"]:
                continue
            mut = copy.deepcopy(rec)
            r_idx, c_idx = blk["total_row"], blk["col_idx"]
            mut["rows"][r_idx][c_idx] = format_like_original(mut["rows"][r_idx][c_idx], new_val)
            if not audit_sec_statement_totals(mut["rows"])["passed"]:
                continue
            footnotes = list(mut.get("footnotes", []))
            if not any("rounding" in str(fn).lower() for fn in footnotes):
                footnotes.append(ROUNDING_NOTE)
            mut["footnotes"] = footnotes
            mut["has_ulp_rounding_trap"] = True
            return mut
    return None


def _is_trap_doc(rec: dict[str, object]) -> bool:
    return bool(rec.get("has_ulp_rounding_trap") or rec.get("has_reconciliation_trap") or rec.get("has_itt_pp_trap"))


def _read_jsonl(path: Path | None) -> list[dict[str, object]]:
    if path is None or not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _split_identity_keys(records: list[dict[str, object]]) -> dict[str, set[str]]:
    """Entity keys that must never be shared between train and test: SEC CIK and company, PMC journal and PMID."""
    keys: dict[str, set[str]] = {
        "cik": set(),
        "company_name": set(),
        "journal_key": set(),
        "journal_issn": set(),
        "journal_title": set(),
        "pmcid": set(),
        "pmid": set(),
    }
    for rec in records:
        sources = [rec]
        for nested_key in ("record", "metadata"):
            nested = rec.get(nested_key)
            if isinstance(nested, dict):
                sources.append(nested)
        for src in sources:
            for field in keys:
                val = str(src.get(field) or "").strip().lower()
                if val:
                    keys[field].add(val)
    return keys


def require_disjoint_splits(records: list[dict[str, object]], holdout: list[dict[str, object]]) -> None:
    """Raise when this build's records share a CIK, company, journal or PMID with the other split's records."""
    mine, other = _split_identity_keys(records), _split_identity_keys(holdout)
    overlaps = {field: sorted(mine[field] & other[field])[:10] for field in mine if mine[field] & other[field]}
    if overlaps:
        raise ValueError(f"Train/test leakage: shared entity keys {overlaps}; rebuild the raw splits with disjoint keys.")


def _organic_origin(org: dict[str, object]) -> str:
    """Manually verified organic rows are labeled as such; automatic or unverified ones keep their own origin."""
    if org.get("verified_manual") is True:
        return "organic_verified_manual"
    return str(org.get("origin") or "organic_candidate")


def _has_rounding_note(rec: dict[str, object]) -> bool:
    return any("rounding" in str(fn).lower() for fn in rec.get("footnotes", []))


def _sec_has_totals(rec: dict[str, object]) -> bool:
    return bool(audit_sec_statement_totals(rec.get("rows", []))["verified_blocks"])


def build_audit_dataset(
    sec_jsonl: Path | None,
    pmc_jsonl: Path | None,
    organic_jsonl: Path | None,
    out_jsonl: Path,
    clean_ratio: float = 0.4,
    seed: int = 42,
    disjoint_from: list[Path] | None = None,
) -> dict[str, object]:
    """Build balanced CLEAN / ERROR_FOUND audit dataset across 4 prompt wrappers."""
    rng = random.Random(seed)
    sec_rows, pmc_rows, org_rows = _read_jsonl(sec_jsonl), _read_jsonl(pmc_jsonl), _read_jsonl(organic_jsonl)

    all_records = sec_rows + pmc_rows + [org["record"] for org in org_rows]
    splits = {str(r.get("split")) for r in all_records}
    if len(splits) > 1:
        raise ValueError(f"Inputs mix splits {sorted(splits)}; build train_val and test from separate files.")
    if disjoint_from:
        require_disjoint_splits(all_records, [r for path in disjoint_from for r in _read_jsonl(path)])

    organic_pmc_ids = {r["doc_id"] for r in org_rows}
    clean_pmc_pool = [r for r in pmc_rows if r["doc_id"] not in organic_pmc_ids and not mine_pmc_record(r)]
    all_raw = sec_rows + clean_pmc_pool

    # Split traps and ULP-eligible SEC statements across CLEAN and PERTURBED so both splits have rich traps.
    ulp_eligible_sec = [
        r for r in all_raw
        if r["source"] == "sec_edgar" and not _is_trap_doc(r) and _build_sec_ulp_trap(r, rng) is not None
    ]
    ulp_eligible_ids = {r["doc_id"] for r in ulp_eligible_sec}
    trap_docs = [r for r in all_raw if _is_trap_doc(r) and r["doc_id"] not in ulp_eligible_ids]
    std_docs = [r for r in all_raw if not _is_trap_doc(r) and r["doc_id"] not in ulp_eligible_ids]
    rng.shuffle(ulp_eligible_sec)
    rng.shuffle(trap_docs)
    rng.shuffle(std_docs)

    n_ulp_clean = max(1, min(len(ulp_eligible_sec), round(len(ulp_eligible_sec) * clean_ratio))) if ulp_eligible_sec else 0
    reserved_clean = (
        ulp_eligible_sec[:n_ulp_clean]
        + trap_docs[: len(trap_docs) // 2]
        + std_docs[: round(len(std_docs) * clean_ratio)]
    )
    rng.shuffle(reserved_clean)
    perturb_pool = (
        ulp_eligible_sec[n_ulp_clean:]
        + trap_docs[len(trap_docs) // 2 :]
        + std_docs[round(len(std_docs) * clean_ratio) :]
    )
    rng.shuffle(perturb_pool)

    wrapper_idx = 0

    def _next_wrapper() -> str:
        nonlocal wrapper_idx
        w = WRAPPERS[wrapper_idx % len(WRAPPERS)]
        wrapper_idx += 1
        return w

    # Each entry keeps (item, record, narrative) so SEC items can be re-rendered with the balancing footnote.
    error_entries: list[tuple[dict[str, object], dict[str, object], str]] = []
    for org in org_rows:
        org_findings = list((org.get("ground_truth") or {}).get("findings") or [])
        if not org_findings:
            raise ValueError(f"Organic record {org.get('doc_id')!r} has ERROR_FOUND verdict with empty findings.")
        item = _build_audit_item(
            doc_id=f"{org['doc_id']}__organic",
            rec=org["record"],
            wrapper=_next_wrapper(),
            origin=_organic_origin(org),
            verdict="ERROR_FOUND",
            findings=org_findings,
        )
        if item is not None:
            error_entries.append((item, org["record"], ""))

    # Alternate table-first and narrative-first for SEC so statements WITH Total rows also get narrative errors,
    # eliminating conditional (has_total, has_narrative) label leakage.
    sec_table_mutators = (_perturb_sec_arithmetic_sum, _perturb_sec_sign_flip)
    sec_narrative_mutators = (_perturb_sec_unit_scale, _perturb_sec_percentage, _perturb_sec_cross_table)
    pmc_mutators = (_perturb_pmc_arithmetic_sum, _perturb_pmc_percentage, _perturb_pmc_stat_consistency)
    narrative_kind_of = {
        _perturb_sec_unit_scale: "summary_note",
        _perturb_sec_percentage: "mdna",
        _perturb_sec_cross_table: "segment_xref",
    }

    sec_error_kinds_by_tot: dict[bool, list[str | None]] = {True: [], False: []}
    unperturbed_survivors: list[dict[str, object]] = []
    for idx, rec in enumerate(perturb_pool):
        if rec["source"] == "sec_edgar":
            k, j = idx % 2, idx % 3
            tables_rot = sec_table_mutators[k:] + sec_table_mutators[:k]
            narr_rot = sec_narrative_mutators[j:] + sec_narrative_mutators[:j]
            rotated = (tables_rot + narr_rot) if (idx % 2 == 0) else (narr_rot + tables_rot)
        else:
            k = idx % len(pmc_mutators)
            rotated = pmc_mutators[k:] + pmc_mutators[:k]
        result = None
        used = None
        for mutator in rotated:
            result = mutator(rec, rng)
            if result is not None:
                used = mutator
                break
        if result is None:
            unperturbed_survivors.append(rec)
            continue
        mut_rec, narrative_addon, findings = result
        item = _build_audit_item(
            doc_id=f"{rec['doc_id']}__pert_{idx}",
            rec=mut_rec,
            wrapper=_next_wrapper(),
            origin="perturbed",
            verdict="ERROR_FOUND",
            findings=findings,
            narrative_addon=narrative_addon,
        )
        if item is None:
            continue
        error_entries.append((item, mut_rec, narrative_addon))
        if rec["source"] == "sec_edgar":
            sec_error_kinds_by_tot[_sec_has_totals(rec)].append(narrative_kind_of.get(used) if narrative_addon else None)

    # CLEAN SEC items draw narrative kinds stratified by has_totals so neither narrative nor (has_totals, narrative) leaks.
    for has_tot in (True, False):
        rng.shuffle(sec_error_kinds_by_tot[has_tot])
    clean_cycle_by_tot = {has_tot: (sec_error_kinds_by_tot[has_tot] or [None]) for has_tot in (True, False)}
    clean_seen_by_tot = {True: 0, False: 0}

    max_clean_allowed = max(1, round(len(error_entries) * clean_ratio / max(0.05, 1.0 - clean_ratio)))
    clean_pool = reserved_clean + unperturbed_survivors
    clean_entries: list[tuple[dict[str, object], dict[str, object], str]] = []
    for idx, rec in enumerate(clean_pool):
        if len(clean_entries) >= max_clean_allowed:
            break
        item_rec = rec
        origin = "clean_trap" if _is_trap_doc(rec) else "clean"
        if rec["doc_id"] in ulp_eligible_ids and not rec.get("has_ulp_rounding_trap"):
            ulp_rec = _build_sec_ulp_trap(rec, rng)
            if ulp_rec is not None:
                item_rec = ulp_rec
                origin = "clean_ulp_trap"
        narrative = ""
        if item_rec["source"] == "sec_edgar":
            has_tot = _sec_has_totals(item_rec)
            cycle = clean_cycle_by_tot[has_tot]
            kind = cycle[clean_seen_by_tot[has_tot] % len(cycle)]
            clean_seen_by_tot[has_tot] += 1
            if kind is not None:
                fallbacks = [kind] + [k for k in ("summary_note", "mdna", "segment_xref") if k != kind]
                narrative = next((n for k in fallbacks if (n := _true_sec_narrative(item_rec, k, rng))), "")
        item = _build_audit_item(
            doc_id=f"{item_rec['doc_id']}__clean_{idx}",
            rec=item_rec,
            wrapper=_next_wrapper(),
            origin=origin,
            verdict="CLEAN",
            findings=[],
            narrative_addon=narrative,
        )
        if item is not None:
            clean_entries.append((item, item_rec, narrative))

    # Balance SEC narrative presence separately within has_totals=True and has_totals=False strata.
    for has_tot in (True, False):
        stratum_kinds = sec_error_kinds_by_tot[has_tot]
        err_narr_rate = (sum(k is not None for k in stratum_kinds) / len(stratum_kinds)) if stratum_kinds else 0.0
        clean_sec_idx = [
            i for i, (_, rec, _) in enumerate(clean_entries)
            if rec["source"] == "sec_edgar" and _sec_has_totals(rec) == has_tot
        ]
        n_target = round(err_narr_rate * len(clean_sec_idx))
        with_narr = [i for i in clean_sec_idx if clean_entries[i][2]]
        without = [i for i in clean_sec_idx if not clean_entries[i][2]]
        rng.shuffle(with_narr)
        rng.shuffle(without)
        if len(with_narr) > n_target:
            changes = [(i, "") for i in with_narr[: len(with_narr) - n_target]]
        else:
            changes = []
            for i in without:
                if len(with_narr) + len(changes) >= n_target:
                    break
                kinds = ["summary_note", "mdna", "segment_xref"]
                rng.shuffle(kinds)
                narrative = next((n for k in kinds if (n := _true_sec_narrative(clean_entries[i][1], k, rng))), "")
                if narrative:
                    changes.append((i, narrative))
        for i, narrative in changes:
            item, rec, _ = clean_entries[i]
            rebuilt = _build_audit_item(
                doc_id=item["id"], rec=rec, wrapper=item["wrapper"], origin=item["origin"], verdict="CLEAN", findings=[],
                narrative_addon=narrative,
            )
            if rebuilt is not None:
                clean_entries[i] = (rebuilt, rec, narrative)

    # Balance ROUNDING_NOTE per has_totals stratum so neither ROUNDING_NOTE nor (has_totals, ROUNDING_NOTE) leaks.
    for has_tot in (True, False):
        clean_sec = [
            rec for _, rec, _ in clean_entries if rec["source"] == "sec_edgar" and _sec_has_totals(rec) == has_tot
        ]
        sec_error_idx = [
            i for i, (_, rec, _) in enumerate(error_entries)
            if rec["source"] == "sec_edgar" and _sec_has_totals(rec) == has_tot
        ]
        clean_note_rate = (sum(_has_rounding_note(r) for r in clean_sec) / len(clean_sec)) if clean_sec else 0.0
        n_note_target = round(clean_note_rate * len(sec_error_idx))
        n_note_have = sum(_has_rounding_note(error_entries[i][1]) for i in sec_error_idx)
        candidates = [i for i in sec_error_idx if not _has_rounding_note(error_entries[i][1])]
        rng.shuffle(candidates)
        candidates.sort(
            key=lambda i: not any(f["error_type"] == "ARITHMETIC_SUM" for f in error_entries[i][0]["ground_truth"]["findings"])
        )
        for i in candidates[: max(0, n_note_target - n_note_have)]:
            item, rec, narrative = error_entries[i]
            noted = copy.deepcopy(rec)
            noted["footnotes"] = list(noted.get("footnotes", [])) + [ROUNDING_NOTE]
            rebuilt = _build_audit_item(
                doc_id=item["id"],
                rec=noted,
                wrapper=item["wrapper"],
                origin=item["origin"],
                verdict="ERROR_FOUND",
                findings=item["ground_truth"]["findings"],
                narrative_addon=narrative,
            )
            if rebuilt is not None:
                error_entries[i] = (rebuilt, noted, narrative)

    items = [item for item, _, _ in error_entries] + [item for item, _, _ in clean_entries]
    rng.shuffle(items)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary: dict[str, object] = {
        "total": len(items),
        "clean": len(clean_entries),
        "error_found": len(error_entries),
        "by_origin": {},
        "by_error_type": {},
        "by_wrapper": {},
        "sec_label_balance": sec_label_balance(items),
    }
    for x in items:
        summary["by_origin"][x["origin"]] = summary["by_origin"].get(x["origin"], 0) + 1
        summary["by_wrapper"][x["wrapper"]] = summary["by_wrapper"].get(x["wrapper"], 0) + 1
        for f in x["ground_truth"]["findings"]:
            et = f["error_type"]
            summary["by_error_type"][et] = summary["by_error_type"].get(et, 0) + 1
    return summary


_NARRATIVE_MARKERS = (
    "In the accompanying summary note (",
    "Financial Statement Footnote (",
    "Per management's supplemental disclosure (",
    "Note to Consolidated Statements (",
    "Supplemental Highlights (",
    "Management Discussion:",
    "MD&A Commentary:",
    "Operating Review:",
    "Period-over-Period Analysis:",
    "Results Overview:",
    "Segment Summary Cross-Reference:",
    "Consolidated Narrative Tie-Out:",
    "Supplemental Schedule Excerpt:",
    "Executive Summary Reference:",
    "Business Overview Note:",
)


def sec_label_balance(items: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    """Per-label share of SEC items carrying a narrative template or the rounding footnote (label-tell check)."""
    out: dict[str, dict[str, float]] = {}
    for verdict in ("CLEAN", "ERROR_FOUND"):
        sub = [x for x in items if x["source"] == "sec_edgar" and x["ground_truth"]["verdict"] == verdict]
        n = max(1, len(sub))
        out[verdict] = {
            "count": len(sub),
            "narrative_rate": round(sum(any(m in x["document_text"] for m in _NARRATIVE_MARKERS) for x in sub) / n, 4),
            "rounding_note_rate": round(sum(ROUNDING_NOTE in x["document_text"] for x in sub) / n, 4),
        }
    return out


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building labeled audit datasets."""
    parser = argparse.ArgumentParser(description="Build labeled CLEAN/ERROR_FOUND audit JSONL across 4 wrappers.")
    parser.add_argument("--sec-jsonl", type=Path, default=None)
    parser.add_argument("--pmc-jsonl", type=Path, default=None)
    parser.add_argument("--organic-jsonl", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--clean-ratio", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--disjoint-from",
        type=Path,
        nargs="*",
        default=None,
        help="Raw JSONLs of the other split; the build fails on any shared CIK, company, journal or PMID.",
    )
    return parser.parse_args()


def main() -> None:
    """Run perturbator and audit dataset builder."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    summary = build_audit_dataset(
        sec_jsonl=args.sec_jsonl,
        pmc_jsonl=args.pmc_jsonl,
        organic_jsonl=args.organic_jsonl,
        out_jsonl=args.out_jsonl,
        clean_ratio=args.clean_ratio,
        seed=args.seed,
        disjoint_from=args.disjoint_from,
    )
    logger.info("Audit dataset built: %s", summary)


if __name__ == "__main__":
    main()
