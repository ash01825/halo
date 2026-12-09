"""Formatting-invariant numeric perturbator and labeled audit dataset builder."""

import argparse
import copy
from decimal import Decimal, ROUND_HALF_UP
import json
import logging
import math
from pathlib import Path
import random
import re

from scipy import stats

from scripts.competition.numeric_parsing import (
    check_column_sum_ulp,
    count_nontrivial_numbers,
    parse_financial_number,
)
from scripts.competition.pmc_organic_miner import mine_pmc_record
from scripts.competition.prompt_wrappers import WRAPPERS, render_document
from scripts.competition.table_grid import join_col_header

logger = logging.getLogger(__name__)

_TOTAL_LABEL_RE = re.compile(r"^total(?:\s+|$)", re.IGNORECASE)
_PER_SHARE_RE = re.compile(
    r"\b(?:per\s+share|eps|weighted[\s-]average|shares\s+outstanding|in\s+shares|ratio|margin|percent|%)\b",
    re.IGNORECASE,
)
_N_PCT_RE = re.compile(r"^(\s*)(\d{1,3}(?:,\d{3})*|\d+)(\s*\(\s*)(\d+(?:\.\d+)?)(\s*%?\s*\)\s*)$")
_COL_N_RE = re.compile(r"\b[Nn]\s*=\s*(\d{1,3}(?:,\d{3})*|\d+)\b")
_PMC_STAT_RE = re.compile(
    r"(?P<prefix>\b(?P<kind>t|F|chi2|χ2|z)\s*(?:\(\s*(?P<df>[^)]+)\s*\)\s*)?=\s*(?P<stat>[-−+]?\d+(?:\.\d+)?)\s*[,;]\s*p\s*)(?P<op>[<=>])\s*(?P<pval>0?\.\d+)\b",
    re.IGNORECASE,
)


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

    use_commas = "," in stripped
    if dp > 0:
        int_part, frac_part = f"{mag:.{dp}f}".split(".", 1)
    else:
        int_part, frac_part = f"{int(mag)}", ""
    if use_commas:
        int_part = f"{int(int_part):,}"
    num_str = f"{int_part}.{frac_part}" if frac_part else int_part

    if new_val < 0:
        if has_parens:
            formatted = f"{currency_prefix}({num_str})" if currency_prefix else f"({num_str})"
        else:
            formatted = f"-{currency_prefix}{num_str}"
    else:
        formatted = f"{currency_prefix}{num_str}"

    if has_pct:
        formatted = f"{formatted}%"
    return formatted


def _transpose_or_offset_decimal(val: Decimal, dp: int, rng: random.Random) -> Decimal:
    """Apply an unmistakable (>2 ULP) numeric perturbation preserving magnitude scale."""
    ulp = Decimal(10) ** (-dp) if dp > 0 else Decimal("1")
    # Try digit transposition on integer digits if distinct and large enough.
    sign = -1 if val < 0 else 1
    abs_val = abs(val)
    raw_digits = f"{abs_val:.{dp}f}" if dp > 0 else str(int(abs_val))
    chars = list(raw_digits)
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
    if delta < 3 * ulp:
        delta = 5 * ulp
    direction = 1 if rng.random() < 0.5 else -1
    if abs_val - delta <= 0:
        direction = 1
    return (abs_val + direction * delta) * sign


def _perturb_sec_arithmetic_sum(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb a verified SEC Total row cell by > 2 ULP."""
    mut = copy.deepcopy(rec)
    rows = mut["rows"]
    headers = mut["headers"]
    candidates: list[tuple[int, int, Decimal, int, Decimal]] = []

    for col_idx in range(1, len(rows[0])):
        block: list[tuple[Decimal, int]] = []
        for r_idx, row in enumerate(rows):
            label = row[0].strip()
            if all(not c.strip() for c in row[1:]):
                block = []
                continue
            parsed = parse_financial_number(row[col_idx])
            if parsed is None:
                continue
            if _PER_SHARE_RE.search(label):
                continue
            if _TOTAL_LABEL_RE.match(label):
                if len(block) >= 2:
                    ulp_res = check_column_sum_ulp(block, parsed, extra_ulp_slack=1)
                    if ulp_res["is_rounding_consistent"] and abs(parsed[0]) >= 10:
                        comp_sum = sum((v for v, _ in block), Decimal("0"))
                        candidates.append((r_idx, col_idx, comp_sum, parsed[1], Decimal(ulp_res["max_rounding_slack"])))
                block = []
            else:
                block.append(parsed)

    if not candidates:
        return None
    r_idx, col_idx, comp_sum, dp, slack = rng.choice(candidates)
    orig_cell = rows[r_idx][col_idx]
    orig_val = parse_financial_number(orig_cell)[0]
    new_val = _transpose_or_offset_decimal(orig_val, dp, rng)
    if abs(new_val - comp_sum) <= slack + (Decimal(10) ** (-dp)):
        new_val = comp_sum + max(slack * 3, Decimal("10"))
    new_cell = format_like_original(orig_cell, new_val)
    rows[r_idx][col_idx] = new_cell

    col_hdr = join_col_header(headers, col_idx) or f"Col {col_idx + 1}"
    label = rows[r_idx][0].strip()
    finding = {
        "error_type": "ARITHMETIC_SUM",
        "claim_text": f"{label} ({col_hdr}): {new_cell}",
        "reported_value": float(new_val),
        "computed_value": float(comp_sum),
        "tolerance": float(slack),
    }
    return mut, "", [finding]


def _perturb_sec_unit_or_sign(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Flip a verified negative/positive addend sign or inject a unit-scale contradiction."""
    mut = copy.deepcopy(rec)
    rows = mut["rows"]
    headers = mut["headers"]

    # Prefer flipping an actual negative parenthetical addend inside a verified Total block.
    sign_candidates: list[tuple[int, int, int, Decimal, Decimal, Decimal, Decimal]] = []
    for col_idx in range(1, len(rows[0])):
        block: list[tuple[int, Decimal, int, str]] = []
        for r_idx, row in enumerate(rows):
            label = row[0].strip()
            if all(not c.strip() for c in row[1:]):
                block = []
                continue
            parsed = parse_financial_number(row[col_idx])
            if parsed is None:
                continue
            if _PER_SHARE_RE.search(label):
                continue
            if _TOTAL_LABEL_RE.match(label):
                if len(block) >= 2:
                    ulp_res = check_column_sum_ulp([(v, dp) for _, v, dp, _ in block], parsed, extra_ulp_slack=1)
                    if ulp_res["is_rounding_consistent"]:
                        for item_r, item_val, _, item_raw in block:
                            if item_val < 0 and "(" in item_raw and abs(item_val) >= 5:
                                new_block_sum = sum((v for _, v, _, _ in block), Decimal("0")) - (2 * item_val)
                                slack_val = Decimal(ulp_res["max_rounding_slack"])
                                if abs(new_block_sum - parsed[0]) > slack_val:
                                    sign_candidates.append(
                                        (item_r, col_idx, r_idx, item_val, parsed[0], new_block_sum, slack_val)
                                    )
                block = []
            else:
                block.append((r_idx, parsed[0], parsed[1], row[col_idx]))

    if sign_candidates:
        item_r, col_idx, tot_r, item_val, rep_tot, new_sum, slack = rng.choice(sign_candidates)
        flipped_cell = format_like_original(rows[item_r][col_idx], -item_val)
        rows[item_r][col_idx] = flipped_cell
        col_hdr = join_col_header(headers, col_idx) or f"Col {col_idx + 1}"
        tot_label = rows[tot_r][0].strip()
        finding = {
            "error_type": "UNIT_OR_SIGN",
            "claim_text": f"{rows[item_r][0].strip()} ({col_hdr}) = {flipped_cell} vs {tot_label} = {rows[tot_r][col_idx].strip()}",
            "reported_value": float(rep_tot),
            "computed_value": float(new_sum),
            "tolerance": float(slack),
        }
        return mut, "", [finding]

    # Fallback: unit-scale mismatch between table unit_scale and narrative commentary.
    unit_scale = str(mut.get("unit_scale") or "")
    if unit_scale not in ("in millions", "in thousands"):
        return None
    wrong_scale = "in thousands" if unit_scale == "in millions" else "in millions"
    for r_idx, row in enumerate(rows):
        label = row[0].strip()
        if not label or _PER_SHARE_RE.search(label):
            continue
        parsed = parse_financial_number(row[1]) if len(row) > 1 else None
        if parsed is not None and abs(parsed[0]) >= 50:
            col_hdr = join_col_header(headers, 1) or "Col 2"
            val = parsed[0]
            true_dollars = val * (Decimal("1000000") if unit_scale == "in millions" else Decimal("1000"))
            claimed_dollars = val * (Decimal("1000") if wrong_scale == "in thousands" else Decimal("1000000"))
            narrative = (
                f"In the accompanying summary note ({wrong_scale}), {label} for {col_hdr} "
                f"is cited as {rows[r_idx][1].strip()} ({wrong_scale})."
            )
            finding = {
                "error_type": "UNIT_OR_SIGN",
                "claim_text": narrative,
                "reported_value": float(claimed_dollars),
                "computed_value": float(true_dollars),
                "tolerance": float(abs(true_dollars) * Decimal("0.01")),
            }
            return mut, narrative, [finding]
    return None


def _perturb_sec_percentage(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Inject a false YoY percentage change sentence comparing two columns."""
    mut = copy.deepcopy(rec)
    rows = mut["rows"]
    headers = mut["headers"]
    if len(rows[0]) < 3:
        return None

    cands: list[tuple[int, Decimal, Decimal, str, str]] = []
    for r_idx, row in enumerate(rows):
        label = row[0].strip()
        if not label or _PER_SHARE_RE.search(label):
            continue
        p1 = parse_financial_number(row[1])
        p2 = parse_financial_number(row[2])
        if p1 is None or p2 is None:
            continue
        v1, v2 = p1[0], p2[0]
        if v2 > 10 and v1 > 0 and v1 != v2:
            cands.append((r_idx, v1, v2, row[1].strip(), row[2].strip()))

    if not cands:
        return None
    r_idx, v1, v2, raw1, raw2 = rng.choice(cands)
    true_pct = float(((v1 - v2) / abs(v2)) * Decimal("100"))
    offset = rng.choice([-14.5, -9.8, 11.4, 17.6])
    bad_pct = round(true_pct + offset, 1)
    h1 = join_col_header(headers, 1) or "Col 2"
    h2 = join_col_header(headers, 2) or "Col 3"
    label = rows[r_idx][0].strip()
    narrative = (
        f"Management Discussion: {label} changed from {raw2} ({h2}) to {raw1} ({h1}), "
        f"representing a {bad_pct:+.1f}% change."
    )
    finding = {
        "error_type": "PERCENTAGE_OR_RATIO",
        "claim_text": narrative,
        "reported_value": bad_pct,
        "computed_value": round(true_pct, 2),
        "tolerance": 0.2,
    }
    return mut, narrative, [finding]


def _perturb_sec_cross_table(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Inject a cross-narrative quote mismatch against a real table number."""
    mut = copy.deepcopy(rec)
    rows = mut["rows"]
    headers = mut["headers"]
    cands: list[tuple[int, Decimal, int, str]] = []
    for r_idx, row in enumerate(rows):
        label = row[0].strip()
        if not label or _PER_SHARE_RE.search(label):
            continue
        parsed = parse_financial_number(row[1]) if len(row) > 1 else None
        if parsed is not None and abs(parsed[0]) >= 25:
            cands.append((r_idx, parsed[0], parsed[1], row[1].strip()))
    if not cands:
        return None
    r_idx, true_val, dp, orig_cell = rng.choice(cands)
    bad_val = _transpose_or_offset_decimal(true_val, dp, rng)
    bad_cell = format_like_original(orig_cell, bad_val)
    h1 = join_col_header(headers, 1) or "Col 2"
    label = rows[r_idx][0].strip()
    narrative = (
        f"Segment Summary Cross-Reference: {label} for {h1} was reported as {bad_cell} "
        f"(amounts {mut.get('unit_scale', 'as stated')})."
    )
    finding = {
        "error_type": "CROSS_TABLE",
        "claim_text": narrative,
        "reported_value": float(bad_val),
        "computed_value": float(true_val),
        "tolerance": 0.1,
    }
    return mut, narrative, [finding]


def _perturb_pmc_arithmetic_sum(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb an exact integer Total row sum in a PMC clinical table by >= 3."""
    mut = copy.deepcopy(rec)
    cands: list[tuple[int, int, int, int, int]] = []
    for t_idx, tbl in enumerate(mut.get("tables", [])):
        rows = tbl.get("rows", [])
        headers = tbl.get("headers", [])
        if len(rows) < 4:
            continue
        for c_idx in range(1, len(rows[0])):
            block: list[int] = []
            for r_idx, row in enumerate(rows):
                label = row[0].strip()
                cell = row[c_idx].strip() if c_idx < len(row) else ""
                if all(not c.strip() for c in row[1:]):
                    block = []
                    continue
                if not re.fullmatch(r"\d{1,3}(?:,\d{3})*|\d+", cell):
                    block = []
                    continue
                val = int(cell.replace(",", ""))
                if re.match(r"^total\b", label, re.IGNORECASE):
                    if len(block) >= 2 and sum(block) == val and val >= 10:
                        cands.append((t_idx, r_idx, c_idx, val, sum(block)))
                    block = []
                else:
                    block.append(val)
    if not cands:
        return None
    t_idx, r_idx, c_idx, true_val, comp_sum = rng.choice(cands)
    tbl = mut["tables"][t_idx]
    orig_cell = tbl["rows"][r_idx][c_idx]
    delta = rng.choice([-7, -4, 4, 7, 11])
    if true_val + delta <= 0:
        delta = abs(delta)
    bad_val = Decimal(true_val + delta)
    bad_cell = format_like_original(orig_cell, bad_val)
    tbl["rows"][r_idx][c_idx] = bad_cell
    col_hdr = join_col_header(tbl["headers"], c_idx) or f"Col {c_idx + 1}"
    label = tbl["rows"][r_idx][0].strip()
    finding = {
        "error_type": "ARITHMETIC_SUM",
        "claim_text": f"{label} ({col_hdr}): {bad_cell}",
        "reported_value": float(bad_val),
        "computed_value": float(comp_sum),
        "tolerance": 0.0,
    }
    return mut, "", [finding]


def _perturb_pmc_percentage(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb p in a verified n (p%) cell so reported percentage is off by >= 5 pp."""
    mut = copy.deepcopy(rec)
    cands: list[tuple[int, int, int, int, float, float]] = []
    for t_idx, tbl in enumerate(mut.get("tables", [])):
        headers = tbl.get("headers", [])
        rows = tbl.get("rows", [])
        for c_idx in range(1, len(rows[0]) if rows else 0):
            col_hdr = join_col_header(headers, c_idx) or f"Col {c_idx + 1}"
            m_n = _COL_N_RE.search(col_hdr)
            if m_n is None:
                continue
            denom = int(m_n.group(1).replace(",", ""))
            if denom < 15:
                continue
            for r_idx, row in enumerate(rows):
                cell = row[c_idx].strip() if c_idx < len(row) else ""
                m_cell = _N_PCT_RE.match(cell)
                if m_cell is None:
                    continue
                if "%" not in cell and "%" not in col_hdr and "%" not in row[0]:
                    continue
                n_val = int(m_cell.group(2).replace(",", ""))
                p_val = float(m_cell.group(4))
                if n_val > denom or p_val > 100.0:
                    continue
                expected = 100.0 * n_val / denom
                if abs(p_val - expected) <= 1.0:
                    cands.append((t_idx, r_idx, c_idx, n_val, p_val, expected))

    if not cands:
        return None
    t_idx, r_idx, c_idx, n_val, p_orig, expected = rng.choice(cands)
    tbl = mut["tables"][t_idx]
    cell = tbl["rows"][r_idx][c_idx]
    m_cell = _N_PCT_RE.match(cell)
    dp = len(m_cell.group(4).split(".", 1)[1]) if "." in m_cell.group(4) else 0
    shift = rng.choice([8.4, 12.5, 16.0])
    bad_p = round(p_orig + shift if p_orig + shift <= 95.0 else max(1.0, p_orig - shift), dp)
    bad_p_str = f"{bad_p:.{dp}f}" if dp > 0 else str(int(bad_p))
    bad_cell = f"{m_cell.group(1)}{m_cell.group(2)}{m_cell.group(3)}{bad_p_str}{m_cell.group(5)}"
    tbl["rows"][r_idx][c_idx] = bad_cell
    col_hdr = join_col_header(tbl["headers"], c_idx) or f"Col {c_idx + 1}"
    label = tbl["rows"][r_idx][0].strip()
    finding = {
        "error_type": "PERCENTAGE_OR_RATIO",
        "claim_text": f"{label} ({col_hdr}): {bad_cell.strip()}",
        "reported_value": float(bad_p),
        "computed_value": round(expected, 4),
        "tolerance": 1.0,
    }
    return mut, "", [finding]


def _perturb_pmc_stat_consistency(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb a verified-consistent (test, df, stat, p) report in results_prose."""
    mut = copy.deepcopy(rec)
    prose = str(mut.get("results_prose") or "")
    if not prose:
        return None

    for match in _PMC_STAT_RE.finditer(prose):
        kind = match.group("kind").lower()
        df_raw = match.group("df")
        df_parts = [p.strip() for p in df_raw.split(",")] if df_raw else []
        stat_val = float(match.group("stat").replace("−", "-"))
        op = match.group("op")
        p_orig = float(match.group("pval"))

        try:
            df_floats = [float(x) for x in df_parts]
            if any(x <= 0 for x in df_floats):
                continue
            if kind == "t" and len(df_floats) == 1:
                p_true = float(2.0 * stats.t.sf(abs(stat_val), df_floats[0]))
            elif kind == "f" and len(df_floats) == 2:
                p_true = float(stats.f.sf(abs(stat_val), df_floats[0], df_floats[1]))
            elif kind in ("chi2", "χ2") and len(df_floats) >= 1:
                p_true = float(stats.chi2.sf(abs(stat_val), df_floats[0]))
            elif kind == "z" and not df_floats:
                p_true = float(2.0 * stats.norm.sf(abs(stat_val)))
            else:
                continue
        except ValueError:
            continue

        if not math.isfinite(p_true):
            continue

        # Only perturb clearly consistent reports so the injected error is unambiguous.
        if op == "=" and abs(p_true - p_orig) > 0.02:
            continue
        if op == "<" and p_true >= p_orig:
            continue
        if op == ">" and p_true <= p_orig:
            continue

        if p_true < 0.05:
            bad_op, bad_p_str = "=", "0.42"
        else:
            bad_op, bad_p_str = "=", "0.003"
        bad_p = float(bad_p_str)
        replacement = f"{match.group('prefix').rstrip()} {bad_op} {bad_p_str}"
        new_prose = prose[: match.start()] + replacement + prose[match.end() :]
        mut["results_prose"] = new_prose
        finding = {
            "error_type": "STAT_CONSISTENCY",
            "claim_text": replacement,
            "reported_value": bad_p,
            "computed_value": round(p_true, 6),
            "tolerance": 0.01,
        }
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
    nontrivial = count_nontrivial_numbers(document_text)
    if len(nontrivial) < 4:
        return None
    est_tokens = max(1, len(document_text) // 4)
    if est_tokens > 8000:
        return None

    item = {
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
                "pub_year",
                "has_ulp_rounding_trap",
                "has_reconciliation_trap",
                "has_itt_pp_trap",
            )
            if k in rec
        },
    }
    return item


def build_audit_dataset(
    sec_jsonl: Path | None,
    pmc_jsonl: Path | None,
    organic_jsonl: Path | None,
    out_jsonl: Path,
    clean_ratio: float = 0.4,
    seed: int = 42,
) -> dict[str, object]:
    """Build labeled 40% CLEAN / 60% ERROR_FOUND audit dataset across 4 prompt wrappers."""
    rng = random.Random(seed)
    sec_rows = [json.loads(l) for l in sec_jsonl.read_text().splitlines() if l.strip()] if sec_jsonl and sec_jsonl.exists() else []
    pmc_rows = [json.loads(l) for l in pmc_jsonl.read_text().splitlines() if l.strip()] if pmc_jsonl and pmc_jsonl.exists() else []
    org_rows = [json.loads(l) for l in organic_jsonl.read_text().splitlines() if l.strip()] if organic_jsonl and organic_jsonl.exists() else []

    organic_pmc_ids = {r["doc_id"] for r in org_rows}
    # Never place an organic-error PMC doc into the CLEAN pool.
    clean_pmc_pool = [r for r in pmc_rows if r["doc_id"] not in organic_pmc_ids and not mine_pmc_record(r)]

    items: list[dict[str, object]] = []
    wrapper_idx = 0

    def _next_wrapper() -> str:
        nonlocal wrapper_idx
        w = WRAPPERS[wrapper_idx % len(WRAPPERS)]
        wrapper_idx += 1
        return w

    all_clean_cands = sec_rows + clean_pmc_pool
    rng.shuffle(all_clean_cands)
    all_clean_cands.sort(
        key=lambda r: int(
            bool(r.get("has_ulp_rounding_trap"))
            or bool(r.get("has_reconciliation_trap"))
            or bool(r.get("has_itt_pp_trap"))
        ),
        reverse=True,
    )

    sec_mutators = [
        _perturb_sec_arithmetic_sum,
        _perturb_sec_unit_or_sign,
        _perturb_sec_percentage,
        _perturb_sec_cross_table,
    ]
    pmc_mutators = [
        _perturb_pmc_arithmetic_sum,
        _perturb_pmc_percentage,
        _perturb_pmc_stat_consistency,
    ]

    # Allocate docs cleanly: build perturbed error items first so target clean_ratio holds accurately.
    target_clean = max(1, round((len(org_rows) + len(all_clean_cands)) * clean_ratio))
    target_clean = min(target_clean, max(1, len(all_clean_cands) // 2))

    clean_docs = all_clean_cands[:target_clean]
    perturb_docs = all_clean_cands[target_clean:]

    error_items: list[dict[str, object]] = []
    for org in org_rows:
        item = _build_audit_item(
            doc_id=f"{org['doc_id']}__organic",
            rec=org["record"],
            wrapper=_next_wrapper(),
            origin="organic_candidate",
            verdict="ERROR_FOUND",
            findings=org["ground_truth"]["findings"],
        )
        if item is not None:
            error_items.append(item)

    for idx, rec in enumerate(perturb_docs):
        mutators = sec_mutators if rec["source"] == "sec_edgar" else pmc_mutators
        rotated = mutators[idx % len(mutators) :] + mutators[: idx % len(mutators)]
        result = None
        for mutator in rotated:
            result = mutator(rec, rng)
            if result is not None:
                break
        if result is None:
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
        if item is not None:
            error_items.append(item)

    max_clean_allowed = max(1, round(len(error_items) * clean_ratio / max(0.05, 1.0 - clean_ratio)))
    clean_items: list[dict[str, object]] = []
    for idx, rec in enumerate(clean_docs):
        if len(clean_items) >= max_clean_allowed:
            break
        item = _build_audit_item(
            doc_id=f"{rec['doc_id']}__clean_{idx}",
            rec=rec,
            wrapper=_next_wrapper(),
            origin="clean_trap" if (rec.get("has_ulp_rounding_trap") or rec.get("has_reconciliation_trap") or rec.get("has_itt_pp_trap")) else "clean",
            verdict="CLEAN",
            findings=[],
        )
        if item is not None:
            clean_items.append(item)

    items = error_items + clean_items

    rng.shuffle(items)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "total": len(items),
        "clean": sum(1 for x in items if x["ground_truth"]["verdict"] == "CLEAN"),
        "error_found": sum(1 for x in items if x["ground_truth"]["verdict"] == "ERROR_FOUND"),
        "by_origin": {},
        "by_error_type": {},
        "by_wrapper": {},
    }
    for x in items:
        summary["by_origin"][x["origin"]] = summary["by_origin"].get(x["origin"], 0) + 1
        summary["by_wrapper"][x["wrapper"]] = summary["by_wrapper"].get(x["wrapper"], 0) + 1
        for f in x["ground_truth"]["findings"]:
            et = f["error_type"]
            summary["by_error_type"][et] = summary["by_error_type"].get(et, 0) + 1
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building labeled audit datasets."""
    parser = argparse.ArgumentParser(description="Build labeled CLEAN/ERROR_FOUND audit JSONL across 4 wrappers.")
    parser.add_argument("--sec-jsonl", type=Path, default=None)
    parser.add_argument("--pmc-jsonl", type=Path, default=None)
    parser.add_argument("--organic-jsonl", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--clean-ratio", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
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
    )
    logger.info("Audit dataset built: %s", summary)


if __name__ == "__main__":
    main()
