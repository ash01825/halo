"""Formatting-invariant numeric perturbator and labeled audit dataset builder."""

import argparse
import copy
from decimal import Decimal, ROUND_HALF_UP
import json
import logging
from pathlib import Path
import random
import re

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
    STAT_PATTERNS,
    compute_stat_p_interval,
    is_row_percentage_table,
    mine_pmc_record,
)
from scripts.competition.prompt_wrappers import WRAPPERS, render_document
from scripts.competition.table_grid import get_innermost_header_cell, join_col_header

logger = logging.getLogger(__name__)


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


def _perturb_sec_arithmetic_sum(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb a verified SEC Total row cell (leaf total or grand total) by > 2 ULP."""
    rows = rec.get("rows", [])
    if not rows:
        return None
    blocks = [b for b in audit_sec_statement_totals(rows)["verified_blocks"] if abs(b["total_val"]) >= 10]
    if not blocks:
        return None

    mut = copy.deepcopy(rec)
    blk = rng.choice(blocks)
    r_idx, col_idx = blk["total_row"], blk["col_idx"]
    orig_cell = mut["rows"][r_idx][col_idx]
    new_val = _transpose_or_offset_decimal(blk["total_val"], blk["total_dp"], rng)
    if abs(new_val - blk["computed_sum"]) <= blk["slack"] + (Decimal(10) ** (-blk["total_dp"])):
        new_val = blk["computed_sum"] + max(blk["slack"] * 3, Decimal("10"))
    new_cell = format_like_original(orig_cell, new_val)
    mut["rows"][r_idx][col_idx] = new_cell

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


def _perturb_sec_unit_or_sign(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Flip a verified negative parenthetical addend sign or inject a unit-scale contradiction."""
    rows = rec.get("rows", [])
    if not rows:
        return None
    mut = copy.deepcopy(rec)
    headers = mut["headers"]

    sign_candidates: list[tuple[int, int, int, Decimal, Decimal, Decimal, Decimal]] = []
    for blk in audit_sec_statement_totals(rows)["verified_blocks"]:
        for item_r, item_val, _, item_raw in blk["addends"]:
            if item_val < 0 and "(" in item_raw and abs(item_val) >= 5:
                new_sum = blk["computed_sum"] - (2 * item_val)
                if abs(new_sum - blk["total_val"]) > blk["slack"]:
                    sign_candidates.append(
                        (item_r, blk["col_idx"], blk["total_row"], item_val, blk["total_val"], new_sum, blk["slack"])
                    )

    if sign_candidates:
        item_r, col_idx, tot_r, item_val, rep_tot, new_sum, slack = rng.choice(sign_candidates)
        flipped_cell = format_like_original(mut["rows"][item_r][col_idx], -item_val)
        mut["rows"][item_r][col_idx] = flipped_cell
        col_hdr = join_col_header(headers, col_idx) or f"Col {col_idx + 1}"
        tot_label = mut["rows"][tot_r][0].strip()
        return mut, "", [
            {
                "error_type": "UNIT_OR_SIGN",
                "claim_text": f"{mut['rows'][item_r][0].strip()} ({col_hdr}) = {flipped_cell} vs {tot_label} = {mut['rows'][tot_r][col_idx].strip()}",
                "reported_value": float(rep_tot),
                "computed_value": float(new_sum),
                "tolerance": float(slack),
            }
        ]

    unit_scale = str(mut.get("unit_scale") or "")
    if unit_scale not in ("in millions", "in thousands"):
        return None
    wrong_scale = "in thousands" if unit_scale == "in millions" else "in millions"
    for r_idx, row in enumerate(mut["rows"]):
        label = row[0].strip()
        if not label or PER_SHARE_ROW_RE.search(label):
            continue
        parsed = parse_financial_number(row[1]) if len(row) > 1 else None
        if parsed is not None and abs(parsed[0]) >= 50:
            col_hdr = join_col_header(headers, 1) or "Col 2"
            val = parsed[0]
            true_dollars = val * (Decimal("1000000") if unit_scale == "in millions" else Decimal("1000"))
            claimed_dollars = val * (Decimal("1000") if wrong_scale == "in thousands" else Decimal("1000000"))
            narrative = (
                f"In the accompanying summary note ({wrong_scale}), {label} for {col_hdr} "
                f"is cited as {row[1].strip()} ({wrong_scale})."
            )
            return mut, narrative, [
                {
                    "error_type": "UNIT_OR_SIGN",
                    "claim_text": narrative,
                    "reported_value": float(claimed_dollars),
                    "computed_value": float(true_dollars),
                    "tolerance": float(abs(true_dollars) * Decimal("0.01")),
                }
            ]
    return None


def _perturb_sec_percentage(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Inject a false YoY percentage change sentence comparing two columns."""
    rows = rec.get("rows", [])
    if not rows or len(rows[0]) < 3:
        return None
    mut = copy.deepcopy(rec)
    headers = mut["headers"]
    cands: list[tuple[int, Decimal, Decimal, str, str]] = []
    for r_idx, row in enumerate(rows):
        label = row[0].strip()
        if not label or PER_SHARE_ROW_RE.search(label):
            continue
        p1, p2 = parse_financial_number(row[1]), parse_financial_number(row[2])
        if p1 is not None and p2 is not None and p2[0] > 10 and p1[0] > 0 and p1[0] != p2[0]:
            cands.append((r_idx, p1[0], p2[0], row[1].strip(), row[2].strip()))
    if not cands:
        return None

    r_idx, v1, v2, raw1, raw2 = rng.choice(cands)
    true_pct = float(((v1 - v2) / abs(v2)) * Decimal("100"))
    bad_pct = round(true_pct + rng.choice([-14.5, -9.8, 11.4, 17.6]), 1)
    h1 = join_col_header(headers, 1) or "Col 2"
    h2 = join_col_header(headers, 2) or "Col 3"
    narrative = (
        f"Management Discussion: {rows[r_idx][0].strip()} changed from {raw2} ({h2}) to {raw1} ({h1}), "
        f"representing a {bad_pct:+.1f}% change."
    )
    return mut, narrative, [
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
    if not rows:
        return None
    mut = copy.deepcopy(rec)
    headers = mut["headers"]
    cands: list[tuple[int, Decimal, int, str]] = []
    for r_idx, row in enumerate(rows):
        label = row[0].strip()
        if not label or PER_SHARE_ROW_RE.search(label):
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
    unit_scale = str(mut.get("unit_scale") or "").strip()
    scale_note = f" (amounts {unit_scale})" if unit_scale and unit_scale != "unspecified" else ""
    narrative = f"Segment Summary Cross-Reference: {rows[r_idx][0].strip()} for {h1} was reported as {bad_cell}{scale_note}."
    return mut, narrative, [
        {
            "error_type": "CROSS_TABLE",
            "claim_text": narrative,
            "reported_value": float(bad_val),
            "computed_value": float(true_val),
            "tolerance": 0.1,
        }
    ]


def _perturb_pmc_arithmetic_sum(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb an exact integer Total row sum in a PMC clinical table by >= 4."""
    mut = copy.deepcopy(rec)
    cands: list[tuple[int, int, int, int, int]] = []
    for t_idx, tbl in enumerate(mut.get("tables", [])):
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
    if not cands:
        return None

    t_idx, r_idx, c_idx, true_val, comp_sum = rng.choice(cands)
    tbl = mut["tables"][t_idx]
    delta = rng.choice([-7, -4, 4, 7, 11])
    if true_val + delta <= 0:
        delta = abs(delta)
    bad_val = Decimal(true_val + delta)
    bad_cell = format_like_original(tbl["rows"][r_idx][c_idx], bad_val)
    tbl["rows"][r_idx][c_idx] = bad_cell
    col_hdr = join_col_header(tbl["headers"], c_idx) or f"Col {c_idx + 1}"
    return mut, "", [
        {
            "error_type": "ARITHMETIC_SUM",
            "claim_text": f"{tbl['rows'][r_idx][0].strip()} ({col_hdr}): {bad_cell}",
            "reported_value": float(bad_val),
            "computed_value": float(comp_sum),
            "tolerance": 0.0,
        }
    ]


def _perturb_pmc_percentage(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb p in a verified n (p%) cell so reported percentage is off by >= 8 pp."""
    mut = copy.deepcopy(rec)
    cands: list[tuple[int, int, int, float, float]] = []
    for t_idx, tbl in enumerate(mut.get("tables", [])):
        headers, rows = tbl.get("headers", []), tbl.get("rows", [])
        if not headers or not rows or is_row_percentage_table(headers, rows):
            continue
        for c_idx in range(1, len(rows[0])):
            col_hdr = join_col_header(headers, c_idx) or f"Col {c_idx + 1}"
            n_matches = COL_N_RE.findall(get_innermost_header_cell(headers, c_idx))
            if not n_matches:
                continue
            denom = int(n_matches[-1].replace(",", ""))
            if denom < 15:
                continue
            for r_idx, row in enumerate(rows):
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
    if not cands:
        return None

    t_idx, r_idx, c_idx, p_orig, expected = rng.choice(cands)
    tbl = mut["tables"][t_idx]
    m_cell = N_PCT_CELL_RE.match(tbl["rows"][r_idx][c_idx])
    dp = count_decimal_places(m_cell.group(4))
    shift = rng.choice([8.4, 12.5, 16.0])
    bad_p = round(p_orig + shift if p_orig + shift <= 95.0 else max(1.0, p_orig - shift), dp)
    bad_p_str = f"{bad_p:.{dp}f}" if dp > 0 else str(int(bad_p))
    bad_cell = f"{m_cell.group(1)}{m_cell.group(2)}{m_cell.group(3)}{bad_p_str}{m_cell.group(5)}"
    tbl["rows"][r_idx][c_idx] = bad_cell
    col_hdr = join_col_header(tbl["headers"], c_idx) or f"Col {c_idx + 1}"
    return mut, "", [
        {
            "error_type": "PERCENTAGE_OR_RATIO",
            "claim_text": f"{tbl['rows'][r_idx][0].strip()} ({col_hdr}): {bad_cell.strip()}",
            "reported_value": float(bad_p),
            "computed_value": round(expected, 4),
            "tolerance": 1.0,
        }
    ]


def _perturb_pmc_stat_consistency(rec: dict[str, object], rng: random.Random) -> tuple[dict[str, object], str, list[dict[str, object]]] | None:
    """Perturb a verified-consistent (test, df, stat, p) report in results_prose."""
    prose = str(rec.get("results_prose") or "")
    if not prose:
        return None
    candidates: list[tuple[re.Match[str], float]] = []
    for test_type, pattern in STAT_PATTERNS:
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
            candidates.append((match, p_true))
    if not candidates:
        return None

    match, p_true = rng.choice(candidates)
    bad_p_str = "0.42" if p_true < 0.05 else "0.003"
    replacement = f"{match.group('prefix').rstrip()} = {bad_p_str}"
    mut = copy.deepcopy(rec)
    mut["results_prose"] = prose[: match.start()] + replacement + prose[match.end() :]
    return mut, "", [
        {
            "error_type": "STAT_CONSISTENCY",
            "claim_text": replacement,
            "reported_value": float(bad_p_str),
            "computed_value": round(p_true, 6),
            "tolerance": 0.01,
        }
    ]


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
        if len(b["addends"]) >= 3 and b["total_val"] == b["computed_sum"] and abs(b["total_val"]) >= 10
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
            note = "Amounts may not sum exactly due to rounding."
            if not any("rounding" in str(fn).lower() for fn in footnotes):
                footnotes.append(note)
            mut["footnotes"] = footnotes
            mut["has_ulp_rounding_trap"] = True
            return mut
    return None


def _is_trap_doc(rec: dict[str, object]) -> bool:
    return bool(rec.get("has_ulp_rounding_trap") or rec.get("has_reconciliation_trap") or rec.get("has_itt_pp_trap"))


def build_audit_dataset(
    sec_jsonl: Path | None,
    pmc_jsonl: Path | None,
    organic_jsonl: Path | None,
    out_jsonl: Path,
    clean_ratio: float = 0.4,
    seed: int = 42,
) -> dict[str, object]:
    """Build balanced CLEAN / ERROR_FOUND audit dataset across 4 prompt wrappers."""
    rng = random.Random(seed)
    sec_rows = [json.loads(l) for l in sec_jsonl.read_text().splitlines() if l.strip()] if sec_jsonl and sec_jsonl.exists() else []
    pmc_rows = [json.loads(l) for l in pmc_jsonl.read_text().splitlines() if l.strip()] if pmc_jsonl and pmc_jsonl.exists() else []
    org_rows = [json.loads(l) for l in organic_jsonl.read_text().splitlines() if l.strip()] if organic_jsonl and organic_jsonl.exists() else []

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

    n_ulp_clean = max(1, min(len(ulp_eligible_sec), round(len(ulp_eligible_sec) * 0.65))) if ulp_eligible_sec else 0
    reserved_clean = (
        ulp_eligible_sec[:n_ulp_clean]
        + trap_docs[: len(trap_docs) // 2]
        + std_docs[: round(len(std_docs) * clean_ratio)]
    )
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

    sec_mutators = (_perturb_sec_arithmetic_sum, _perturb_sec_unit_or_sign, _perturb_sec_percentage, _perturb_sec_cross_table)
    pmc_mutators = (_perturb_pmc_arithmetic_sum, _perturb_pmc_percentage, _perturb_pmc_stat_consistency)

    unperturbed_survivors: list[dict[str, object]] = []
    for idx, rec in enumerate(perturb_pool):
        mutators = sec_mutators if rec["source"] == "sec_edgar" else pmc_mutators
        rotated = mutators[idx % len(mutators) :] + mutators[: idx % len(mutators)]
        result = None
        for mutator in rotated:
            result = mutator(rec, rng)
            if result is not None:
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
        if item is not None:
            error_items.append(item)

    max_clean_allowed = max(1, round(len(error_items) * clean_ratio / max(0.05, 1.0 - clean_ratio)))
    clean_pool = reserved_clean + unperturbed_survivors
    clean_items: list[dict[str, object]] = []
    for idx, rec in enumerate(clean_pool):
        if len(clean_items) >= max_clean_allowed:
            break
        item_rec = rec
        origin = "clean_trap" if _is_trap_doc(rec) else "clean"
        if rec["doc_id"] in ulp_eligible_ids and not rec.get("has_ulp_rounding_trap"):
            ulp_rec = _build_sec_ulp_trap(rec, rng)
            if ulp_rec is not None:
                item_rec = ulp_rec
                origin = "clean_ulp_trap"
        item = _build_audit_item(
            doc_id=f"{item_rec['doc_id']}__clean_{idx}",
            rec=item_rec,
            wrapper=_next_wrapper(),
            origin=origin,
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

    summary: dict[str, object] = {
        "total": len(items),
        "clean": len(clean_items),
        "error_found": len(error_items),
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
