"""Exact Decimal number parsing, ULP rounding checks, and SEC block scanning."""

import csv
import re
from decimal import Decimal, InvalidOperation

TRIVIAL_NUMBERS = frozenset({Decimal("0"), Decimal("1"), Decimal("2"), Decimal("10"), Decimal("100")})
_YEAR_MIN = Decimal("1990")
_YEAR_MAX = Decimal("2030")

PER_SHARE_ROW_RE = re.compile(
    r"\b(?:per\s+share|eps|weighted[\s-]average|shares\s+outstanding|in\s+shares|ratio|margin|percent|%)\b",
    re.IGNORECASE,
)
TOTAL_LABEL_RE = re.compile(r"^total(?:\s+|$)", re.IGNORECASE)
MAJOR_SECTION_RE = re.compile(
    r"\b(?:liabilities\s+and\s+(?:stockholders|shareholders)|(?:stockholders|shareholders)['’]?\s+equity|"
    r"cash\s+flows\s+from\s+(?:operating|investing|financing)|operating\s+activities|"
    r"investing\s+activities|financing\s+activities)\b",
    re.IGNORECASE,
)
COL_N_RE = re.compile(r"\b[Nn]\s*=\s*(\d{1,3}(?:,\d{3})*|\d+)\b")
N_PCT_CELL_RE = re.compile(r"^(\s*)(\d{1,3}(?:,\d{3})*|\d+)(\s*\(\s*)(\d+(?:\.\d+)?)(\s*%?\s*\)\s*)$")

_TEXT_NUMBER_RE = re.compile(
    r"[\$€£¥]?\s*\(\s*[-−+]?\s*[\$€£¥]?\s*(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?\s*%?\s*\)"
    r"|[-−+]?\s*[\$€£¥]?\s*(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|(?<!\d)\.\d+)(?:[eE][-+]?\d+)?\s*%?"
)


def is_nontrivial_number(val: Decimal) -> bool:
    """Return True if val is not in TRIVIAL_NUMBERS and not a bare year in 1990..2030."""
    abs_val = abs(val)
    if abs_val in TRIVIAL_NUMBERS:
        return False
    if val == val.to_integral_value() and _YEAR_MIN <= abs_val <= _YEAR_MAX:
        return False
    return True


def count_decimal_places(num_str: str) -> int:
    """Return the number of digits after the decimal point in a numeric string."""
    s = num_str.strip().split("e", 1)[0].split("E", 1)[0]
    return len(s.split(".", 1)[1]) if "." in s else 0


def _normalize_numeric_token(raw: str) -> tuple[str, bool] | None:
    text = re.sub(r"(?<=\d)\u00b7(?=\d)", ".", raw.strip())
    if not text or text in {"-", "—", "–", "−", "N/A", "n/a", "NA", "nil", "*"}:
        return None
    for sym in ("$", "€", "£", "¥"):
        text = text.replace(sym, "")
    text = text.strip()
    if not text:
        return None
    is_negative = False
    if text.startswith("(") and text.endswith(")"):
        inner = text[1:-1].strip()
        if not inner:
            return None
        is_negative = True
        text = inner
    text = text.replace("−", "-")
    if text.endswith("%"):
        text = text[:-1].strip()
    if not text:
        return None
    if text.startswith("-"):
        is_negative = True
        text = text[1:].strip()
    elif text.startswith("+"):
        text = text[1:].strip()
    text = text.replace(",", "")
    if not re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", text):
        return None
    if text.startswith("."):
        text = f"0{text}"
    return text, is_negative


def parse_financial_number(raw: str) -> tuple[Decimal, int] | None:
    """Parse a financial or statistical cell string into (Decimal value, decimal_places)."""
    normalized = _normalize_numeric_token(raw)
    if normalized is None:
        return None
    digits, is_negative = normalized
    try:
        val = Decimal(digits)
    except (InvalidOperation, ValueError):
        return None
    if is_negative and val != 0:
        val = -val
    dp = max(0, -val.as_tuple().exponent) if ("e" in digits.lower()) else count_decimal_places(digits)
    return val, dp


_THOUSANDS_GROUPED_RE = re.compile(r"(?:^|[^,\d])\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?(?:$|[^,\d])")


def _split_csv_lines_for_numbers(text: str) -> str:
    """Split unquoted CSV rows into space-separated cells so 3-digit columns don't merge."""
    out_lines: list[str] = []
    for line in text.splitlines():
        if (
            line.count(",") >= 2
            and ", " not in line
            and "|" not in line
            and not _THOUSANDS_GROUPED_RE.search(line)
            and not re.search(r"[\$€£¥]\s*\d", line)
        ):
            try:
                fields = next(csv.reader([line]))
                out_lines.append("  ".join(fields))
                continue
            except csv.Error:
                pass
        out_lines.append(line)
    return "\n".join(out_lines)


def extract_nontrivial_numbers(text: str, csv_aware: bool = False) -> list[Decimal]:
    """Return deduplicated non-trivial Decimal values found in text."""
    seen: set[Decimal] = set()
    ordered: list[Decimal] = []
    cleaned = _split_csv_lines_for_numbers(text) if csv_aware else text
    for match in _TEXT_NUMBER_RE.finditer(cleaned):
        parsed = parse_financial_number(match.group(0))
        if parsed is None:
            continue
        val, _ = parsed
        if not is_nontrivial_number(val):
            continue
        norm = val.normalize() if val != 0 else Decimal("0")
        if norm not in seen:
            seen.add(norm)
            ordered.append(val)
    return ordered


def check_column_sum_ulp(
    addends: list[tuple[Decimal, int]],
    reported_total: tuple[Decimal, int],
    extra_ulp_slack: int = 1,
) -> dict[str, object]:
    """Reconcile addends against reported_total using exact half-ULP intervals."""
    total_val, total_dp = reported_total
    computed_sum = sum((val for val, _ in addends), Decimal("0"))
    abs_diff = abs(computed_sum - total_val)

    half_ulp_sum = sum((Decimal("0.5") * (Decimal(10) ** (-dp)) for _, dp in addends), Decimal("0"))
    half_ulp_total = Decimal("0.5") * (Decimal(10) ** (-total_dp))
    ulp_total = Decimal(10) ** (-total_dp)
    max_rounding_slack = half_ulp_sum + half_ulp_total + (Decimal(extra_ulp_slack) * ulp_total)

    is_exact = abs_diff == Decimal("0")
    is_rounding_consistent = abs_diff <= max_rounding_slack
    return {
        "is_exact": is_exact,
        "is_rounding_consistent": is_rounding_consistent,
        "is_benign_ulp_trap": (not is_exact) and is_rounding_consistent,
        "computed_sum": str(computed_sum),
        "reported_total": str(total_val),
        "abs_diff": str(abs_diff),
        "max_rounding_slack": str(max_rounding_slack),
    }


def audit_sec_statement_totals(rows: list[list[str]]) -> dict[str, object]:
    """Reconcile SEC statement Total rows against leaf addend blocks and unconsumed subtotals."""
    if not rows:
        return {
            "passed": True,
            "num_checks": 0,
            "has_ulp_rounding_trap": False,
            "checks": [],
            "failed_checks": [],
            "verified_blocks": [],
        }

    max_cols = len(rows[0])
    checks: list[dict[str, object]] = []
    verified_blocks: list[dict[str, object]] = []
    passed = True
    any_ulp_trap = False

    for col_idx in range(1, max_cols):
        # Track (row_index, value, dp, raw_text) for block addends and unconsumed subtotals.
        block_addends: list[tuple[int, Decimal, int, str]] = []
        unconsumed_totals: list[tuple[int, Decimal, int, str]] = []

        for r_idx, row in enumerate(rows):
            label = row[0].strip()
            is_empty_data_row = all(not c.strip() for c in row[1:])
            cell_raw = row[col_idx] if col_idx < len(row) else ""
            parsed = parse_financial_number(cell_raw)

            if parsed is None:
                if label and is_empty_data_row:
                    block_addends = []
                    if MAJOR_SECTION_RE.search(label):
                        unconsumed_totals = []
                continue

            if PER_SHARE_ROW_RE.search(label):
                continue

            if TOTAL_LABEL_RE.match(label):
                candidates: list[tuple[int, list[tuple[int, Decimal, int, str]]]] = []
                if len(block_addends) >= 2:
                    candidates.append((0, block_addends))
                if len(unconsumed_totals) >= 2:
                    for tail_len in range(2, len(unconsumed_totals) + 1):
                        candidates.append((tail_len, unconsumed_totals[-tail_len:]))
                if unconsumed_totals and block_addends:
                    candidates.append((len(unconsumed_totals), unconsumed_totals + block_addends))

                if candidates:
                    results = [
                        (
                            consumed_n,
                            cands,
                            check_column_sum_ulp([(v, dp) for _, v, dp, _ in cands], parsed, extra_ulp_slack=0),
                        )
                        for consumed_n, cands in candidates
                    ]
                    consumed_n, best_cands, best = min(results, key=lambda item: Decimal(item[2]["abs_diff"]))
                    checks.append({"row": r_idx, "col": col_idx, "label": label, **best})
                    if not best["is_rounding_consistent"]:
                        passed = False
                    else:
                        if best["is_benign_ulp_trap"]:
                            any_ulp_trap = True
                        verified_blocks.append(
                            {
                                "total_row": r_idx,
                                "col_idx": col_idx,
                                "total_val": parsed[0],
                                "total_dp": parsed[1],
                                "computed_sum": Decimal(best["computed_sum"]),
                                "slack": Decimal(best["max_rounding_slack"]),
                                "addends": best_cands,
                            }
                        )
                        if consumed_n > 0:
                            unconsumed_totals = unconsumed_totals[:-consumed_n] + [(r_idx, parsed[0], parsed[1], cell_raw)]
                        else:
                            unconsumed_totals.append((r_idx, parsed[0], parsed[1], cell_raw))
                else:
                    unconsumed_totals.append((r_idx, parsed[0], parsed[1], cell_raw))
                block_addends = []
            else:
                block_addends.append((r_idx, parsed[0], parsed[1], cell_raw))

    return {
        "passed": passed,
        "num_checks": len(checks),
        "has_ulp_rounding_trap": any_ulp_trap,
        "checks": checks[:12],
        "failed_checks": [c for c in checks if not c["is_rounding_consistent"]],
        "verified_blocks": verified_blocks,
    }
