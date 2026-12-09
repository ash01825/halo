"""Exact Decimal number parsing, ULP rounding checks, and non-trivial filtering."""

from decimal import Decimal, InvalidOperation
import re

TRIVIAL_NUMBERS = frozenset({Decimal("0"), Decimal("1"), Decimal("2"), Decimal("10"), Decimal("100")})
_YEAR_MIN = Decimal("1990")
_YEAR_MAX = Decimal("2030")

_TEXT_NUMBER_RE = re.compile(
    r"[\$€£¥]?\s*\(\s*[-−+]?\s*[\$€£¥]?\s*(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*%?\s*\)"
    r"|[-−+]?\s*[\$€£¥]?\s*(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|(?<!\d)\.\d+)\s*%?"
)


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
        is_negative = not is_negative
        text = text[1:].strip()
    elif text.startswith("+"):
        text = text[1:].strip()
    text = text.replace(",", "")
    if not re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)", text):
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
    except InvalidOperation:
        return None
    if is_negative and val != 0:
        val = -val
    decimal_places = len(digits.split(".", 1)[1]) if "." in digits else 0
    return val, decimal_places


def _is_bare_year(val: Decimal, decimal_places: int) -> bool:
    return decimal_places == 0 and _YEAR_MIN <= val <= _YEAR_MAX


def count_nontrivial_numbers(text: str) -> list[Decimal]:
    """Return deduplicated non-trivial Decimal values found in text."""
    seen: set[Decimal] = set()
    ordered: list[Decimal] = []
    for match in _TEXT_NUMBER_RE.finditer(text):
        parsed = parse_financial_number(match.group(0))
        if parsed is None:
            continue
        val, dp = parsed
        if abs(val) in TRIVIAL_NUMBERS or _is_bare_year(val, dp):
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

    # Half-ULP error budget: each printed number x_i represents [x_i - 0.5*10^-dp_i, x_i + 0.5*10^-dp_i],
    # plus 0.5*10^-total_dp for the printed total, plus optional extra_ulp_slack * 10^-total_dp.
    half_ulp_sum = sum((Decimal("0.5") * (Decimal(10) ** (-dp)) for _, dp in addends), Decimal("0"))
    half_ulp_total = Decimal("0.5") * (Decimal(10) ** (-total_dp))
    ulp_total = Decimal(10) ** (-total_dp)
    max_rounding_slack = half_ulp_sum + half_ulp_total + (Decimal(extra_ulp_slack) * ulp_total)

    is_exact = abs_diff == Decimal("0")
    is_rounding_consistent = abs_diff <= max_rounding_slack
    is_benign_ulp_trap = (not is_exact) and is_rounding_consistent

    return {
        "is_exact": is_exact,
        "is_rounding_consistent": is_rounding_consistent,
        "is_benign_ulp_trap": is_benign_ulp_trap,
        "computed_sum": str(computed_sum),
        "reported_total": str(total_val),
        "abs_diff": str(abs_diff),
        "max_rounding_slack": str(max_rounding_slack),
    }
