"""AST numeric-grounding gate, JSON schema validator, and deterministic verifier."""

import ast
from decimal import Decimal, InvalidOperation
import json
import math
import re

from scripts.competition.numeric_parsing import extract_nontrivial_numbers, is_nontrivial_number

VALID_VERDICTS = frozenset({"CLEAN", "ERROR_FOUND"})
VALID_ERROR_TYPES = frozenset(
    {
        "ARITHMETIC_SUM",
        "PERCENTAGE_OR_RATIO",
        "UNIT_OR_SIGN",
        "CROSS_TABLE",
        "STAT_CONSISTENCY",
    }
)
_SWAP_TOLERANT_TYPES = frozenset({"CROSS_TABLE", "UNIT_OR_SIGN"})
_SCALE_EXPONENTS = (0, -3, 3, -6, 6, -9, 9)
_PCT_SCALE_EXPONENTS = (0, -2, 2, -3, 3, -6, 6, -9, 9)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_HAS_DIGIT_RE = re.compile(r"\d")


def _is_finite_number(val: object) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (OverflowError, ValueError):
        return False


def parse_verdict_json(response_text: str) -> dict[str, object] | None:
    """Extract and validate the strict Turn-2 JSON verdict against IDEA.md schema."""
    if not response_text or not response_text.strip():
        return None

    matches = _FENCED_JSON_RE.findall(response_text)
    raw_candidates = [matches[-1]] if matches else [response_text.strip()]
    parsed = None
    for raw in raw_candidates:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                parsed = obj
                break
        except json.JSONDecodeError:
            continue
    if parsed is None:
        return None

    verdict = parsed.get("verdict")
    findings = parsed.get("findings")
    if verdict not in VALID_VERDICTS or not isinstance(findings, list):
        return None
    if verdict == "CLEAN" and len(findings) != 0:
        return None
    if verdict == "ERROR_FOUND" and len(findings) == 0:
        return None

    clean_findings: list[dict[str, object]] = []
    for item in findings:
        if not isinstance(item, dict):
            return None
        etype = item.get("error_type")
        claim = item.get("claim_text")
        rep = item.get("reported_value")
        comp = item.get("computed_value")
        tol = item.get("tolerance")
        if etype not in VALID_ERROR_TYPES:
            return None
        if not isinstance(claim, str) or not claim.strip():
            return None
        if not (_is_finite_number(rep) and _is_finite_number(comp) and _is_finite_number(tol)):
            return None
        if float(tol) < 0.0:
            return None
        clean_findings.append(
            {
                "error_type": etype,
                "claim_text": claim.strip(),
                "reported_value": float(rep),
                "computed_value": float(comp),
                "tolerance": float(tol),
            }
        )

    return {"verdict": verdict, "findings": clean_findings}


def _eval_unary_constant(node: ast.AST) -> Decimal | None:
    """Evaluate nested UnaryOp(USub/UAdd, ...) around a finite numeric Constant."""
    if isinstance(node, ast.Constant) and _is_finite_number(node.value):
        try:
            return Decimal(str(node.value))
        except (InvalidOperation, ValueError):
            return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _eval_unary_constant(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


class _CodeNumberVisitor(ast.NodeVisitor):
    """Extract numeric and string-embedded numbers from Python AST without USub double-counting."""

    def __init__(self) -> None:
        self.numbers: list[Decimal] = []

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        val = _eval_unary_constant(node)
        if val is not None:
            if is_nontrivial_number(val):
                self.numbers.append(val)
            return
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        val = node.value
        if isinstance(val, str):
            self.numbers.extend(extract_nontrivial_numbers(val, csv_aware=True))
        elif _is_finite_number(val):
            try:
                dec = Decimal(str(val))
            except (InvalidOperation, ValueError):
                return
            if is_nontrivial_number(dec):
                self.numbers.append(dec)


def extract_ast_code_numbers(code: str) -> list[Decimal] | None:
    """Parse Python code via AST and return extracted non-trivial Decimal literals, or None on SyntaxError."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    visitor = _CodeNumberVisitor()
    visitor.visit(tree)
    return visitor.numbers


def _numbers_match_with_scale(code_abs: Decimal, doc_abs: Decimal) -> bool:
    """Match two magnitudes across scale shifts 10^k (k in 0, +-3, +-6, +-9) or % -> fraction."""
    if doc_abs == 0:
        return code_abs == 0
    for exp in _SCALE_EXPONENTS:
        scaled = doc_abs * (Decimal(10) ** exp)
        if abs(code_abs - scaled) <= max(Decimal("1e-9"), Decimal("1e-9") * scaled):
            return True
    if Decimal("0") < doc_abs <= Decimal("100"):
        pct_frac = doc_abs / Decimal("100")
        if abs(code_abs - pct_frac) <= Decimal("1e-7"):
            return True
    return False


def check_ast_grounding(code: str, document_text: str, exec_result: dict[str, object]) -> dict[str, object]:
    """Verify submitted Python references >= min(3, n_unique_mag) non-trivial doc numbers and ran cleanly."""
    doc_numbers = extract_nontrivial_numbers(document_text)
    unique_mags: list[Decimal] = []
    seen_mags: set[Decimal] = set()
    for d in doc_numbers:
        d_abs = abs(d)
        norm = d_abs.normalize() if d_abs != 0 else Decimal("0")
        if norm not in seen_mags:
            seen_mags.add(norm)
            unique_mags.append(d_abs)

    required_count = min(3, len(unique_mags))
    if not unique_mags:
        return {"grounded": False, "matched_count": 0, "required_count": 0, "reason": "No non-trivial doc numbers"}

    if exec_result.get("timed_out") or exec_result.get("exit_code") != 0:
        return {
            "grounded": False,
            "matched_count": 0,
            "required_count": required_count,
            "reason": f"Execution failed (exit_code={exec_result.get('exit_code')}, timed_out={exec_result.get('timed_out')})",
        }

    stdout = str(exec_result.get("stdout") or "")
    if not stdout.strip() or not _HAS_DIGIT_RE.search(stdout):
        return {
            "grounded": False,
            "matched_count": 0,
            "required_count": required_count,
            "reason": "Empty or digit-free Python stdout",
        }

    code_numbers = extract_ast_code_numbers(code)
    if code_numbers is None:
        return {"grounded": False, "matched_count": 0, "required_count": required_count, "reason": "SyntaxError in code"}

    code_abs_list = [abs(c) for c in code_numbers]
    matched = sum(1 for d_abs in unique_mags if any(_numbers_match_with_scale(c_abs, d_abs) for c_abs in code_abs_list))

    grounded = matched >= required_count
    reason = "ok" if grounded else f"Matched {matched}/{required_count} required non-trivial doc numbers"
    return {"grounded": grounded, "matched_count": matched, "required_count": required_count, "reason": reason}


def _values_close(pred_val: float, gt_val: float, gt_tol: float, cap_scale_tol: bool) -> bool:
    eff_tol = abs(gt_tol)
    if cap_scale_tol and eff_tol > max(0.05 * abs(gt_val), 1e-6):
        eff_tol = max(0.01 * abs(gt_val), 1e-6)
    tol = max(eff_tol, 0.01 * abs(gt_val), 1e-6)
    return abs(pred_val - gt_val) <= tol


def _finding_matches(pred: dict[str, object], gt: dict[str, object]) -> bool:
    """Match a predicted finding against a GT finding under consistent scale shift and alt equivalents."""
    p_rep = float(pred["reported_value"])
    p_comp = float(pred["computed_value"])
    g_rep = float(gt["reported_value"])
    g_tol = float(gt.get("tolerance", 0.0))
    gt_type = str(gt.get("error_type", ""))

    comp_targets = [float(gt["computed_value"])]
    for alt in gt.get("alt_computed_values", []) or []:
        if _is_finite_number(alt):
            comp_targets.append(float(alt))

    exponents = _PCT_SCALE_EXPONENTS if gt_type == "PERCENTAGE_OR_RATIO" else _SCALE_EXPONENTS
    for exp in exponents:
        mult = 10.0**exp
        sr, sc = p_rep * mult, p_comp * mult
        for g_comp in comp_targets:
            # Cap oversized g_tol on scale-mismatch entries (e.g. 142k vs 142M) so 0 doesn't match 142k.
            cap_tol = abs(g_rep) > 0 and abs(g_comp) > 0 and max(abs(g_rep), abs(g_comp)) / min(abs(g_rep), abs(g_comp)) > 10.0
            if _values_close(sr, g_rep, g_tol, cap_tol) and _values_close(sc, g_comp, g_tol, cap_tol):
                return True
            if gt_type in _SWAP_TOLERANT_TYPES and _values_close(sc, g_rep, g_tol, cap_tol) and _values_close(sr, g_comp, g_tol, cap_tol):
                return True
    return False


def _min_cost_assignment(cost: list[list[int]]) -> list[tuple[int, int]]:
    """Exact minimum-cost bipartite assignment via 1-indexed Hungarian algorithm."""
    n_rows, n_cols = len(cost), len(cost[0])
    transposed = n_rows > n_cols
    mat = [[cost[c][r] for c in range(n_rows)] for r in range(n_cols)] if transposed else cost
    rows, cols = len(mat), len(mat[0])
    inf = 10**18
    u = [0] * (rows + 1)
    v = [0] * (cols + 1)
    p = [0] * (cols + 1)
    way = [0] * (cols + 1)
    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (cols + 1)
        used = [False] * (cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, cols + 1):
                if not used[j]:
                    cur = mat[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(p[j] - 1, j - 1) for j in range(1, cols + 1) if p[j] > 0]
    return [(c, r) for r, c in pairs] if transposed else pairs


def _match_findings(pred_findings: list[dict[str, object]], gt_findings: list[dict[str, object]]) -> tuple[int, float]:
    """Exact maximum-cardinality, maximum-type-match bipartite matching."""
    n_pred, n_gt = len(pred_findings), len(gt_findings)
    if n_pred == 0 or n_gt == 0:
        return 0, 0.0

    no_match_cost = 10**6
    weight_unit = n_gt + 2
    cost = [[no_match_cost for _ in range(n_gt)] for _ in range(n_pred)]
    valid = [[False for _ in range(n_gt)] for _ in range(n_pred)]
    type_matches = [[0 for _ in range(n_gt)] for _ in range(n_pred)]

    for pi, pred in enumerate(pred_findings):
        for gi, gt in enumerate(gt_findings):
            if _finding_matches(pred, gt):
                te = 1 if pred["error_type"] == gt["error_type"] else 0
                valid[pi][gi] = True
                type_matches[pi][gi] = te
                cost[pi][gi] = -(weight_unit + te)

    tp = 0
    exact_types = 0
    for pi, gi in _min_cost_assignment(cost):
        if valid[pi][gi]:
            tp += 1
            exact_types += type_matches[pi][gi]

    type_match = (exact_types / tp) if tp > 0 else 0.0
    return tp, type_match


def score_audit_response(
    response_text: str,
    ground_truth: dict[str, object],
    grounded: bool,
) -> dict[str, object]:
    """Compute IDEA.md §4D deterministic verifier reward in [-1.0, +1.0] and metrics."""
    gt_verdict = str(ground_truth["verdict"])
    gt_findings = list(ground_truth.get("findings", []))
    parsed = parse_verdict_json(response_text)

    if parsed is None:
        return {
            "reward": -1.0,
            "format_valid": False,
            "verdict_correct": False,
            "grounded": grounded,
            "pred_verdict": None,
            "gt_verdict": gt_verdict,
            "tp": 0,
            "extra_spurious": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "type_match": 0.0,
        }

    pred_verdict = str(parsed["verdict"])
    pred_findings = list(parsed["findings"])
    verdict_correct = pred_verdict == gt_verdict

    if gt_verdict == "CLEAN":
        reward = (1.0 if grounded else 0.2) if pred_verdict == "CLEAN" else -1.0
        return {
            "reward": reward,
            "format_valid": True,
            "verdict_correct": verdict_correct,
            "grounded": grounded,
            "pred_verdict": pred_verdict,
            "gt_verdict": gt_verdict,
            "tp": 0,
            "extra_spurious": len(pred_findings) if pred_verdict == "ERROR_FOUND" else 0,
            "precision": 1.0 if verdict_correct else 0.0,
            "recall": 1.0 if verdict_correct else 0.0,
            "f1": 1.0 if verdict_correct else 0.0,
            "type_match": 1.0 if verdict_correct else 0.0,
        }

    if pred_verdict == "CLEAN":
        return {
            "reward": -0.8,
            "format_valid": True,
            "verdict_correct": False,
            "grounded": grounded,
            "pred_verdict": pred_verdict,
            "gt_verdict": gt_verdict,
            "tp": 0,
            "extra_spurious": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "type_match": 0.0,
        }

    tp, type_match = _match_findings(pred_findings, gt_findings)
    precision = tp / len(pred_findings)
    recall = tp / len(gt_findings)
    f1 = (2.0 * precision * recall / (precision + recall)) if tp > 0 else 0.0
    extra_spurious = len(pred_findings) - tp

    reward = 0.2 + (0.7 * f1) + (0.1 * type_match) - (0.15 * extra_spurious)
    if not grounded:
        reward = min(0.0, reward - 0.4)
    reward = max(-1.0, min(1.0, round(reward, 6)))

    return {
        "reward": reward,
        "format_valid": True,
        "verdict_correct": True,
        "grounded": grounded,
        "pred_verdict": pred_verdict,
        "gt_verdict": gt_verdict,
        "tp": tp,
        "extra_spurious": extra_spurious,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "type_match": round(type_match, 6),
    }
