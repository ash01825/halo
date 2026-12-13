"""AST numeric-grounding gate, JSON schema validator, and deterministic verifier."""

import ast
import json
import math
import re
from decimal import Decimal, InvalidOperation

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

_EXPLICIT_JSON_FENCE_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_HAS_DIGIT_RE = re.compile(r"\d")


def _strip_think(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        parts = re.split(r"</think>", cleaned, flags=re.IGNORECASE)
        cleaned = parts[-1]
    return cleaned.strip()


def _is_finite_number(val: object) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (OverflowError, ValueError):
        return False


def parse_verdict_json(response_text: str) -> tuple[dict[str, object] | None, str]:
    """Extract and validate the strict Turn-2 JSON verdict; return (verdict or None, failure reason or "ok")."""
    if not response_text or not response_text.strip():
        return None, "empty_response"

    cleaned = _strip_think(response_text)
    if not cleaned:
        return None, "empty_response"
    explicit = _EXPLICIT_JSON_FENCE_RE.findall(cleaned)
    matches = explicit if explicit else _FENCED_JSON_RE.findall(cleaned)
    raw = matches[-1] if matches else cleaned
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None, "invalid_json" if matches else "no_fenced_json"
    if not isinstance(parsed, dict):
        return None, "json_not_object"

    verdict = parsed.get("verdict")
    findings = parsed.get("findings")
    if verdict not in VALID_VERDICTS:
        return None, "bad_verdict"
    if not isinstance(findings, list):
        return None, "findings_not_list"
    if verdict == "CLEAN" and len(findings) != 0:
        return None, "clean_with_findings"
    if verdict == "ERROR_FOUND" and len(findings) == 0:
        return None, "error_without_findings"

    clean_findings: list[dict[str, object]] = []
    for item in findings:
        if not isinstance(item, dict):
            return None, "finding_not_object"
        etype = item.get("error_type")
        claim = item.get("claim_text")
        rep = item.get("reported_value")
        comp = item.get("computed_value")
        tol = item.get("tolerance")
        if etype not in VALID_ERROR_TYPES:
            return None, "bad_error_type"
        if not isinstance(claim, str) or not claim.strip():
            return None, "bad_claim_text"
        if not (_is_finite_number(rep) and _is_finite_number(comp) and _is_finite_number(tol)) or float(tol) < 0.0:
            return None, "non_numeric_values"
        clean_findings.append(
            {
                "error_type": etype,
                "claim_text": claim.strip(),
                "reported_value": float(rep),
                "computed_value": float(comp),
                "tolerance": float(tol),
            }
        )

    return {"verdict": verdict, "findings": clean_findings}, "ok"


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


_PARSE_CALLS = frozenset({"Decimal", "float", "int", "Fraction", "StringIO", "read_csv", "read_table", "read_fwf"})
_COMPUTE_CALLS = frozenset(
    {
        "sum", "fsum", "prod", "mean", "median", "stdev", "std", "var", "sf", "cdf", "ppf", "isf", "quantize",
        "ttest_ind", "ttest_ind_from_stats", "ttest_rel", "ttest_1samp", "chi2_contingency", "fisher_exact",
        "odds_ratio", "relative_risk", "chisquare", "mannwhitneyu", "wilcoxon", "linregress",
        "pearsonr", "spearmanr", "f_oneway", "binomtest", "cumsum", "diff", "isclose", "allclose",
    }
)
_ARITH_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> imported name for ``from m import x as y`` and ``import m as y`` (so ``D(...)`` is ``Decimal``)."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name.rsplit(".", 1)[-1]
    return aliases


def _callee_name(call: ast.Call, aliases: dict[str, str]) -> str:
    func = call.func
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    return aliases.get(name, name) if isinstance(func, ast.Name) else name


def _bindings(tree: ast.AST) -> dict[str, list[ast.AST]]:
    """Each simple name's assigned values, loop iterables and call-site arguments (for function parameters)."""
    out: dict[str, list[ast.AST]] = {}
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    # A class call binds its arguments to ``__init__``'s parameters after ``self``.
    constructors = {
        n.name: init
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef)
        for init in n.body
        if isinstance(init, ast.FunctionDef) and init.name == "__init__"
    }

    def bind(target: ast.AST, value: ast.AST) -> None:
        for name in ast.walk(target):
            # ``self.rows = rows`` binds the attribute name, so a later ``self.rows`` load carries the same data.
            if isinstance(name, ast.Name):
                out.setdefault(name.id, []).append(value)
            elif isinstance(name, ast.Attribute) and isinstance(name.ctx, ast.Store):
                out.setdefault(name.attr, []).append(value)

    fields = {
        n.name: [f.target.id for f in n.body if isinstance(f, ast.AnnAssign) and isinstance(f.target, ast.Name)]
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name not in constructors
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and fields.get(node.func.id):
            for field, arg in zip(fields[node.func.id], node.args, strict=False):
                out.setdefault(field, []).append(arg)
            for kw in node.keywords:
                if kw.arg is not None:
                    out.setdefault(kw.arg, []).append(kw.value)
    for fn in functions.values():
        for node in ast.walk(fn):
            if isinstance(node, ast.Return) and node.value is not None:
                out.setdefault(fn.name, []).append(node.value)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node.value is not None:
            bind(node.target, node.value)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            bind(node.target, node.iter)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id in functions or node.func.id in constructors):
            is_ctor = node.func.id in constructors
            fn_args = (constructors[node.func.id] if is_ctor else functions[node.func.id]).args
            params = [a.arg for a in [*fn_args.posonlyargs, *fn_args.args]][1 if is_ctor else 0 :]
            for param, arg in zip(params, node.args, strict=False):
                out.setdefault(param, []).append(arg)
            if fn_args.vararg is not None:
                out.setdefault(fn_args.vararg.arg, []).extend(node.args[len(params) :])
            for kw in node.keywords:
                if kw.arg is not None:
                    out.setdefault(kw.arg, []).append(kw.value)
    return out


def _is_map_parse_call(node: ast.Call, aliases: dict[str, str]) -> bool:
    if _callee_name(node, aliases) != "map" or len(node.args) < 2:
        return False
    fn = node.args[0]
    fn_name = aliases.get(fn.id, fn.id) if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
    return fn_name in _PARSE_CALLS


def _parse_input_string_ids(tree: ast.AST, bindings: dict[str, list[ast.AST]], aliases: dict[str, str]) -> set[int]:
    """ids of string constants that flow into a parsing call (``Decimal``, ``float``, ``StringIO``, ``read_csv``...):
    inside its arguments, the iterable of a loop or comprehension that parses, or a value bound to a name used there.
    A string pasted into the code but never parsed (``x = "<document>"``) does not count."""

    def contains_parse_call(node: ast.AST) -> bool:
        return any(
            isinstance(n, ast.Call) and (_callee_name(n, aliases) in _PARSE_CALLS or _is_map_parse_call(n, aliases))
            for n in ast.walk(node)
        )

    roots: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _callee_name(node, aliases) in _PARSE_CALLS:
            roots.extend([*node.args, *(kw.value for kw in node.keywords)])
        elif isinstance(node, ast.Call) and _is_map_parse_call(node, aliases):
            roots.extend(node.args[1:])
        elif isinstance(node, (ast.For, ast.AsyncFor)) and any(contains_parse_call(b) for b in node.body):
            roots.append(node.iter)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            elts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            if any(contains_parse_call(e) for e in elts):
                roots.extend(gen.iter for gen in node.generators)

    seen_names: set[str] = set()
    string_ids: set[int] = set()
    while roots:
        root = roots.pop()
        for n in ast.walk(root):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                string_ids.add(id(n))
            elif isinstance(n, (ast.Name, ast.Attribute)):
                ref = n.id if isinstance(n, ast.Name) else n.attr
                if ref not in seen_names:
                    seen_names.add(ref)
                    roots.extend(bindings.get(ref, []))
    return string_ids


class _CodeNumberVisitor(ast.NodeVisitor):
    """Extract numeric literals, and numbers inside parsed string literals, without USub double-counting."""

    def __init__(self, parsed_string_ids: set[int]) -> None:
        self.numbers: list[Decimal] = []
        self._parsed_string_ids = parsed_string_ids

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
            if id(node) in self._parsed_string_ids:
                self.numbers.extend(extract_nontrivial_numbers(val, csv_aware=True))
        elif _is_finite_number(val):
            try:
                dec = Decimal(str(val))
            except (InvalidOperation, ValueError):
                return
            if is_nontrivial_number(dec):
                self.numbers.append(dec)


def _has_grounded_computation(tree: ast.AST, bindings: dict[str, list[ast.AST]], aliases: dict[str, str], is_doc_number) -> bool:
    """Whether some arithmetic or statistical computation takes document data as an operand: a document number
    literal, a parsing call, or a name whose value (transitively) comes from one."""
    data_names: set[str] = set()

    def has_data(node: ast.AST) -> bool:
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id in data_names:
                return True
            if isinstance(n, ast.Attribute) and n.attr in data_names:
                return True
            if isinstance(n, ast.Call) and (_callee_name(n, aliases) in _PARSE_CALLS or _is_map_parse_call(n, aliases)):
                return True
            if isinstance(n, (ast.Constant, ast.UnaryOp)) and (val := _eval_unary_constant(n)) is not None and is_doc_number(val):
                return True
        return False

    changed = True
    while changed:
        changed = False
        for name, values in bindings.items():
            if name not in data_names and any(has_data(v) for v in values):
                data_names.add(name)
                changed = True

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, _ARITH_OPS) and (has_data(node.left) or has_data(node.right)):
            return True
        if isinstance(node, ast.AugAssign) and isinstance(node.op, _ARITH_OPS) and (has_data(node.target) or has_data(node.value)):
            return True
        if isinstance(node, ast.Call) and _callee_name(node, aliases) in _COMPUTE_CALLS and has_data(node):
            return True
    return False


def extract_ast_code_numbers(code: str) -> list[Decimal] | None:
    """Parse Python code via AST and return extracted non-trivial Decimal literals, or None on SyntaxError."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    visitor = _CodeNumberVisitor(_parse_input_string_ids(tree, _bindings(tree), _import_aliases(tree)))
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
    tree = ast.parse(code)
    if not _has_grounded_computation(
        tree,
        _bindings(tree),
        _import_aliases(tree),
        lambda val: is_nontrivial_number(val) and any(_numbers_match_with_scale(abs(val), d) for d in unique_mags),
    ):
        return {
            "grounded": False,
            "matched_count": 0,
            "required_count": required_count,
            "reason": "No arithmetic or statistical computation on document numbers",
        }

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
    """Match a predicted finding against a GT finding (or its alternative readings) under one consistent scale shift."""
    p_rep = float(pred["reported_value"])
    p_comp = float(pred["computed_value"])
    g_rep = float(gt["reported_value"])
    g_tol = float(gt.get("tolerance", 0.0))
    gt_type = str(gt.get("error_type", ""))

    targets = [(g_rep, float(gt["computed_value"]))]
    targets += [(g_rep, float(alt)) for alt in gt.get("alt_computed_values", []) or [] if _is_finite_number(alt)]
    targets += [
        (float(pair[0]), float(pair[1]))
        for pair in gt.get("alt_value_pairs", []) or []
        if len(pair) == 2 and _is_finite_number(pair[0]) and _is_finite_number(pair[1])
    ]

    if gt_type == "STAT_CONSISTENCY":
        if not (0.0 <= p_rep <= 1.0 and 0.0 <= p_comp <= 1.0):
            return False
        exponents: tuple[int, ...] = (0,)
    elif gt_type == "PERCENTAGE_OR_RATIO":
        exponents = _PCT_SCALE_EXPONENTS
    else:
        exponents = _SCALE_EXPONENTS
    for exp in exponents:
        mult = 10.0**exp
        sr, sc = p_rep * mult, p_comp * mult
        for t_rep, t_comp in targets:
            # A unit-scale GT pairs values ~1000x apart under a tolerance sized for the larger one; cap it so a
            # prediction of the smaller value cannot match the larger. Other types keep their stated tolerance.
            cap_tol = (
                gt_type == "UNIT_OR_SIGN"
                and abs(t_rep) > 0
                and abs(t_comp) > 0
                and max(abs(t_rep), abs(t_comp)) / min(abs(t_rep), abs(t_comp)) > 10.0
            )
            if _values_close(sr, t_rep, g_tol, cap_tol) and _values_close(sc, t_comp, g_tol, cap_tol):
                return True
            if gt_type in _SWAP_TOLERANT_TYPES and _values_close(sc, t_rep, g_tol, cap_tol) and _values_close(sr, t_comp, g_tol, cap_tol):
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
    parsed, format_error = parse_verdict_json(response_text)

    if parsed is None:
        return {
            "reward": -1.0,
            "format_valid": False,
            "format_error": format_error,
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
            "format_error": "ok",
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
            "format_error": "ok",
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
    recall = (tp / len(gt_findings)) if gt_findings else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if tp > 0 else 0.0
    extra_spurious = len(pred_findings) - tp

    reward = (-0.5 - 0.15 * extra_spurious) if tp == 0 else (0.2 + (0.7 * f1) + (0.1 * type_match) - (0.15 * extra_spurious))
    if not grounded:
        reward = min(0.0, reward - 0.4)
    reward = max(-1.0, min(1.0, round(reward, 6)))

    return {
        "reward": reward,
        "format_valid": True,
        "format_error": "ok",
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
