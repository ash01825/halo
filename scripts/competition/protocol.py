"""2-turn Python TIR prompt protocol, OpenAI tool schema, and parity row builder."""

import json
import re

SYSTEM_PROMPT = (
    "You are a forensic numerical and statistical auditor for SEC financial filings and clinical trials.\n"
    "Workflow:\n"
    "1. On Turn 1, inspect the excerpt and call `run_python` to verify all arithmetic sums, subtotals, "
    "parenthetical negatives (x) = -x, unit scales (thousands vs millions), percentages n (p%), and statistical "
    "tests (t, F, chi2, r, z vs p-value) using `decimal.Decimal` with half-ULP rounding bounds [x - 0.5*ulp, x + 0.5*ulp] "
    "and `scipy.stats`. Do not claim an error without checking rounding tolerances.\n"
    "2. After observing the Python output, state a brief conclusion and end with a single fenced ```json``` block:\n"
    '{"verdict": "CLEAN" | "ERROR_FOUND", "findings": [{"error_type": "ARITHMETIC_SUM" | '
    '"PERCENTAGE_OR_RATIO" | "UNIT_OR_SIGN" | "CROSS_TABLE" | "STAT_CONSISTENCY", '
    '"claim_text": "exact short quote", "reported_value": 0.0, "computed_value": 0.0, "tolerance": 0.0}]}\n'
    'Use "findings": [] when "verdict" is "CLEAN".'
)

TURN2_INSTRUCTION = (
    "Based solely on the document above and the exact Python stdout observed, output a concise explanation "
    "followed by the final fenced ```json``` verdict object."
)

RUN_PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": "Execute deterministic Python verification code (decimal, math, scipy.stats, numpy, pandas, io.StringIO).",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Self-contained Python verification script that prints computed numbers to stdout.",
                }
            },
            "required": ["code"],
        },
    },
}

_PYTHON_FENCE_RE = re.compile(r"```python\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_XML_PARAM_CODE_RE = re.compile(r"<parameter=code>\s*(.*?)\s*</parameter>", re.DOTALL | re.IGNORECASE)


def build_turn1_messages(document_text: str) -> list[dict[str, str]]:
    """Construct Turn-1 system + user messages for an audit document."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Audit the following excerpt for numerical or statistical errors:\n\n{document_text}"},
    ]


def build_parity_rows(items: list[dict[str, object]]) -> list[dict[str, object]]:
    """Build Halo-compatible (messages + tools JSON string) rows for vLLM<->Halo token parity."""
    tools_json = json.dumps([RUN_PYTHON_TOOL])
    rows: list[dict[str, object]] = []
    for item in items:
        rows.append(
            {
                "id": item["id"],
                "messages": build_turn1_messages(str(item["document_text"])),
                "tools": tools_json,
            }
        )
    return rows


def extract_tool_call_code(message: object) -> tuple[str | None, str | None, bool]:
    """Extract (code, tool_call_id, is_native_tool_call) from an OpenAI chat completion message."""
    tool_calls = getattr(message, "tool_calls", None) or []
    for tc in tool_calls:
        fn = getattr(tc, "function", None)
        if fn is None or getattr(fn, "name", None) != "run_python":
            continue
        raw_args = getattr(fn, "arguments", "") or ""
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            args = None
        if isinstance(args, dict) and isinstance(args.get("code"), str) and args["code"].strip():
            return args["code"], getattr(tc, "id", None), True

    content = getattr(message, "content", None) or ""
    m_xml = _XML_PARAM_CODE_RE.search(content)
    if m_xml and m_xml.group(1).strip():
        return m_xml.group(1), None, False
    m_py = _PYTHON_FENCE_RE.findall(content)
    if m_py and m_py[-1].strip():
        return m_py[-1], None, False
    return None, None, False
