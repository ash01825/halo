"""2-turn Python TIR protocol: prompts, tool schema, and the one message builder eval and SFT trajectories share."""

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
RETRY_INSTRUCTION_NATIVE = "Your Python script failed. Fix the error and re-run `run_python` once."
RETRY_INSTRUCTION_TEXT = "Your Python script failed. Output a corrected ```python``` script."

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
TOOLS_JSON = json.dumps([RUN_PYTHON_TOOL])

MISSING_CODE_RESULT = {
    "stdout": "",
    "stderr": "run_python requires a non-empty string `code` argument; no code was executed.",
    "exit_code": 1,
    "timed_out": False,
    "elapsed_ms": 0.0,
}
_EXTRA_CALL_RESULT = {
    "stdout": "",
    "stderr": "Only one run_python call per turn is executed; this call was skipped.",
    "exit_code": 1,
    "timed_out": False,
    "elapsed_ms": 0.0,
}

_PYTHON_FENCE_RE = re.compile(r"```python\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_XML_PARAM_CODE_RE = re.compile(r"<parameter=code>\s*(.*?)\s*</parameter>", re.DOTALL | re.IGNORECASE)


def build_turn1_messages(document_text: str) -> list[dict[str, object]]:
    """Construct Turn-1 system + user messages for an audit document."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Audit the following excerpt for numerical or statistical errors:\n\n{document_text}"},
    ]


def format_exec_output(exec_result: dict[str, object]) -> str:
    """Render a sandbox result as the tool-turn text the model reads."""
    stdout = str(exec_result.get("stdout") or "").strip()
    stderr = str(exec_result.get("stderr") or "").strip()
    parts = [f"exit_code={exec_result.get('exit_code')}"]
    if stdout:
        parts.append(f"stdout:\n{stdout}")
    if stderr:
        parts.append(f"stderr:\n{stderr}")
    return "\n".join(parts)


def append_user_turn(messages: list[dict[str, object]], content: str) -> None:
    """Append a user turn, merging into a trailing user turn (non-native tool output) so roles keep alternating."""
    if messages and messages[-1].get("role") == "user":
        messages[-1]["content"] = f"{messages[-1]['content']}\n\n{content}"
    else:
        messages.append({"role": "user", "content": content})


def assistant_message(
    content: str | None,
    tool_calls: list[dict[str, object]] | None = None,
    reasoning_content: str | None = None,
) -> dict[str, object]:
    """An assistant history turn: its visible content and, for a native call, wire-form tool calls."""
    out: dict[str, object] = {"role": "assistant", "content": content or ""}
    if reasoning_content:
        out["reasoning_content"] = reasoning_content
    if tool_calls:
        out["tool_calls"] = tool_calls
    return out


def append_tool_exchange(
    messages: list[dict[str, object]],
    assistant: dict[str, object],
    exec_result: dict[str, object],
    tool_call_id: str | None,
) -> None:
    """Append the assistant turn and its tool result: a ``tool`` turn per native call (the executed one gets the
    sandbox output, any other call an error), else a user turn carrying the output of fenced code."""
    messages.append(assistant)
    calls = assistant.get("tool_calls") or []
    if not calls:
        append_user_turn(messages, f"Python execution result:\n{format_exec_output(exec_result)}")
        return
    executed_id = tool_call_id if tool_call_id is not None else calls[0]["id"]
    for call in calls:
        result = exec_result if call["id"] == executed_id else _EXTRA_CALL_RESULT
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": format_exec_output(result)})


def append_retry_instruction(messages: list[dict[str, object]], is_native: bool) -> None:
    """Ask once for a corrected script after a failed run (the bounded Turn-1b retry)."""
    append_user_turn(messages, RETRY_INSTRUCTION_NATIVE if is_native else RETRY_INSTRUCTION_TEXT)


def append_turn2_instruction(messages: list[dict[str, object]]) -> None:
    """Ask for the final adjudication after the tool output."""
    append_user_turn(messages, TURN2_INSTRUCTION)


def build_sft_row(
    messages: list[dict[str, object]],
    final_answer: str,
    reasoning_content: str | None = None,
) -> dict[str, object]:
    """A Stage-1 SFT row from the exact message list the evaluator sent at Turn 2, plus the final answer."""
    return {"messages": [*messages, assistant_message(final_answer, reasoning_content=reasoning_content)], "tools": TOOLS_JSON}


def build_parity_rows(items: list[dict[str, object]]) -> list[dict[str, object]]:
    """vLLM<->Halo token-parity rows: each item's Turn-1 prompt, plus multi-turn Turn-2 prompts built by the shared
    builders for the first items (native success, failed run + retry, and an extra Turn-2 call)."""
    rows: list[dict[str, object]] = []
    for item in items:
        rows.append({"id": item["id"], "kind": "turn1", "messages": build_turn1_messages(str(item["document_text"])), "tools": TOOLS_JSON})

    def call(call_id: str, code: str) -> list[dict[str, object]]:
        return [{"id": call_id, "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": code})}}]

    ok_code = 'from decimal import Decimal\nprint(Decimal("14.2") + Decimal("15.3"))'
    ok_result = {"stdout": "29.5\n", "stderr": "", "exit_code": 0}
    bad_result = {"stdout": "", "stderr": "Traceback (most recent call last):\nNameError: name 'Decmal' is not defined", "exit_code": 1}
    for idx, item in enumerate(items[:3]):
        messages = build_turn1_messages(str(item["document_text"]))
        if idx == 1:
            append_tool_exchange(messages, assistant_message("", call("call_a", "print(Decmal('1'))")), bad_result, "call_a")
            append_retry_instruction(messages, is_native=True)
        append_tool_exchange(messages, assistant_message("", call("call_b", ok_code)), ok_result, "call_b")
        append_turn2_instruction(messages)
        if idx == 2:
            append_tool_exchange(messages, assistant_message("", call("call_c", ok_code)), ok_result, "call_c")
        rows.append({"id": f"{item['id']}__multiturn", "kind": "multiturn", "messages": messages, "tools": TOOLS_JSON})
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


def validate_tool_call_messages(messages: list[dict[str, object]]) -> str | None:
    """Return None if every assistant tool call in `messages` is valid single-call `run_python`, else an error tag."""
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return "message_not_dict"
        role = msg.get("role")
        if role == "tool":
            if MISSING_CODE_RESULT["stderr"] in str(msg.get("content") or ""):
                return "missing_code_tool_result"
            continue
        if role != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if not tcs:
            continue
        if len(messages) >= 2 and idx == len(messages) - 1:
            return "final_assistant_has_tool_calls"
        if not isinstance(tcs, list) or len(tcs) != 1:
            return "expected_single_tool_call"
        tc = tcs[0]
        if not isinstance(tc, dict) or tc.get("type") != "function":
            return "bad_tool_call_type"
        fn = tc.get("function")
        if not isinstance(fn, dict) or fn.get("name") != "run_python":
            return "bad_tool_name"
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                return "bad_tool_args_json"
        else:
            args = raw_args
        if not isinstance(args, dict) or set(args.keys()) != {"code"}:
            return "bad_tool_args_keys"
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            return "empty_tool_code"
    return None


def messages_for_template(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    """Convert OpenAI wire-form string tool_call arguments into dicts for Jinja chat templates."""
    out: list[dict[str, object]] = []
    for msg in messages:
        calls = msg.get("tool_calls")
        if not isinstance(calls, list) or not calls:
            out.append(msg)
            continue
        parsed_calls: list[dict[str, object]] = []
        for tc in calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                raw = fn["arguments"]
                try:
                    parsed_args = json.loads(raw) if raw.strip() else {}
                except json.JSONDecodeError:
                    parsed_args = {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
                parsed_calls.append({**tc, "function": {**fn, "arguments": parsed_args}})
            else:
                parsed_calls.append(tc)
        out.append({**msg, "tool_calls": parsed_calls})
    return out
