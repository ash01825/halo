"""Generate and verifier-filter 2-turn TIR SFT trajectories using Nebius Token Factory."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from scripts.competition.protocol import (
    RUN_PYTHON_TOOL,
    SYSTEM_PROMPT,
    append_retry_instruction,
    append_tool_exchange,
    append_turn2_instruction,
    assistant_message,
    build_sft_row,
    build_turn1_messages,
    extract_tool_call_code,
    validate_tool_call_messages,
)
from scripts.competition.python_sandbox import run_python_sandbox
from scripts.competition.verifier import check_ast_grounding, score_audit_response

logger = logging.getLogger(__name__)

_TEACHER_STEERING_ADDENDUM = (
    "Additional methodological discipline (apply silently; never mention these rules):\n"
    "- Turn 1: Emit exactly ONE `run_python` call immediately. Do NOT compute sums or statistics mentally first.\n"
    "- Python style: Use `from decimal import Decimal` or `from decimal import Decimal as D` (never `D = Decimal`). "
    "Keep scripts compact using loops/tuples rather than repetitive boilerplate. "
    "Always print computed numbers to stdout (never print only 'ok' or 'done').\n"
    "- Multi-addend ULP rounding bounds: When summing k numbers displayed at step `ulp` (1 for integers, 0.1 for 1dp, "
    "0.01 for 2dp), each addend and the total can carry +-0.5*ulp rounding error, so the valid rounding tolerance is "
    "(k + 1) * 0.5 * ulp: compute lo = sum(x - 0.5*ulp), hi = sum(x + 0.5*ulp) and treat rep as valid when "
    "lo - 0.5*ulp <= rep <= hi + 0.5*ulp. Respect footnotes explaining rounding (e.g. unrounded EPS inputs).\n"
    "- Narrative/cross-table checks: Match each narrative figure to its exact corresponding line item row in the table "
    "(not merely the grand total), so reported_value and computed_value reflect the exact mismatched item.\n"
    "- Clinical n (p%) & Total sums: Check n (p%) against the column header N (allowing +-0.5 of displayed decimal "
    "place for benign rounding) and verify Total arm sums.\n"
    "- Clinical statistical tests: Verify explicit (t, F, chi2, r, z) + df against reported p using scipy.stats "
    "(two-sided, plus one-sided for t/z/r when ambiguous).\n"
    "- Turn 2: State a concise factual summary strictly from stdout (no extra tool calls), and end with one "
    "fenced ```json``` block matching the required schema."
)

_STEERING_LEAK_RE = re.compile(
    r"\b(?:teacher\s+prompt|steering\s+addendum|additional\s+methodological\s+discipline|"
    r"as\s+instructed\s+(?:above|by\s+the\s+prompt)|per\s+rule\s+\d+)\b",
    re.IGNORECASE,
)


def _reasoning_text(msg: object) -> str:
    """Read reasoning from either `reasoning_content` or `reasoning` (DeepSeek/vLLM)."""
    for attr in ("reasoning_content", "reasoning"):
        val = getattr(msg, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    extra = getattr(msg, "model_extra", None) or {}
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning"):
            val = extra.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _wire_tool_calls(msg: object) -> list[dict[str, object]]:
    return [
        {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
        for tc in getattr(msg, "tool_calls", None) or []
    ]


def _chat(
    client: OpenAI,
    model: str,
    messages: list[dict[str, object]],
    max_tokens: int,
    temperature: float,
    tool_choice: str = "auto",
    enable_thinking: bool = False,
) -> tuple[object, str | None, int]:
    kwargs: dict[str, object] = {
        "model": model,
        "messages": messages,
        "tools": [RUN_PYTHON_TOOL],
        "tool_choice": tool_choice,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if enable_thinking or "qwen" in model.lower():
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
    resp = client.chat.completions.create(**kwargs)
    choice = resp.choices[0]
    usage = getattr(resp, "usage", None)
    comp_toks = int(getattr(usage, "completion_tokens", 0) or 0)
    return choice.message, getattr(choice, "finish_reason", None), comp_toks


def _build_teacher_turn1_messages(doc_text: str) -> list[dict[str, object]]:
    msgs = build_turn1_messages(doc_text)
    msgs[0] = {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{_TEACHER_STEERING_ADDENDUM}"}
    return msgs


def _has_leaked_steering(*texts: str) -> bool:
    return any(_STEERING_LEAK_RE.search(t or "") for t in texts)


def generate_single_trajectory(
    client: OpenAI,
    item: dict[str, object],
    turn1_model: str,
    turn2_model: str,
    fallback_model: str = "",
    turn2_enable_thinking: bool = False,
    max_t1_tokens: int = 5120,
    max_t2_tokens: int = 2048,
    max_attempts: int = 3,
) -> tuple[dict[str, object] | None, dict[str, object]]:
    """Run up to `max_attempts` 2-turn TIR attempts and return (accepted_record_or_None, diagnostic)."""
    doc_text = str(item["document_text"])
    last_diag: dict[str, object] = {"id": item["id"], "accepted": False, "reject_reason": "uninitialized"}
    temps = (0.0, 0.4, 0.7)

    for attempt in range(1, max(1, max_attempts) + 1):
        temp = temps[min(attempt - 1, len(temps) - 1)]
        t1_m = fallback_model if (attempt > 1 and fallback_model) else turn1_model
        t2_m = fallback_model if (attempt > 1 and fallback_model) else turn2_model

        api_messages = _build_teacher_turn1_messages(doc_text)
        clean_messages = build_turn1_messages(doc_text)

        exec_res: dict[str, object] = {"stdout": "", "stderr": "No tool call emitted", "exit_code": 1}
        code: str | None = None
        native = False
        retried = False
        malformed_tool = False
        turn2_extra_call = False
        truncated = False
        t1_comp_toks = 0
        t2_comp_toks = 0
        turn2_text = ""
        turn2_reasoning = ""
        api_error: str | None = None

        try:
            msg1, fin1, t1_comp_toks = _chat(client, t1_m, api_messages, max_t1_tokens, temp, tool_choice="auto")
            truncated = truncated or (fin1 == "length")
            wire1 = _wire_tool_calls(msg1)
            code1, tc_id1, is_nat1 = extract_tool_call_code(msg1)
            if code1 is None and not wire1:
                last_diag = {
                    "id": item["id"],
                    "attempt": attempt,
                    "accepted": False,
                    "reject_reason": "no_turn1_tool_call",
                    "truncated": truncated,
                }
                continue

            native = is_nat1 and len(wire1) == 1
            asst1 = assistant_message(getattr(msg1, "content", None), wire1)
            if not native or code1 is None or validate_tool_call_messages([asst1]) is not None:
                last_diag = {
                    "id": item["id"],
                    "attempt": attempt,
                    "accepted": False,
                    "reject_reason": "malformed_turn1_tool_call",
                    "truncated": truncated,
                }
                continue
            code = code1
            exec_res = run_python_sandbox(code1, timeout_sec=5.0, max_output_bytes=4096)
            append_tool_exchange(api_messages, asst1, exec_res, tc_id1)
            append_tool_exchange(clean_messages, dict(asst1), exec_res, tc_id1)

            if exec_res.get("exit_code") != 0:
                retried = True
                append_retry_instruction(api_messages, native)
                append_retry_instruction(clean_messages, native)
                msg1b, fin1b, toks1b = _chat(
                    client, t1_m, api_messages, min(max_t1_tokens, 3072), temp, tool_choice="auto"
                )
                truncated = truncated or (fin1b == "length")
                t1_comp_toks += toks1b
                wire1b = _wire_tool_calls(msg1b)
                code_b, tc_id_b, is_nat_b = extract_tool_call_code(msg1b)
                if code_b is not None or wire1b:
                    asst1b = assistant_message(getattr(msg1b, "content", None), wire1b)
                    if not is_nat_b or code_b is None or len(wire1b) != 1 or validate_tool_call_messages([asst1b]) is not None:
                        malformed_tool = True
                    else:
                        res_b = run_python_sandbox(code_b, timeout_sec=5.0, max_output_bytes=4096)
                        append_tool_exchange(api_messages, asst1b, res_b, tc_id_b)
                        append_tool_exchange(clean_messages, dict(asst1b), res_b, tc_id_b)
                        exec_res = res_b
                        code = code_b
                elif (getattr(msg1b, "content", None) or "").strip():
                    asst1b_txt = assistant_message(getattr(msg1b, "content", None))
                    api_messages.append(asst1b_txt)
                    clean_messages.append(dict(asst1b_txt))

            append_turn2_instruction(api_messages)
            append_turn2_instruction(clean_messages)
            msg2, fin2, t2_comp_toks = _chat(
                client,
                t2_m,
                api_messages,
                max_t2_tokens,
                temp,
                tool_choice="none",
                enable_thinking=turn2_enable_thinking,
            )
            truncated = truncated or (fin2 == "length")
            turn2_extra_call = bool(_wire_tool_calls(msg2))
            turn2_text = (getattr(msg2, "content", None) or "").strip()
            turn2_reasoning = _reasoning_text(msg2)
        except Exception as exc:
            api_error = f"{type(exc).__name__}: {exc}"
            last_diag = {
                "id": item["id"],
                "attempt": attempt,
                "accepted": False,
                "reject_reason": "api_error",
                "api_error": api_error,
            }
            if attempt < max(1, max_attempts):
                time.sleep(min(2**attempt, 8))
            continue

        grounding = (
            check_ast_grounding(code, doc_text, exec_res)
            if code is not None
            else {"grounded": False, "matched_count": 0, "required_count": 3, "reason": "No Python code emitted"}
        )
        score = score_audit_response(turn2_text, item["ground_truth"], grounded=bool(grounding["grounded"]))

        reject_reason: str | None = None
        tc_msg_err = validate_tool_call_messages(clean_messages)
        if truncated:
            reject_reason = "truncated"
        elif malformed_tool:
            reject_reason = "malformed_turn1_tool_call"
        elif tc_msg_err is not None:
            reject_reason = f"malformed_tool_call:{tc_msg_err}"
        elif not native:
            reject_reason = "non_native_tool_call"
        elif turn2_extra_call:
            reject_reason = "turn2_extra_call"
        elif exec_res.get("exit_code") != 0:
            reject_reason = "exec_failed"
        elif not grounding["grounded"]:
            reject_reason = f"ungrounded:{grounding.get('reason')}"
        elif not score["format_valid"]:
            reject_reason = f"invalid_format:{score.get('format_error')}"
        elif float(score["reward"]) < 0.95:
            reject_reason = f"low_reward:{score['reward']}"
        elif _has_leaked_steering(turn2_text, turn2_reasoning):
            reject_reason = "leaked_steering"

        last_diag = {
            "id": item["id"],
            "source": item.get("source"),
            "origin": item.get("origin"),
            "wrapper": item.get("wrapper"),
            "attempt": attempt,
            "accepted": reject_reason is None,
            "reject_reason": reject_reason or "ok",
            "reward": score["reward"],
            "gt_verdict": score["gt_verdict"],
            "pred_verdict": score["pred_verdict"],
            "retried": retried,
            "t1_comp_tokens": t1_comp_toks,
            "t2_comp_tokens": t2_comp_toks,
            "turn2_reasoning_chars": len(turn2_reasoning),
        }

        if reject_reason is None:
            saved_reasoning = turn2_reasoning if (turn2_enable_thinking and turn2_reasoning) else None
            sft = build_sft_row(clean_messages, turn2_text, reasoning_content=saved_reasoning)
            accepted_row = {
                "id": item["id"],
                "source": item.get("source"),
                "origin": item.get("origin"),
                "wrapper": item.get("wrapper"),
                "length_bucket": item.get("length_bucket"),
                "split": item.get("split"),
                "metadata": item.get("metadata") or {},
                "messages": sft["messages"],
                "tools": sft["tools"],
                "reward": score["reward"],
                "t1_comp_tokens": t1_comp_toks,
                "t2_comp_tokens": t2_comp_toks,
                "retried": retried,
                "attempt": attempt,
                "teacher_turn1": t1_m,
                "teacher_turn2": t2_m,
            }
            return accepted_row, last_diag

    return None, last_diag


def _sanitize_jsonl(path: Path) -> None:
    """Drop any truncated/corrupt trailing JSONL line and guarantee trailing newline before appending."""
    if not path.exists():
        return
    raw = path.read_text(encoding="utf-8")
    if not raw:
        return
    clean_lines: list[str] = []
    dropped = 0
    for line in raw.split("\n"):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                clean_lines.append(json.dumps(obj, ensure_ascii=False))
            else:
                dropped += 1
        except json.JSONDecodeError:
            dropped += 1
    if dropped or not raw.endswith("\n"):
        if dropped:
            logger.warning("Sanitized %s: dropped %d corrupt/truncated line(s)", path, dropped)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text("\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8")
        os.replace(tmp, path)


def _load_existing_ids(paths: list[Path]) -> set[str]:
    seen: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict) or obj.get("reject_reason") == "api_error":
                    continue
                if obj.get("id") is not None:
                    seen.add(str(obj["id"]))
            except json.JSONDecodeError:
                continue
    return seen


def run_generation(
    input_jsonl: Path,
    out_jsonl: Path,
    rejected_jsonl: Path,
    summary_json: Path,
    base_url: str,
    turn1_model: str,
    turn2_model: str,
    fallback_model: str = "",
    turn2_enable_thinking: bool = False,
    max_t1_tokens: int = 5120,
    max_t2_tokens: int = 2048,
    max_attempts: int = 3,
    concurrency: int = 16,
    max_items: int | None = None,
    ids: list[str] | None = None,
    resume: bool = True,
) -> dict[str, object]:
    """Generate and verifier-filter SFT trajectories over an audit JSONL split."""
    os.environ.setdefault("AUDIT_SANDBOX_PYTHON", sys.executable)
    api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY environment variable is required.")

    items = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").split("\n") if line.strip()]
    if ids:
        wanted = set(ids)
        items = [r for r in items if str(r.get("id")) in wanted]
    if max_items is not None:
        items = items[:max_items]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rejected_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)

    if resume:
        _sanitize_jsonl(out_jsonl)
        _sanitize_jsonl(rejected_jsonl)
        already_done = _load_existing_ids([out_jsonl, rejected_jsonl])
    else:
        already_done = set()
        out_jsonl.write_text("", encoding="utf-8")
        rejected_jsonl.write_text("", encoding="utf-8")

    pending = [r for r in items if str(r.get("id")) not in already_done]
    logger.info("Total=%d, already_done=%d, pending=%d", len(items), len(already_done), len(pending))

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=180.0)
    write_lock = threading.Lock()
    new_accepted = 0
    new_rejected = 0

    with (
        out_jsonl.open("a", encoding="utf-8") as f_ok,
        rejected_jsonl.open("a", encoding="utf-8") as f_rej,
        ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool,
    ):
        futs = [
            pool.submit(
                generate_single_trajectory,
                client,
                item,
                turn1_model,
                turn2_model,
                fallback_model,
                turn2_enable_thinking,
                max_t1_tokens,
                max_t2_tokens,
                max_attempts,
            )
            for item in pending
        ]
        for idx, fut in enumerate(as_completed(futs), 1):
            accepted_row, diag = fut.result()
            with write_lock:
                if accepted_row is not None:
                    f_ok.write(json.dumps(accepted_row, ensure_ascii=False) + "\n")
                    f_ok.flush()
                    new_accepted += 1
                else:
                    f_rej.write(json.dumps(diag, ensure_ascii=False) + "\n")
                    f_rej.flush()
                    new_rejected += 1
            if idx % 25 == 0 or idx == len(pending):
                logger.info("Progress %d/%d (new_ok=%d, new_rej=%d)", idx, len(pending), new_accepted, new_rejected)

    ok_by_id: dict[str, dict[str, object]] = {}
    for line in out_jsonl.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        obj = json.loads(line)
        ok_by_id[str(obj.get("id"))] = obj
    rej_by_id: dict[str, dict[str, object]] = {}
    for line in rejected_jsonl.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        obj = json.loads(line)
        rid = str(obj.get("id"))
        if rid not in ok_by_id:
            rej_by_id[rid] = obj
    all_ok = list(ok_by_id.values())
    all_rej = list(rej_by_id.values())
    total_seen = len(all_ok) + len(all_rej)
    summary = {
        "input_jsonl": str(input_jsonl),
        "turn1_model": turn1_model,
        "turn2_model": turn2_model,
        "turn2_enable_thinking": turn2_enable_thinking,
        "total_processed": total_seen,
        "accepted_count": len(all_ok),
        "rejected_count": len(all_rej),
        "accept_rate": round(len(all_ok) / max(total_seen, 1), 4),
        "by_origin_accepted": dict(Counter(str(r.get("origin")) for r in all_ok)),
        "by_source_accepted": dict(Counter(str(r.get("source")) for r in all_ok)),
        "reject_reasons": dict(Counter(str(r.get("reject_reason")) for r in all_rej)),
        "avg_t1_comp_tokens": round(sum(int(r.get("t1_comp_tokens", 0)) for r in all_ok) / max(len(all_ok), 1), 1),
        "avg_t2_comp_tokens": round(sum(int(r.get("t2_comp_tokens", 0)) for r in all_ok) / max(len(all_ok), 1), 1),
        "max_t1_comp_tokens": max((int(r.get("t1_comp_tokens", 0)) for r in all_ok), default=0),
        "max_t2_comp_tokens": max((int(r.get("t2_comp_tokens", 0)) for r in all_ok), default=0),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Nebius SFT trajectory generation."""
    parser = argparse.ArgumentParser(description="Generate verifier-filtered 2-turn TIR SFT trajectories.")
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--rejected-jsonl", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--base-url", type=str, default="https://api.tokenfactory.nebius.com/v1/")
    parser.add_argument("--turn1-model", type=str, default="Qwen/Qwen3.8-27B")
    parser.add_argument("--turn2-model", type=str, default="Qwen/Qwen3.8-27B")
    parser.add_argument("--fallback-model", type=str, default="")
    parser.add_argument("--turn2-enable-thinking", action="store_true")
    parser.add_argument("--max-t1-tokens", type=int, default=5120)
    parser.add_argument("--max-t2-tokens", type=int, default=2048)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)
    return parser.parse_args()


def main() -> None:
    """Run SFT teacher trajectory generation CLI."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    rej = args.rejected_jsonl or args.out_jsonl.with_name(args.out_jsonl.stem + "_rejected.jsonl")
    summary_path = args.summary_json or args.out_jsonl.with_name(args.out_jsonl.stem + "_summary.json")
    summary = run_generation(
        input_jsonl=args.input_jsonl,
        out_jsonl=args.out_jsonl,
        rejected_jsonl=rej,
        summary_json=summary_path,
        base_url=args.base_url,
        turn1_model=args.turn1_model,
        turn2_model=args.turn2_model,
        fallback_model=args.fallback_model,
        turn2_enable_thinking=args.turn2_enable_thinking,
        max_t1_tokens=args.max_t1_tokens,
        max_t2_tokens=args.max_t2_tokens,
        max_attempts=args.max_attempts,
        concurrency=args.concurrency,
        max_items=args.max_items,
        ids=args.ids,
        resume=args.resume,
    )
    logger.info("Generation summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
