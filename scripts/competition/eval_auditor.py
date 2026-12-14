"""Single-command 2-turn TIR evaluator for the Forensic Numerical & Statistical Auditor."""

import argparse
import json
import logging
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

if len(Path(__file__).resolve().parents) > 2:
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

from scripts.competition.protocol import (  # noqa: E402
    MISSING_CODE_RESULT,
    RUN_PYTHON_TOOL,
    append_retry_instruction,
    append_tool_exchange,
    append_turn2_instruction,
    assistant_message,
    build_turn1_messages,
    extract_tool_call_code,
)
from scripts.competition.python_sandbox import run_python_sandbox  # noqa: E402
from scripts.competition.verifier import check_ast_grounding, parse_verdict_json, score_audit_response  # noqa: E402

logger = logging.getLogger(__name__)


def load_eval_items(dataset_arg: str, filename: str = "audit_test.jsonl") -> list[dict[str, object]]:
    """Load audit eval items from a local JSONL path or HuggingFace dataset repo ID."""
    path = Path(dataset_arg)
    if not path.exists():
        if hf_hub_download is None:
            raise ImportError("huggingface_hub is required when loading a remote dataset repo")
        path = Path(hf_hub_download(repo_id=dataset_arg, filename=filename, repo_type="dataset"))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _reasoning_text(msg: object) -> str:
    """vLLM answers ``reasoning``, SGLang and older servers ``reasoning_content``."""
    return str(getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or "")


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
    seed: int,
    stage: str,
    log: list[dict[str, object]],
    tool_choice: str = "auto",
    enable_thinking: bool = False,
) -> object:
    """One chat completion; omits tools when ``tool_choice=='none'`` so vLLM won't return empty final content."""
    kwargs: dict[str, object] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
    }
    if tool_choice != "none":
        kwargs["tools"] = [RUN_PYTHON_TOOL]
        kwargs["tool_choice"] = tool_choice
    resp = client.chat.completions.create(**kwargs)
    msg = resp.choices[0].message
    log.append(
        {
            "stage": stage,
            "finish_reason": getattr(resp.choices[0], "finish_reason", None),
            "content": getattr(msg, "content", None) or "",
            "reasoning": _reasoning_text(msg),
            "tool_calls": _wire_tool_calls(msg),
        }
    )
    return msg


def _run_tool_turn(
    messages: list[dict[str, object]], msg: object, native_only: bool = False
) -> tuple[str | None, dict[str, object] | None, bool]:
    """Execute the turn's run_python call (native, or fenced unless ``native_only``) and append the exchange.
    Returns (code, result, is_native); result is None when the turn made no tool attempt. A native call without
    usable code gets an error tool result, so the bounded retry can fix it instead of the row scoring as empty."""
    wire_calls = _wire_tool_calls(msg)
    if native_only and not wire_calls:
        return None, None, False
    code, tool_call_id, is_native = extract_tool_call_code(msg)
    if code is None and not wire_calls:
        return None, None, False
    exec_res = run_python_sandbox(code, timeout_sec=5.0) if code is not None else MISSING_CODE_RESULT
    append_tool_exchange(messages, assistant_message(getattr(msg, "content", None), wire_calls), exec_res, tool_call_id)
    return code, exec_res, is_native or bool(wire_calls)


def _evaluate_single_item(
    client: OpenAI,
    model: str,
    item: dict[str, object],
    seed: int,
    max_tokens: int,
    turn2_max_tokens: int,
    enable_thinking: bool = False,
) -> dict[str, object]:
    """Turn 1 (+1 bounded retry on a failed run) -> sandbox -> Turn 2 (+1 executed extra call, then tool_choice=none)."""
    doc_text = str(item["document_text"])
    messages: list[dict[str, object]] = build_turn1_messages(doc_text)
    log: list[dict[str, object]] = []
    exec_res: dict[str, object] = {"stdout": "", "stderr": "No tool call emitted", "exit_code": 1, "timed_out": False, "elapsed_ms": 0.0}
    code: str | None = None
    native = False
    retried = False
    turn2_extra_call = False
    api_error: str | None = None

    try:
        msg1 = _chat(client, model, messages, max_tokens, seed, "turn1", log, enable_thinking=enable_thinking)
        code, tool_res, native = _run_tool_turn(messages, msg1)
        if tool_res is None:
            # No tool attempt: the model answered directly in Turn 1.
            turn2_text = log[-1]["content"]
        else:
            exec_res = tool_res
            if exec_res.get("exit_code") != 0:
                retried = True
                append_retry_instruction(messages, native)
                msg1b = _chat(
                    client, model, messages, turn2_max_tokens, seed, "turn1b", log, enable_thinking=enable_thinking
                )
                code_b, res_b, native_b = _run_tool_turn(messages, msg1b)
                if res_b is not None:
                    if code_b is not None:
                        code, exec_res, native = code_b, res_b, native_b
                elif log[-1]["content"].strip():
                    messages.append(assistant_message(log[-1]["content"]))
            append_turn2_instruction(messages)
            msg2 = _chat(
                client, model, messages, turn2_max_tokens, seed, "turn2", log, enable_thinking=enable_thinking
            )
            code2, res2, native2 = _run_tool_turn(messages, msg2, native_only=True)
            turn2_text = log[-1]["content"]
            if res2 is not None:
                turn2_extra_call = True
                if code2 is not None and res2.get("exit_code") == 0 and (
                    code is None
                    or exec_res.get("exit_code") != 0
                    or not check_ast_grounding(code, doc_text, exec_res)["grounded"]
                ):
                    code, exec_res, native = code2, res2, native2
                append_turn2_instruction(messages)
                _chat(
                    client,
                    model,
                    messages,
                    turn2_max_tokens,
                    seed,
                    "turn2_final",
                    log,
                    tool_choice="none",
                    enable_thinking=enable_thinking,
                )
                # Keep a verdict the Turn-2 reply already gave beside its extra call if the final answer has none.
                if parse_verdict_json(log[-1]["content"])[0] is not None or parse_verdict_json(turn2_text)[0] is None:
                    turn2_text = log[-1]["content"]
    except Exception as exc:
        logger.warning("API error on audit item %s: %s", item.get("id"), exc)
        api_error = str(exc)
        turn2_text = ""

    finish = {entry["stage"]: entry["finish_reason"] for entry in log}
    grounding = (
        check_ast_grounding(code, doc_text, exec_res)
        if code is not None
        else {"grounded": False, "matched_count": 0, "required_count": 3, "reason": "No Python code emitted"}
    )
    score = score_audit_response(turn2_text, item["ground_truth"], grounded=bool(grounding["grounded"]))

    return {
        "id": item["id"],
        "source": item["source"],
        "origin": item["origin"],
        "wrapper": item["wrapper"],
        "length_bucket": item["length_bucket"],
        "has_ulp_trap": bool(item["origin"] == "clean_ulp_trap" or (item.get("metadata") or {}).get("has_ulp_rounding_trap")),
        "native_tool_call": native,
        "retried": retried,
        "turn2_extra_call": turn2_extra_call,
        "exec_exit_code": exec_res.get("exit_code"),
        "exec_ms": exec_res.get("elapsed_ms"),
        "turn1_finish_reason": finish.get("turn1"),
        "turn1b_finish_reason": finish.get("turn1b"),
        "turn2_finish_reason": finish.get("turn2_final", finish.get("turn2")),
        "truncated": any(entry["finish_reason"] == "length" for entry in log),
        "turn1_reasoning_chars": len(log[0]["reasoning"]) if log else 0,
        "turn2_text": turn2_text,
        "code": code,
        "exec_stdout": exec_res.get("stdout"),
        "turns": log,
        "api_error": api_error,
        "grounding": grounding,
        **score,
    }


def summarize_results(rows: list[dict[str, object]]) -> dict[str, object]:
    """Compute aggregate and slice metrics across evaluated items."""
    n = len(rows)
    if n == 0:
        return {"count": 0}

    def _slice_stats(sub: list[dict[str, object]]) -> dict[str, float | int]:
        if not sub:
            return {"count": 0}
        err_sub = [r for r in sub if r["gt_verdict"] == "ERROR_FOUND"]
        clean_sub = [r for r in sub if r["gt_verdict"] == "CLEAN"]
        tp_sum = sum(int(r["tp"]) for r in err_sub)
        fp_sum = sum(int(r["extra_spurious"]) for r in err_sub)
        fn_sum = sum(1 for r in err_sub if r["pred_verdict"] != "ERROR_FOUND")
        err_valid = [r for r in err_sub if r["format_valid"]]
        clean_valid = [r for r in clean_sub if r["format_valid"]]
        # Macro item F1 over all ERROR_FOUND items (invalid rows score 0) and over format-valid ones only.
        macro_f1 = (sum(float(r["f1"]) for r in err_sub) / len(err_sub)) if err_sub else 0.0
        macro_f1_valid = (sum(float(r["f1"]) for r in err_valid) / len(err_valid)) if err_valid else 0.0
        # A false positive is an ERROR_FOUND verdict on a CLEAN item; an invalid answer is counted separately.
        clean_fp = (sum(1 for r in clean_sub if r["pred_verdict"] == "ERROR_FOUND") / len(clean_sub)) if clean_sub else 0.0
        clean_fp_valid = (sum(1 for r in clean_valid if r["pred_verdict"] == "ERROR_FOUND") / len(clean_valid)) if clean_valid else 0.0
        return {
            "count": len(sub),
            "mean_reward": round(sum(float(r["reward"]) for r in sub) / len(sub), 4),
            "verdict_acc": round(sum(1 for r in sub if r["verdict_correct"]) / len(sub), 4),
            "error_macro_f1": round(macro_f1, 4),
            "error_macro_f1_format_valid": round(macro_f1_valid, 4),
            "clean_fp_rate": round(clean_fp, 4),
            "clean_fp_rate_format_valid": round(clean_fp_valid, 4),
            "invalid_rate": round(sum(1 for r in sub if not r["format_valid"]) / len(sub), 4),
            "grounding_rate": round(sum(1 for r in sub if r["grounded"]) / len(sub), 4),
            "format_valid_rate": round(sum(1 for r in sub if r["format_valid"]) / len(sub), 4),
            "tp_findings": tp_sum,
            "spurious_findings": fp_sum,
            "fn_items": fn_sum,
        }

    ulp_clean = [r for r in rows if r["gt_verdict"] == "CLEAN" and r["has_ulp_trap"]]
    organic = [r for r in rows if str(r["origin"]).startswith("organic")]
    organic_manual = [r for r in rows if r["origin"] == "organic_verified_manual"]
    long_docs = [r for r in rows if r["length_bucket"] == "long"]

    truncated_count = sum(1 for r in rows if r.get("truncated"))
    summary: dict[str, object] = {
        "overall": _slice_stats(rows),
        "api_errors": sum(1 for r in rows if r.get("api_error")),
        "truncated_count": truncated_count,
        "truncated_rate": round(truncated_count / n, 4),
        "native_tool_call_rate": round(sum(1 for r in rows if r["native_tool_call"]) / n, 4),
        "retry_rate": round(sum(1 for r in rows if r["retried"]) / n, 4),
        "turn2_extra_call_rate": round(sum(1 for r in rows if r["turn2_extra_call"]) / n, 4),
        "format_errors": dict(Counter(str(r["format_error"]) for r in rows if not r["format_valid"])),
        "ulp_clean_trap_fp_rate": round(sum(1 for r in ulp_clean if r["pred_verdict"] == "ERROR_FOUND") / len(ulp_clean), 4)
        if ulp_clean
        else None,
        "ulp_clean_trap_invalid_rate": round(sum(1 for r in ulp_clean if not r["format_valid"]) / len(ulp_clean), 4)
        if ulp_clean
        else None,
        "ulp_clean_trap_count": len(ulp_clean),
        "organic_slice": _slice_stats(organic),
        "organic_verified_manual_slice": _slice_stats(organic_manual),
        "long_context_slice": _slice_stats(long_docs),
        "by_source": {s: _slice_stats([r for r in rows if r["source"] == s]) for s in sorted({str(r["source"]) for r in rows})},
        "by_wrapper": {w: _slice_stats([r for r in rows if r["wrapper"] == w]) for w in sorted({str(r["wrapper"]) for r in rows})},
    }
    return summary


def run_eval(
    base_url: str,
    model: str,
    dataset: str,
    seed: int = 42,
    max_items: int | None = None,
    concurrency: int = 8,
    max_tokens: int = 16384,
    turn2_max_tokens: int = 16384,
    out_json: Path | None = None,
    enable_thinking: bool = False,
) -> dict[str, object]:
    """Run full 2-turn TIR evaluation against an OpenAI-compatible vLLM endpoint."""
    items = load_eval_items(dataset)
    if max_items is not None:
        items = items[:max_items]

    client = OpenAI(base_url=base_url, api_key="EMPTY")
    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [
            pool.submit(_evaluate_single_item, client, model, item, seed, max_tokens, turn2_max_tokens, enable_thinking)
            for item in items
        ]
        for fut in as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: str(r["id"]))
    summary = summarize_results(results)
    payload = {
        "model": model,
        "dataset": dataset,
        "seed": seed,
        "enable_thinking": enable_thinking,
        "summary": summary,
        "items": results,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for auditor evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Forensic Numerical & Statistical Auditor.")
    parser.add_argument("--base-url", "--base_url", dest="base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True, help="Local JSONL path or HF dataset repo ID.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=16384, help="Turn-1 generation budget.")
    parser.add_argument("--turn2-max-tokens", type=int, default=16384, help="Budget for the retry and Turn-2 calls.")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--enable-thinking", action="store_true", help="Pass enable_thinking=True instead of False.")
    return parser.parse_args()


def main() -> None:
    """Run auditor evaluation CLI."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    payload = run_eval(
        base_url=args.base_url,
        model=args.model,
        dataset=args.dataset,
        seed=args.seed,
        max_items=args.max_items,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        turn2_max_tokens=args.turn2_max_tokens,
        out_json=args.out_json,
        enable_thinking=args.enable_thinking,
    )
    logger.info("Audit eval summary: %s", json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
