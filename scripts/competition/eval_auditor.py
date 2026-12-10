"""Single-command 2-turn TIR evaluator for the Forensic Numerical & Statistical Auditor."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
from pathlib import Path

from openai import OpenAI

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

from scripts.competition.protocol import (
    RUN_PYTHON_TOOL,
    TURN2_INSTRUCTION,
    build_turn1_messages,
    extract_tool_call_code,
)
from scripts.competition.python_sandbox import run_python_sandbox
from scripts.competition.verifier import check_ast_grounding, score_audit_response

logger = logging.getLogger(__name__)


def load_eval_items(dataset_arg: str, filename: str = "audit_test.jsonl") -> list[dict[str, object]]:
    """Load audit eval items from a local JSONL path or HuggingFace dataset repo ID."""
    path = Path(dataset_arg)
    if not path.exists():
        if hf_hub_download is None:
            raise ImportError("huggingface_hub is required when loading a remote dataset repo")
        path = Path(hf_hub_download(repo_id=dataset_arg, filename=filename, repo_type="dataset"))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _format_exec_output(exec_result: dict[str, object]) -> str:
    stdout = str(exec_result.get("stdout") or "").strip()
    stderr = str(exec_result.get("stderr") or "").strip()
    exit_code = exec_result.get("exit_code")
    parts = [f"exit_code={exit_code}"]
    if stdout:
        parts.append(f"stdout:\n{stdout}")
    if stderr:
        parts.append(f"stderr:\n{stderr}")
    return "\n".join(parts)


def _assistant_history_msg(msg: object) -> dict[str, object]:
    """Convert OpenAI response message into a chat-completions history dict."""
    out: dict[str, object] = {"role": "assistant", "content": getattr(msg, "content", None) or ""}
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in tool_calls
        ]
    return out


def _append_user_turn(messages: list[dict[str, object]], content: str) -> None:
    """Append a user turn, merging into the trailing user turn when non-native tool output precedes it."""
    if messages and messages[-1].get("role") == "user":
        messages[-1]["content"] = f"{messages[-1]['content']}\n\n{content}"
    else:
        messages.append({"role": "user", "content": content})


def _evaluate_single_item(
    client: OpenAI,
    model: str,
    item: dict[str, object],
    seed: int,
    max_tokens: int,
) -> dict[str, object]:
    """Run Turn 1 (+1 bounded retry on traceback) -> Python sandbox -> Turn 2 adjudication."""
    doc_text = str(item["document_text"])
    messages: list[dict[str, object]] = build_turn1_messages(doc_text)
    exec_res: dict[str, object] = {
        "stdout": "",
        "stderr": "No tool call emitted",
        "exit_code": 1,
        "timed_out": False,
        "elapsed_ms": 0.0,
    }
    code: str | None = None
    is_native = False
    retried = False
    api_error: str | None = None
    turn1_fr: str | None = None
    turn1b_fr: str | None = None
    turn2_fr: str | None = None
    turn1_reasoning_chars = 0
    sub_max_tokens = min(max_tokens, 6144)

    try:
        resp1 = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[RUN_PYTHON_TOOL],
            tool_choice="auto",
            temperature=0.0,
            max_tokens=max_tokens,
            seed=seed,
        )
        turn1_fr = getattr(resp1.choices[0], "finish_reason", None)
        msg1 = resp1.choices[0].message
        turn1_reasoning_chars = len(getattr(msg1, "reasoning_content", None) or "")
        code, tool_call_id, is_native = extract_tool_call_code(msg1)

        if code is not None:
            exec_res = run_python_sandbox(code, timeout_sec=5.0)
            messages.append(_assistant_history_msg(msg1))
            tool_output = _format_exec_output(exec_res)
            if is_native and tool_call_id:
                messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": tool_output})
            else:
                _append_user_turn(messages, f"Python execution result:\n{tool_output}")

            # Bounded Turn 1b retry once if Turn 1 failed with a Python syntax/runtime error.
            if exec_res.get("exit_code") != 0:
                retried = True
                retry_msg = (
                    "Your Python script failed. Fix the error and re-run `run_python` once."
                    if is_native
                    else "Your Python script failed. Output a corrected ```python``` script."
                )
                _append_user_turn(messages, retry_msg)
                resp1b = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=[RUN_PYTHON_TOOL],
                    tool_choice="auto",
                    temperature=0.0,
                    max_tokens=sub_max_tokens,
                    seed=seed,
                )
                turn1b_fr = getattr(resp1b.choices[0], "finish_reason", None)
                msg1b = resp1b.choices[0].message
                code_b, tc_id_b, native_b = extract_tool_call_code(msg1b)
                if code_b is not None:
                    code = code_b
                    is_native = native_b
                    exec_res = run_python_sandbox(code, timeout_sec=5.0)
                    messages.append(_assistant_history_msg(msg1b))
                    tool_out_b = _format_exec_output(exec_res)
                    if native_b and tc_id_b:
                        messages.append({"role": "tool", "tool_call_id": tc_id_b, "content": tool_out_b})
                    else:
                        _append_user_turn(messages, f"Python execution result:\n{tool_out_b}")
                elif (getattr(msg1b, "content", None) or "").strip() or getattr(msg1b, "tool_calls", None):
                    messages.append(_assistant_history_msg(msg1b))
                elif messages and messages[-1].get("content") == retry_msg:
                    # Drop standalone empty retry prompt so roles keep alternating.
                    messages.pop()

            _append_user_turn(messages, TURN2_INSTRUCTION)
            resp2 = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=[RUN_PYTHON_TOOL],
                temperature=0.0,
                max_tokens=sub_max_tokens,
                seed=seed,
            )
            turn2_fr = getattr(resp2.choices[0], "finish_reason", None)
            turn2_text = getattr(resp2.choices[0].message, "content", None) or ""
        else:
            # Model skipped tool call and may have answered directly in Turn 1.
            turn2_text = getattr(msg1, "content", None) or ""
    except Exception as exc:
        logger.warning("API error on audit item %s: %s", item.get("id"), exc)
        api_error = str(exc)
        turn2_text = ""

    truncated = any(fr == "length" for fr in (turn1_fr, turn1b_fr, turn2_fr))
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
        "has_ulp_trap": bool(item["origin"] == "clean_ulp_trap" or item.get("metadata", {}).get("has_ulp_rounding_trap")),
        "native_tool_call": is_native,
        "retried": retried,
        "exec_exit_code": exec_res.get("exit_code"),
        "exec_ms": exec_res.get("elapsed_ms"),
        "turn1_finish_reason": turn1_fr,
        "turn1b_finish_reason": turn1b_fr,
        "turn2_finish_reason": turn2_fr,
        "truncated": truncated,
        "turn1_reasoning_chars": turn1_reasoning_chars,
        "turn2_preview": turn2_text[:250],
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
        # Micro-style finding precision/recall on ERROR_FOUND plus macro item F1.
        macro_f1 = (sum(float(r["f1"]) for r in err_sub) / len(err_sub)) if err_sub else 0.0
        clean_fp = (sum(1 for r in clean_sub if r["pred_verdict"] != "CLEAN") / len(clean_sub)) if clean_sub else 0.0
        return {
            "count": len(sub),
            "mean_reward": round(sum(float(r["reward"]) for r in sub) / len(sub), 4),
            "verdict_acc": round(sum(1 for r in sub if r["verdict_correct"]) / len(sub), 4),
            "error_macro_f1": round(macro_f1, 4),
            "clean_fp_rate": round(clean_fp, 4),
            "grounding_rate": round(sum(1 for r in sub if r["grounded"]) / len(sub), 4),
            "format_valid_rate": round(sum(1 for r in sub if r["format_valid"]) / len(sub), 4),
            "tp_findings": tp_sum,
            "spurious_findings": fp_sum,
            "fn_items": fn_sum,
        }

    ulp_clean = [r for r in rows if r["gt_verdict"] == "CLEAN" and r["has_ulp_trap"]]
    organic = [r for r in rows if str(r["origin"]).startswith("organic")]
    long_docs = [r for r in rows if r["length_bucket"] == "long"]

    truncated_count = sum(1 for r in rows if r.get("truncated"))
    summary: dict[str, object] = {
        "overall": _slice_stats(rows),
        "api_errors": sum(1 for r in rows if r.get("api_error")),
        "truncated_count": truncated_count,
        "truncated_rate": round(truncated_count / n, 4),
        "native_tool_call_rate": round(sum(1 for r in rows if r["native_tool_call"]) / n, 4),
        "retry_rate": round(sum(1 for r in rows if r["retried"]) / n, 4),
        "ulp_clean_trap_fp_rate": round(
            sum(1 for r in ulp_clean if r["pred_verdict"] != "CLEAN") / len(ulp_clean), 4
        )
        if ulp_clean
        else None,
        "ulp_clean_trap_count": len(ulp_clean),
        "organic_slice": _slice_stats(organic),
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
    max_tokens: int = 8192,
    out_json: Path | None = None,
) -> dict[str, object]:
    """Run full 2-turn TIR evaluation against an OpenAI-compatible vLLM endpoint."""
    items = load_eval_items(dataset)
    if max_items is not None:
        items = items[:max_items]

    client = OpenAI(base_url=base_url, api_key="EMPTY")
    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(_evaluate_single_item, client, model, item, seed, max_tokens) for item in items]
        for fut in as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: str(r["id"]))
    summary = summarize_results(results)
    payload = {"model": model, "dataset": dataset, "seed": seed, "summary": summary, "items": results}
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
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--out-json", type=Path, default=None)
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
        out_json=args.out_json,
    )
    logger.info("Audit eval summary: %s", json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
