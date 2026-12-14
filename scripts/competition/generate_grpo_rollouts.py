"""Generate Factorized Stage-2 Offline GRPO rollouts (Turn-1 codegen, Turn-2 adjudication, mixed-mode replay)."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

if len(Path(__file__).resolve().parents) > 2:
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None

from scripts.competition.eval_retention import grade_gsm8k_response, grade_ifeval_response  # noqa: E402
from scripts.competition.protocol import (  # noqa: E402
    RUN_PYTHON_TOOL,
    TOOLS_JSON,
    append_tool_exchange,
    append_turn2_instruction,
    assistant_message,
    build_turn1_messages,
    extract_tool_call_code,
    messages_for_template,
)
from scripts.competition.python_sandbox import run_python_sandbox  # noqa: E402
from scripts.competition.verifier import check_ast_grounding, score_audit_response  # noqa: E402

logger = logging.getLogger(__name__)

_IFEVAL_EVAL_OFFSET = 200
_PROTECTED_ORIGINS = frozenset({"clean_ulp_trap", "clean_trap", "organic_verified_auto"})
_WS_TRAIL_RE = re.compile(r"[ \t]+$", re.MULTILINE)


def normalize_stdout(stdout: str) -> str:
    """Normalize stdout for Turn-1 execution deduplication."""
    cleaned = str(stdout or "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _WS_TRAIL_RE.sub("", cleaned)
    return cleaned.strip()


def _reasoning_text(msg: object) -> str:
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
    out: list[dict[str, object]] = []
    for tc in getattr(msg, "tool_calls", None) or []:
        fn = getattr(tc, "function", None)
        if fn is None:
            continue
        out.append(
            {
                "id": getattr(tc, "id", None) or "call_0",
                "type": "function",
                "function": {"name": getattr(fn, "name", ""), "arguments": getattr(fn, "arguments", "") or ""},
            }
        )
    return out


def _is_valid_tool_call_args(raw_args: object) -> bool:
    """Return True iff wire-form tool_call arguments parse into a JSON object dict (or empty/whitespace)."""
    if isinstance(raw_args, dict):
        return True
    if not isinstance(raw_args, str):
        return False
    if not raw_args.strip():
        return True
    try:
        return isinstance(json.loads(raw_args), dict)
    except json.JSONDecodeError:
        return False


def _count_prompt_tokens(
    tokenizer: object | None,
    messages: list[dict[str, object]],
    tools_json: str | None,
    char_proxy_limit: int = 44000,
) -> int:
    if tokenizer is None:
        total_chars = len(tools_json or "") + sum(len(str(m.get("content") or "")) for m in messages)
        return total_chars // 3 if total_chars > char_proxy_limit else total_chars // 4
    kwargs: dict[str, object] = {"tokenize": False, "add_generation_prompt": True}
    if tools_json:
        kwargs["tools"] = json.loads(tools_json)
    rendered = tokenizer.apply_chat_template(messages_for_template(messages), **kwargs)
    return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def select_audit_prompts(
    items: list[dict[str, object]],
    *,
    max_prompts: int = 900,
    max_prompt_tokens: int = 12288,
    tokenizer: object | None = None,
    pmc_target_share: float = 0.50,
    seed: int = 42,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Filter prompts by exact token budget and balance protected traps, organic items, and ~50% PMC."""
    rng = random.Random(seed)
    eligible: list[dict[str, object]] = []
    dropped_length = 0
    for item in items:
        msgs = build_turn1_messages(str(item["document_text"]))
        n_toks = _count_prompt_tokens(tokenizer, msgs, TOOLS_JSON)
        if n_toks > max_prompt_tokens:
            dropped_length += 1
            continue
        eligible.append(item)

    if max_prompts <= 0 or len(eligible) <= max_prompts:
        selected = list(eligible)
    else:
        protected = [it for it in eligible if str(it.get("origin") or "") in _PROTECTED_ORIGINS]
        rest = [it for it in eligible if str(it.get("origin") or "") not in _PROTECTED_ORIGINS]
        rng.shuffle(protected)
        if len(protected) >= max_prompts:
            selected = protected[:max_prompts]
        else:
            selected = list(protected)
            remaining = max_prompts - len(selected)
            pmc_rest = [it for it in rest if str(it.get("source") or "") == "pmc_oa"]
            sec_rest = [it for it in rest if str(it.get("source") or "") != "pmc_oa"]
            rng.shuffle(pmc_rest)
            rng.shuffle(sec_rest)

            pmc_already = sum(1 for it in selected if str(it.get("source") or "") == "pmc_oa")
            target_total_pmc = round(max_prompts * pmc_target_share)
            need_pmc = max(0, min(remaining, target_total_pmc - pmc_already, len(pmc_rest)))
            chosen_pmc = pmc_rest[:need_pmc]
            need_sec = min(remaining - len(chosen_pmc), len(sec_rest))
            chosen_sec = sec_rest[:need_sec]
            leftover = remaining - len(chosen_pmc) - len(chosen_sec)
            extra_pool = pmc_rest[need_pmc:] + sec_rest[need_sec:]
            selected.extend(chosen_pmc)
            selected.extend(chosen_sec)
            if leftover > 0:
                selected.extend(extra_pool[:leftover])

    for it in selected:
        msgs = build_turn1_messages(str(it["document_text"]))
        if _count_prompt_tokens(tokenizer, msgs, TOOLS_JSON) > max_prompt_tokens:
            raise AssertionError(f"Selected prompt {it.get('id')} exceeded max_prompt_tokens={max_prompt_tokens}")

    stats = {
        "input_total": len(items),
        "dropped_length": dropped_length,
        "selected_total": len(selected),
        "selected_pmc": sum(1 for it in selected if str(it.get("source") or "") == "pmc_oa"),
        "selected_sec": sum(1 for it in selected if str(it.get("source") or "") == "sec_edgar"),
        "selected_protected": sum(1 for it in selected if str(it.get("origin") or "") in _PROTECTED_ORIGINS),
    }
    return selected, stats


def _sample_completions(
    client: OpenAI,
    model: str,
    messages: list[dict[str, object]],
    *,
    n: int,
    temperature: float,
    max_tokens: int,
    seed: int,
    enable_thinking: bool,
    with_tools: bool,
) -> list[tuple[object, str]]:
    kwargs: dict[str, object] = {
        "model": model,
        "messages": messages,
        "n": n,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
    }
    if with_tools:
        kwargs["tools"] = [RUN_PYTHON_TOOL]
        kwargs["tool_choice"] = "auto"
    resp = client.chat.completions.create(**kwargs)
    choices = list(getattr(resp, "choices", None) or [])
    if len(choices) < n and n > 1 and len(choices) == 1:
        # Fallback only if a non-vLLM endpoint ignores n>1.
        for extra_i in range(1, n):
            extra_kwargs = {**kwargs, "n": 1, "seed": seed + extra_i}
            extra_resp = client.chat.completions.create(**extra_kwargs)
            choices.extend(list(getattr(extra_resp, "choices", None) or []))
    return [(ch.message, str(getattr(ch, "finish_reason", None) or "")) for ch in choices[:n]]


def _build_completion_message(msg: object, *, include_reasoning: bool, include_tools: bool) -> dict[str, object]:
    content = str(getattr(msg, "content", None) or "")
    wire_calls = (
        [
            tc
            for tc in _wire_tool_calls(msg)
            if _is_valid_tool_call_args((tc.get("function") or {}).get("arguments"))
        ]
        if include_tools
        else []
    )
    reasoning = _reasoning_text(msg) if include_reasoning else ""
    return assistant_message(content, tool_calls=wire_calls or None, reasoning_content=reasoning or None)


def _generate_turn1_group(
    client: OpenAI,
    model: str,
    item: dict[str, object],
    *,
    group_size: int,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, object] | None, dict[str, int]]:
    """Sample G Turn-1 scripts, execute sandbox locally, dedup stdout, run greedy Turn-2, and score."""
    doc_text = str(item["document_text"])
    prompt_msgs = build_turn1_messages(doc_text)
    sampled = _sample_completions(
        client,
        model,
        prompt_msgs,
        n=group_size,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        enable_thinking=False,
        with_tools=True,
    )

    completions: list[list[dict[str, object]]] = []
    rewards: list[float] = [0.0] * len(sampled)
    valid_by_stdout: dict[str, list[tuple[int, dict[str, object], dict[str, object], str | None, str]]] = {}
    counts = Counter()

    for idx, (msg, finish_reason) in enumerate(sampled):
        comp_msg = _build_completion_message(msg, include_reasoning=False, include_tools=True)
        completions.append([comp_msg])

        if finish_reason == "length":
            rewards[idx] = -1.0
            counts["t1_truncated"] += 1
            continue

        code, tool_call_id, is_native = extract_tool_call_code(msg)
        if code is None or not is_native:
            rewards[idx] = -1.0
            counts["t1_missing_code"] += 1
            continue

        exec_res = run_python_sandbox(code, timeout_sec=5.0)
        if exec_res.get("exit_code") != 0:
            rewards[idx] = -0.9
            counts["t1_exec_error"] += 1
            continue

        grounding = check_ast_grounding(code, doc_text, exec_res)
        if not grounding["grounded"]:
            rewards[idx] = -0.5
            counts["t1_ungrounded"] += 1
            continue

        norm_out = normalize_stdout(str(exec_res.get("stdout") or ""))
        valid_by_stdout.setdefault(norm_out, []).append((idx, comp_msg, exec_res, tool_call_id, code))
        counts["t1_valid_grounded"] += 1

    counts["t1_unique_stdouts"] += len(valid_by_stdout)
    best_seed_ctx: dict[str, object] | None = None
    best_seed_score = -2.0

    for _norm_out, bucket in valid_by_stdout.items():
        _rep_idx, rep_msg, rep_exec, rep_tc_id, _rep_code = bucket[0]
        t2_msgs = copy.deepcopy(prompt_msgs)
        append_tool_exchange(t2_msgs, copy.deepcopy(rep_msg), rep_exec, rep_tc_id)
        append_turn2_instruction(t2_msgs)
        t2_sampled = _sample_completions(
            client,
            model,
            t2_msgs,
            n=1,
            temperature=0.0,
            max_tokens=max_tokens,
            seed=seed,
            enable_thinking=False,
            with_tools=True,
        )
        t2_msg, t2_fr = t2_sampled[0]
        if t2_fr == "length":
            reward = -1.0
        else:
            t2_text = str(getattr(t2_msg, "content", None) or "")
            scored = score_audit_response(t2_text, item["ground_truth"], grounded=True)
            reward = float(scored["reward"])
        for member_idx, *_ in bucket:
            rewards[member_idx] = reward
        if reward > best_seed_score:
            best_seed_score = reward
            best_seed_ctx = {
                "item": item,
                "t1_msg": rep_msg,
                "exec_res": rep_exec,
                "tool_call_id": rep_tc_id,
                "greedy_reward": reward,
            }

    row: dict[str, object] = {
        "prompt_id": str(item["id"]),
        "doc_id": str(item["id"]),
        "group_type": "turn1_codegen",
        "source": str(item["source"]),
        "origin": str(item["origin"]),
        "metadata": item.get("metadata") or {},
        "ground_truth": item["ground_truth"],
        "prompt": prompt_msgs,
        "completions": completions,
        "rewards": rewards,
        "tools": TOOLS_JSON,
    }
    return row, best_seed_ctx, dict(counts)


def _select_turn2_seeds(
    seed_contexts: list[dict[str, object]],
    *,
    max_turn2_prompts: int,
    tokenizer: object | None,
    max_prompt_tokens: int,
    seed: int,
) -> tuple[list[dict[str, object]], int]:
    """Keep Turn-2 seeds that fit <= max_prompt_tokens, prioritizing imperfect/PMC/trap/organic items."""
    rng = random.Random(seed)
    eligible: list[tuple[tuple[int, int, int], dict[str, object]]] = []
    dropped_t2_len = 0
    for ctx in seed_contexts:
        item = ctx["item"]
        t2_msgs = build_turn1_messages(str(item["document_text"]))
        append_tool_exchange(t2_msgs, copy.deepcopy(ctx["t1_msg"]), ctx["exec_res"], ctx["tool_call_id"])
        append_turn2_instruction(t2_msgs)
        if _count_prompt_tokens(tokenizer, t2_msgs, TOOLS_JSON) > max_prompt_tokens:
            dropped_t2_len += 1
            continue
        is_imperfect = 1 if float(ctx["greedy_reward"]) < 0.99 else 0
        is_protected = 1 if str(item.get("origin") or "") in _PROTECTED_ORIGINS else 0
        is_pmc = 1 if str(item.get("source") or "") == "pmc_oa" else 0
        eligible.append(((is_imperfect, is_protected, is_pmc), {**ctx, "t2_prompt": t2_msgs}))

    rng.shuffle(eligible)
    eligible.sort(key=lambda pair: pair[0], reverse=True)
    chosen = [ctx for _, ctx in eligible[:max_turn2_prompts]]
    return chosen, dropped_t2_len


def _generate_turn2_group(
    client: OpenAI,
    model: str,
    ctx: dict[str, object],
    *,
    group_size: int,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, int]]:
    item = ctx["item"]
    t2_prompt = ctx["t2_prompt"]
    sampled = _sample_completions(
        client,
        model,
        t2_prompt,
        n=group_size,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        enable_thinking=False,
        with_tools=True,
    )

    completions: list[list[dict[str, object]]] = []
    rewards: list[float] = []
    counts = Counter()
    for msg, finish_reason in sampled:
        wire_calls = _wire_tool_calls(msg)
        comp_msg = _build_completion_message(msg, include_reasoning=False, include_tools=bool(wire_calls))
        completions.append([comp_msg])
        if finish_reason == "length":
            rewards.append(-1.0)
            counts["t2_truncated"] += 1
            continue
        if wire_calls:
            rewards.append(-1.0)
            counts["t2_extra_tool_call"] += 1
            continue
        text = str(getattr(msg, "content", None) or "")
        scored = score_audit_response(text, item["ground_truth"], grounded=True)
        rewards.append(float(scored["reward"]))
        counts["t2_scored"] += 1

    row: dict[str, object] = {
        "prompt_id": f"{item['id']}__t2",
        "doc_id": str(item["id"]),
        "group_type": "turn2_verdict",
        "source": str(item["source"]),
        "origin": str(item["origin"]),
        "metadata": item.get("metadata") or {},
        "ground_truth": item["ground_truth"],
        "prompt": t2_prompt,
        "completions": completions,
        "rewards": rewards,
        "tools": TOOLS_JSON,
    }
    return row, dict(counts)


def load_replay_prompts(
    max_replay_prompts: int,
    *,
    seed: int = 42,
    gsm8k_local_jsonl: Path | None = None,
    ifeval_local_jsonl: Path | None = None,
    tokenizer: object | None = None,
    max_prompt_tokens: int = 12288,
) -> list[dict[str, object]]:
    """Build pure think=True / think=False GSM8K (train) + IFEval (train[200:]) replay prompt specs."""
    if max_replay_prompts <= 0:
        return []
    rng = random.Random(seed)
    n_gsm = max_replay_prompts // 2
    n_if = max_replay_prompts - n_gsm

    gsm_rows: list[dict[str, object]] = []
    if gsm8k_local_jsonl is not None:
        gsm_rows = [json.loads(line) for line in gsm8k_local_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif n_gsm > 0:
        if load_dataset is None:
            raise ImportError("datasets is required to load openai/gsm8k train split")
        gsm_rows = list(load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed))

    if_rows: list[dict[str, object]] = []
    if ifeval_local_jsonl is not None:
        raw_if = [json.loads(line) for line in ifeval_local_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        if_rows = raw_if
    elif n_if > 0:
        if load_dataset is None:
            raise ImportError("datasets is required to load google/IFEval train[200:] split")
        full_if = load_dataset("google/IFEval", split="train")
        eval_keys = {int(r["key"]) for r in full_if.select(range(_IFEVAL_EVAL_OFFSET)) if "key" in r}
        eval_prompts = {str(r["prompt"]) for r in full_if.select(range(_IFEVAL_EVAL_OFFSET))}
        tail_if = list(full_if.select(range(_IFEVAL_EVAL_OFFSET, len(full_if))))
        for r in tail_if:
            if ("key" in r and int(r["key"]) in eval_keys) or str(r["prompt"]) in eval_prompts:
                raise AssertionError("IFEval replay overlap with eval train[:200] detected")
        rng.shuffle(tail_if)
        if_rows = tail_if

    specs: list[dict[str, object]] = []
    for idx, r in enumerate(gsm_rows[:n_gsm]):
        think_mode = (idx % 2) == 0
        prompt_msgs = [{"role": "user", "content": f"{r['question']}\nEnd your final answer with #### <number>."}]
        if _count_prompt_tokens(tokenizer, prompt_msgs, None) > max_prompt_tokens:
            continue
        specs.append(
            {
                "prompt_id": f"replay_gsm8k_{idx}_{'think' if think_mode else 'nothink'}",
                "doc_id": f"replay_gsm8k_{idx}",
                "group_type": "replay_gsm8k_think" if think_mode else "replay_gsm8k_nothink",
                "source": "replay_gsm8k",
                "origin": "general_replay",
                "enable_thinking": think_mode,
                "prompt": prompt_msgs,
                "answer": str(r["answer"]),
            }
        )

    for idx, r in enumerate(if_rows[:n_if]):
        think_mode = (idx % 2) == 0
        prompt_msgs = [{"role": "user", "content": str(r["prompt"])}]
        if _count_prompt_tokens(tokenizer, prompt_msgs, None) > max_prompt_tokens:
            continue
        specs.append(
            {
                "prompt_id": f"replay_ifeval_{r.get('key', idx)}_{'think' if think_mode else 'nothink'}",
                "doc_id": f"replay_ifeval_{r.get('key', idx)}",
                "group_type": "replay_ifeval_think" if think_mode else "replay_ifeval_nothink",
                "source": "replay_ifeval",
                "origin": "general_replay",
                "enable_thinking": think_mode,
                "prompt": prompt_msgs,
                "ifeval_key": r.get("key"),
                "instruction_id_list": list(r["instruction_id_list"]),
                "kwargs": list(r["kwargs"]),
            }
        )
    return specs


def _generate_replay_group(
    client: OpenAI,
    model: str,
    spec: dict[str, object],
    *,
    group_size: int,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, int]]:
    think_mode = bool(spec["enable_thinking"])
    sampled = _sample_completions(
        client,
        model,
        spec["prompt"],
        n=group_size,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        enable_thinking=think_mode,
        with_tools=False,
    )
    completions: list[list[dict[str, object]]] = []
    rewards: list[float] = []
    counts = Counter()

    for msg, finish_reason in sampled:
        comp_msg = _build_completion_message(msg, include_reasoning=think_mode, include_tools=False)
        completions.append([comp_msg])
        if finish_reason == "length":
            rewards.append(-1.0)
            counts["replay_truncated"] += 1
            continue
        text = str(getattr(msg, "content", None) or "")
        if spec["source"] == "replay_gsm8k":
            is_ok, _, _ = grade_gsm8k_response(text, str(spec["answer"]))
            rewards.append(1.0 if is_ok else -0.5)
        else:
            _all_ok, n_passed, n_total, _failed = grade_ifeval_response(
                text, list(spec["instruction_id_list"]), list(spec["kwargs"])
            )
            rewards.append(round(-0.5 + 1.5 * (n_passed / max(1, n_total)), 4))
        counts["replay_scored"] += 1

    row: dict[str, object] = {
        "prompt_id": str(spec["prompt_id"]),
        "doc_id": str(spec["doc_id"]),
        "group_type": str(spec["group_type"]),
        "source": str(spec["source"]),
        "origin": str(spec["origin"]),
        "metadata": {"enable_thinking": think_mode, **({"ifeval_key": spec["ifeval_key"]} if "ifeval_key" in spec else {})},
        "prompt": spec["prompt"],
        "completions": completions,
        "rewards": rewards,
        "tools": None,
    }
    return row, dict(counts)


def _append_jsonl_threadsafe(path: Path, row: dict[str, object], lock: threading.Lock) -> None:
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with lock, path.open("a", encoding="utf-8") as fh:
        fh.write(line)


def _load_existing_rows(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        out[str(obj["prompt_id"])] = obj
    return out


def _seed_context_from_existing_turn1(item: dict[str, object], row: dict[str, object]) -> dict[str, object] | None:
    """Recover a valid grounded Turn-1 assistant message + stdout when resuming without re-querying Turn 1."""
    doc_text = str(item["document_text"])
    best_ctx: dict[str, object] | None = None
    best_reward = -2.0
    for comp, reward in zip(row.get("completions", []), row.get("rewards", []), strict=False):
        if not comp:
            continue
        msg = comp[0]
        calls = msg.get("tool_calls") or []
        if not calls:
            continue
        try:
            args = json.loads(calls[0]["function"]["arguments"])
            code = args.get("code")
        except Exception:
            code = None
        if not isinstance(code, str) or not code.strip():
            continue
        exec_res = run_python_sandbox(code, timeout_sec=5.0)
        if exec_res.get("exit_code") != 0 or not check_ast_grounding(code, doc_text, exec_res)["grounded"]:
            continue
        if float(reward) > best_reward:
            best_reward = float(reward)
            best_ctx = {
                "item": item,
                "t1_msg": msg,
                "exec_res": exec_res,
                "tool_call_id": calls[0].get("id"),
                "greedy_reward": float(reward),
            }
    return best_ctx


def _shard_suffix(shard_idx: int, num_shards: int) -> str:
    """Return filename suffix for sharded parallel rollouts (empty for single-worker runs)."""
    return f"_shard{shard_idx:02d}of{num_shards:02d}" if num_shards > 1 else ""


def generate_grpo_rollouts(
    *,
    base_url: str,
    model: str,
    train_jsonl: Path,
    out_dir: Path,
    tokenizer_id: str | None = None,
    group_size: int = 8,
    max_audit_prompts: int = 900,
    max_turn2_prompts: int = 450,
    max_replay_prompts: int = 360,
    max_prompt_tokens: int = 12288,
    max_completion_tokens: int = 4096,
    temperature: float = 0.8,
    concurrency: int = 24,
    seed: int = 42,
    resume: bool = False,
    pilot: int | None = None,
    gsm8k_local_jsonl: Path | None = None,
    ifeval_local_jsonl: Path | None = None,
    num_shards: int = 1,
    shard_idx: int = 0,
) -> dict[str, object]:
    """Generate Turn-1, Turn-2, and mixed-mode replay Offline GRPO rollout JSONLs."""
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard spec: shard_idx={shard_idx}, num_shards={num_shards}")
    if pilot is not None:
        max_audit_prompts = pilot
        max_turn2_prompts = max(1, pilot // 2)
        max_replay_prompts = max(2, pilot // 3)

    tokenizer = None
    if tokenizer_id:
        if AutoTokenizer is None:
            raise ImportError("transformers is required when --tokenizer is specified")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=False)

    raw_items = [json.loads(line) for line in train_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected_items, sel_stats = select_audit_prompts(
        raw_items,
        max_prompts=max_audit_prompts,
        max_prompt_tokens=max_prompt_tokens,
        tokenizer=tokenizer,
        seed=seed,
    )
    shard_audit_items = [(idx, item) for idx, item in enumerate(selected_items) if idx % num_shards == shard_idx]
    shard_max_turn2 = (
        (max_turn2_prompts // num_shards) + (1 if shard_idx < (max_turn2_prompts % num_shards) else 0)
        if num_shards > 1
        else max_turn2_prompts
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = _shard_suffix(shard_idx, num_shards)
    t1_path = out_dir / f"turn1_rollouts{suffix}.jsonl"
    t2_path = out_dir / f"turn2_rollouts{suffix}.jsonl"
    rp_path = out_dir / f"replay_rollouts{suffix}.jsonl"
    if not resume:
        for p in (t1_path, t2_path, rp_path):
            if p.exists():
                p.unlink()

    existing_t1 = _load_existing_rows(t1_path) if resume else {}
    existing_t2 = _load_existing_rows(t2_path) if resume else {}
    existing_rp = _load_existing_rows(rp_path) if resume else {}

    client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY") or "EMPTY", timeout=600.0, max_retries=4)
    write_lock = threading.Lock()
    agg_counts: Counter[str] = Counter()
    seed_contexts: list[dict[str, object]] = []
    t1_rows: list[dict[str, object]] = []

    pending_t1 = []
    for idx, item in shard_audit_items:
        pid = str(item["id"])
        if pid in existing_t1:
            row = existing_t1[pid]
            t1_rows.append(row)
            recovered = _seed_context_from_existing_turn1(item, row)
            if recovered is not None:
                seed_contexts.append(recovered)
        else:
            pending_t1.append((idx, item))

    logger.info(
        "Shard %d/%d starting Turn-1: %d pending (%d resumed) of %d shard audit prompts",
        shard_idx,
        num_shards,
        len(pending_t1),
        len(t1_rows),
        len(shard_audit_items),
    )
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = {
            pool.submit(
                _generate_turn1_group,
                client,
                model,
                item,
                group_size=group_size,
                temperature=temperature,
                max_tokens=max_completion_tokens,
                seed=seed + idx,
            ): item
            for idx, item in pending_t1
        }
        for done_i, fut in enumerate(as_completed(futs), start=1):
            row, seed_ctx, counts = fut.result()
            _append_jsonl_threadsafe(t1_path, row, write_lock)
            t1_rows.append(row)
            agg_counts.update(counts)
            if seed_ctx is not None:
                seed_contexts.append(seed_ctx)
            if done_i % 25 == 0 or done_i == len(pending_t1):
                logger.info("Shard %d/%d Turn-1 progress: %d/%d", shard_idx, num_shards, done_i, len(pending_t1))

    t2_seeds, dropped_t2_len = _select_turn2_seeds(
        seed_contexts,
        max_turn2_prompts=shard_max_turn2,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
        seed=seed + shard_idx,
    )
    t2_rows: list[dict[str, object]] = []
    pending_t2 = []
    for idx, ctx in enumerate(t2_seeds):
        pid = f"{ctx['item']['id']}__t2"
        if pid in existing_t2:
            t2_rows.append(existing_t2[pid])
        else:
            pending_t2.append((idx, ctx))

    logger.info(
        "Shard %d/%d starting Turn-2: %d pending (%d resumed) of %d selected Turn-2 seeds (dropped_len=%d)",
        shard_idx,
        num_shards,
        len(pending_t2),
        len(t2_rows),
        len(t2_seeds),
        dropped_t2_len,
    )
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = {
            pool.submit(
                _generate_turn2_group,
                client,
                model,
                ctx,
                group_size=group_size,
                temperature=temperature,
                max_tokens=max_completion_tokens,
                seed=seed + 100000 + shard_idx * 10000 + idx,
            ): ctx
            for idx, ctx in pending_t2
        }
        for done_i, fut in enumerate(as_completed(futs), start=1):
            row, counts = fut.result()
            _append_jsonl_threadsafe(t2_path, row, write_lock)
            t2_rows.append(row)
            agg_counts.update(counts)
            if done_i % 25 == 0 or done_i == len(pending_t2):
                logger.info("Shard %d/%d Turn-2 progress: %d/%d", shard_idx, num_shards, done_i, len(pending_t2))

    replay_specs = load_replay_prompts(
        max_replay_prompts,
        seed=seed,
        gsm8k_local_jsonl=gsm8k_local_jsonl,
        ifeval_local_jsonl=ifeval_local_jsonl,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )
    # Pair-strided sharding keeps think=True and think=False 50/50 balanced across every worker.
    shard_replay_specs = [(idx, spec) for idx, spec in enumerate(replay_specs) if (idx // 2) % num_shards == shard_idx]
    rp_rows: list[dict[str, object]] = []
    pending_rp = []
    for idx, spec in shard_replay_specs:
        pid = str(spec["prompt_id"])
        if pid in existing_rp:
            rp_rows.append(existing_rp[pid])
        else:
            pending_rp.append((idx, spec))

    logger.info(
        "Shard %d/%d starting Replay: %d pending (%d resumed) of %d shard replay prompts",
        shard_idx,
        num_shards,
        len(pending_rp),
        len(rp_rows),
        len(shard_replay_specs),
    )
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = {
            pool.submit(
                _generate_replay_group,
                client,
                model,
                spec,
                group_size=group_size,
                temperature=temperature,
                max_tokens=max_completion_tokens,
                seed=seed + 500000 + idx,
            ): spec
            for idx, spec in pending_rp
        }
        for done_i, fut in enumerate(as_completed(futs), start=1):
            row, counts = fut.result()
            _append_jsonl_threadsafe(rp_path, row, write_lock)
            rp_rows.append(row)
            agg_counts.update(counts)
            if done_i % 25 == 0 or done_i == len(pending_rp):
                logger.info("Shard %d/%d Replay progress: %d/%d", shard_idx, num_shards, done_i, len(pending_rp))

    def _non_degen(rows: list[dict[str, object]]) -> int:
        return sum(1 for r in rows if len(r["rewards"]) >= 2 and max(r["rewards"]) != min(r["rewards"]))

    valid_t1 = int(agg_counts.get("t1_valid_grounded", 0))
    uniq_t1 = int(agg_counts.get("t1_unique_stdouts", 0))
    dedup_ratio = round(valid_t1 / max(1, uniq_t1), 3) if valid_t1 else 1.0
    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "selection": sel_stats,
        "dropped_turn2_length": dropped_t2_len,
        "turn1_groups": len(t1_rows),
        "turn1_non_degenerate": _non_degen(t1_rows),
        "turn2_groups": len(t2_rows),
        "turn2_non_degenerate": _non_degen(t2_rows),
        "replay_groups": len(rp_rows),
        "replay_non_degenerate": _non_degen(rp_rows),
        "stdout_dedup_savings_ratio": dedup_ratio,
        "counts": dict(agg_counts),
        "files": {"turn1": str(t1_path), "turn2": str(t2_path), "replay": str(rp_path)},
    }
    (out_dir / f"rollout_summary{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Offline GRPO rollout generation."""
    parser = argparse.ArgumentParser(description="Generate Stage-2 Factorized Offline GRPO rollouts.")
    parser.add_argument("--base-url", "--base_url", dest="base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, default="ash01825/nemotron-3.5-lightning-auditor-sft")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-audit-prompts", type=int, default=900)
    parser.add_argument("--max-turn2-prompts", type=int, default=450)
    parser.add_argument("--max-replay-prompts", type=int, default=360)
    parser.add_argument("--max-prompt-tokens", type=int, default=12288)
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", type=int, default=None, help="Run a small N-prompt pilot before full rollouts.")
    parser.add_argument("--gsm8k-local-jsonl", type=Path, default=None)
    parser.add_argument("--ifeval-local-jsonl", type=Path, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-idx", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    """Run Offline GRPO rollout generation CLI."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    summary = generate_grpo_rollouts(
        base_url=args.base_url,
        model=args.model,
        train_jsonl=args.train_jsonl,
        out_dir=args.out_dir,
        tokenizer_id=args.tokenizer,
        group_size=args.group_size,
        max_audit_prompts=args.max_audit_prompts,
        max_turn2_prompts=args.max_turn2_prompts,
        max_replay_prompts=args.max_replay_prompts,
        max_prompt_tokens=args.max_prompt_tokens,
        max_completion_tokens=args.max_completion_tokens,
        temperature=args.temperature,
        concurrency=args.concurrency,
        seed=args.seed,
        resume=args.resume,
        pilot=args.pilot,
        gsm8k_local_jsonl=args.gsm8k_local_jsonl,
        ifeval_local_jsonl=args.ifeval_local_jsonl,
        num_shards=args.num_shards,
        shard_idx=args.shard_idx,
    )
    logger.info("GRPO rollout summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
