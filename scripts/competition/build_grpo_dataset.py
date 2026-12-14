"""Build Halo 1.3.1 Stage-2 Factorized Offline GRPO datasets and White Circle scoring shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

if len(Path(__file__).resolve().parents) > 2:
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

try:
    from datasets import Dataset, Features, Value, load_dataset
    from datasets import List as HFList
except ImportError:
    Dataset = None
    Features = None
    HFList = None
    Value = None
    load_dataset = None

try:
    from huggingface_hub import HfApi
except ImportError:
    HfApi = None

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None

try:
    from halo.data.chat_render import render_chat_template
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.prompt_completion import render_prompt_completions
except ImportError:
    render_chat_template = None
    chat_template_kwargs = None
    render_prompt_completions = None

from scripts.competition.perturbator import require_disjoint_splits  # noqa: E402
from scripts.competition.protocol import TOOLS_JSON, messages_for_template  # noqa: E402

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def completion_content_hash(completion: list[dict[str, object]]) -> str:
    """Deterministic SHA-256 over a completion's assistant content + tool calls for safe sidecar merging."""
    canonical = json.dumps(completion, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def export_whitecircle_shards(
    turn2_jsonl: Path | list[Path],
    out_dir: Path,
    *,
    shard_size: int = 350,
) -> dict[str, object]:
    """Export deduplicated Turn-2 Offline GRPO rollouts into shards for ``halo run score-offline-grpo``."""
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")
    paths = [turn2_jsonl] if isinstance(turn2_jsonl, Path) else list(turn2_jsonl)
    deduped: dict[str, dict[str, object]] = {}
    for path in paths:
        for row in _read_jsonl(path):
            deduped[str(row["prompt_id"])] = row
    rows = list(deduped.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("wc_shard_*.jsonl"):
        old.unlink()

    shard_paths: list[str] = []
    exported_rows = 0
    for start in range(0, len(rows), shard_size):
        chunk = rows[start : start + shard_size]
        shard_idx = start // shard_size
        shard_path = out_dir / f"wc_shard_{shard_idx:03d}.jsonl"
        lines: list[str] = []
        for row in chunk:
            completions = list(row["completions"])
            payload = {
                "prompt_id": str(row["prompt_id"]),
                "prompt": row["prompt"],
                "completions": completions,
                "completion_hashes": [completion_content_hash(c) for c in completions],
            }
            lines.append(json.dumps(payload, ensure_ascii=False))
            exported_rows += 1
        shard_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        shard_paths.append(str(shard_path))

    return {"exported_rows": exported_rows, "num_shards": len(shard_paths), "shards": shard_paths}


def load_whitecircle_sidecar_scores(sidecar_dir: Path) -> dict[tuple[str, str], list[float]]:
    """Load White Circle scores keyed by (prompt_id, completion_content_hash), supporting duplicate completions."""
    scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    if not sidecar_dir.exists():
        return scores
    for path in sorted(sidecar_dir.glob("*.jsonl")):
        for row in _read_jsonl(path):
            pid = str(row.get("prompt_id") or "")
            comps = row.get("completions") or []
            rwds = row.get("rewards") or []
            if not pid or len(comps) != len(rwds):
                continue
            for comp, rwd in zip(comps, rwds, strict=True):
                if rwd is None:
                    continue
                val = float(rwd)
                if not math.isfinite(val):
                    continue
                chash = completion_content_hash(comp)
                scores[(pid, chash)].append(val)
    return scores


def _merge_wc_rewards(
    row: dict[str, object],
    wc_scores: dict[tuple[str, str], list[float]],
    wc_weight: float,
) -> tuple[list[float], int]:
    """Merge White Circle sidecar scores safely by (prompt_id, hash), mean-filling partial drops."""
    pid = str(row["prompt_id"])
    base_rewards = [float(r) for r in row["rewards"]]
    if not wc_scores or wc_weight == 0.0:
        return base_rewards, 0

    matched_vals: list[float | None] = []
    consumed: dict[tuple[str, str], int] = Counter()
    for comp in row["completions"]:
        key = (pid, completion_content_hash(comp))
        candidates = wc_scores.get(key)
        idx = consumed[key]
        if candidates and idx < len(candidates):
            consumed[key] += 1
            matched_vals.append(candidates[idx])
        else:
            matched_vals.append(None)

    present = [v for v in matched_vals if v is not None]
    if not present:
        return base_rewards, 0

    fallback_wc = sum(present) / len(present)
    merged = [
        round(base_r + wc_weight * (wc_val if wc_val is not None else fallback_wc), 6)
        for base_r, wc_val in zip(base_rewards, matched_vals, strict=True)
    ]
    return merged, len(present)


def _verify_row_with_tokenizer(
    row: dict[str, object],
    tokenizer: object,
    max_prompt_tokens: int,
) -> int:
    """Validate prompt length <= max_prompt_tokens and Halo render_prompt_completions prefix invariant."""
    tools_val = row.get("tools")
    parsed_tools = json.loads(str(tools_val)) if tools_val else None

    if render_chat_template is not None and render_prompt_completions is not None and chat_template_kwargs is not None:
        tkwargs = chat_template_kwargs(
            row, interleaved_thinking=False, tools_field="tools", reasoning_effort_field=None
        )

        def render_fn(msgs: list[dict[str, object]]) -> str:
            return render_chat_template(tokenizer, msgs, **tkwargs)

        prompt_text, _ = render_prompt_completions(
            render_fn,
            row["prompt"],
            [("completions", comp) for comp in row["completions"]],
        )
    else:
        prompt_kwargs: dict[str, object] = {"tokenize": False, "add_generation_prompt": False}
        if parsed_tools is not None:
            prompt_kwargs["tools"] = parsed_tools
        t_prompt = messages_for_template(row["prompt"])
        prompt_text = tokenizer.apply_chat_template(t_prompt, **prompt_kwargs)
        for comp in row["completions"]:
            full_text = tokenizer.apply_chat_template([*t_prompt, *messages_for_template(comp)], **prompt_kwargs)
            if not full_text.startswith(prompt_text):
                raise ValueError(f"Prefix invariant failed for prompt_id={row.get('prompt_id')}")

    n_tokens = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    if n_tokens > max_prompt_tokens:
        raise AssertionError(
            f"Prompt {row.get('prompt_id')} has {n_tokens} tokens > max_prompt_tokens={max_prompt_tokens}"
        )
    return n_tokens


def _check_ifeval_holdout_overlap(rows: list[dict[str, object]], ifeval_eval_jsonl: Path | None = None) -> None:
    """Ensure zero overlap between IFEval replay rows and the train[:200] eval slice."""
    if ifeval_eval_jsonl is not None and ifeval_eval_jsonl.exists():
        eval_rows = _read_jsonl(ifeval_eval_jsonl)
        eval_keys = {int(r["key"]) for r in eval_rows if "key" in r}
        eval_prompts = {str(r["prompt"]) for r in eval_rows if "prompt" in r}
        for r in rows:
            if str(r.get("source") or "") != "replay_ifeval":
                continue
            meta = r.get("metadata") or {}
            if isinstance(meta, dict) and meta.get("ifeval_key") is not None and int(meta["ifeval_key"]) in eval_keys:
                raise ValueError(f"IFEval replay row {r.get('prompt_id')} leaks key from eval train[:200]")
            user_text = str((r.get("prompt") or [{}])[0].get("content") or "")
            if user_text in eval_prompts:
                raise ValueError(f"IFEval replay row {r.get('prompt_id')} leaks prompt from eval train[:200]")


def _valid_tool_call_arguments_str(raw_args: object) -> str | None:
    """Return a JSON object string if valid for Halo's parse_tool_call_arguments, else None."""
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, ensure_ascii=False)
    if not isinstance(raw_args, str):
        return None
    if not raw_args.strip():
        return "{}"
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        return None
    return raw_args if isinstance(parsed, dict) else None


def _normalize_message(msg: dict[str, object]) -> dict[str, object]:
    """Normalize chat message dicts to a uniform 5-key Arrow struct, dropping malformed tool_calls."""
    raw_calls = msg.get("tool_calls")
    norm_calls = None
    if isinstance(raw_calls, list) and raw_calls:
        cleaned_calls: list[dict[str, object]] = []
        for tc in raw_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            if not isinstance(fn, dict):
                continue
            valid_args = _valid_tool_call_arguments_str(fn.get("arguments"))
            if valid_args is None:
                continue
            cleaned_calls.append(
                {
                    "id": str(tc.get("id") or "call_0"),
                    "type": str(tc.get("type") or "function"),
                    "function": {"name": str(fn.get("name") or ""), "arguments": valid_args},
                }
            )
        norm_calls = cleaned_calls or None
    return {
        "role": str(msg.get("role") or ""),
        "content": str(msg.get("content") or ""),
        "tool_calls": norm_calls,
        "tool_call_id": str(msg["tool_call_id"]) if msg.get("tool_call_id") is not None else None,
        "reasoning_content": str(msg["reasoning_content"]) if msg.get("reasoning_content") is not None else None,
    }


def _grpo_arrow_features() -> object | None:
    if Features is None or HFList is None or Value is None:
        return None
    msg_feature = {
        "role": Value("string"),
        "content": Value("string"),
        "tool_calls": HFList(
            {
                "id": Value("string"),
                "type": Value("string"),
                "function": {"name": Value("string"), "arguments": Value("string")},
            }
        ),
        "tool_call_id": Value("string"),
        "reasoning_content": Value("string"),
    }
    return Features(
        {
            "prompt_id": Value("string"),
            "doc_id": Value("string"),
            "group_type": Value("string"),
            "source": Value("string"),
            "origin": Value("string"),
            "prompt": HFList(msg_feature),
            "completions": HFList(HFList(msg_feature)),
            "rewards": HFList(Value("float64")),
            "tools": Value("string"),
        }
    )


def _format_grpo_row(row: dict[str, object]) -> dict[str, object]:
    """Project row to uniform Arrow-safe Offline GRPO columns (keeping native prompt/completions lists)."""
    tools_val = row.get("tools")
    if tools_val is not None and not isinstance(tools_val, str):
        tools_val = json.dumps(tools_val, ensure_ascii=False)
    return {
        "prompt_id": str(row["prompt_id"]),
        "doc_id": str(row.get("doc_id") or row["prompt_id"]),
        "group_type": str(row.get("group_type") or ""),
        "source": str(row.get("source") or ""),
        "origin": str(row.get("origin") or ""),
        "prompt": [_normalize_message(m) for m in row["prompt"]],
        "completions": [[_normalize_message(m) for m in comp] for comp in row["completions"]],
        "rewards": [float(x) for x in row["rewards"]],
        "tools": tools_val,
    }


def _entity_group_key(row: dict[str, object]) -> str:
    """Group by company/journal entity when present (keeping Turn-1, Turn-2, and sibling filings together)."""
    meta = row.get("metadata")
    if isinstance(meta, dict):
        if meta.get("cik"):
            return f"cik:{meta['cik']}"
        if meta.get("journal_key"):
            return f"journal:{meta['journal_key']}"
    return f"doc:{row.get('doc_id') or row['prompt_id']}"


def _split_entity_disjoint(
    rows: list[dict[str, object]],
    *,
    val_fraction: float,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Split train/val by entity key so Turn-1/Turn-2 and sibling company/journal docs never cross splits."""
    by_entity: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_entity[_entity_group_key(row)].append(row)

    entity_keys = sorted(by_entity.keys())
    rng = random.Random(seed)
    rng.shuffle(entity_keys)
    n_val_entities = max(1, round(len(entity_keys) * val_fraction)) if len(entity_keys) > 1 and val_fraction > 0 else 0
    val_entity_set = set(entity_keys[:n_val_entities])

    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    for ek in entity_keys:
        if ek in val_entity_set:
            val_rows.extend(by_entity[ek])
        else:
            train_rows.extend(by_entity[ek])
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def build_grpo_dataset(
    rollout_jsonls: list[Path],
    out_dir: Path,
    *,
    wc_sidecar_dir: Path | None = None,
    wc_weight: float = 0.15,
    disjoint_from: list[Path] | None = None,
    ifeval_eval_jsonl: Path | None = None,
    tokenizer_id: str | None = None,
    max_prompt_tokens: int = 12288,
    val_fraction: float = 0.06,
    seed: int = 42,
    push_to_hub: str | None = None,
) -> dict[str, object]:
    """Validate, merge White Circle scores, filter degenerate groups, and emit Halo Offline GRPO splits."""
    deduped_by_pid: dict[str, dict[str, object]] = {}
    total_loaded = 0
    for path in rollout_jsonls:
        for row in _read_jsonl(path):
            total_loaded += 1
            deduped_by_pid[str(row["prompt_id"])] = row
    raw_rows = list(deduped_by_pid.values())

    wc_scores = load_whitecircle_sidecar_scores(wc_sidecar_dir) if wc_sidecar_dir is not None else {}
    tokenizer = None
    if tokenizer_id:
        if AutoTokenizer is None:
            raise ImportError("transformers is required when --tokenizer is specified")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=False)

    holdout_rows: list[dict[str, object]] = []
    for p in disjoint_from or []:
        holdout_rows.extend(_read_jsonl(p))
    holdout_ids = {str(r["id"]) for r in holdout_rows if "id" in r}

    audit_rows: list[dict[str, object]] = []
    replay_rows: list[dict[str, object]] = []
    kept: list[dict[str, object]] = []
    dropped_degenerate = 0
    dropped_bad = 0
    wc_matched_completions = 0
    prompt_tok_counts: list[int] = []

    for row in raw_rows:
        comps = row.get("completions")
        rwds = row.get("rewards")
        if not isinstance(comps, list) or not isinstance(rwds, list) or len(comps) != len(rwds):
            dropped_bad += 1
            continue
        if any(not math.isfinite(float(r)) for r in rwds):
            raise ValueError(f"Non-finite reward in row {row.get('prompt_id')}")

        merged_rewards, matched = _merge_wc_rewards(row, wc_scores, wc_weight)
        wc_matched_completions += matched

        if len(merged_rewards) < 2 or max(merged_rewards) == min(merged_rewards):
            dropped_degenerate += 1
            continue

        row_copy = {**row, "rewards": merged_rewards}
        row_norm = {
            **row_copy,
            "prompt": [_normalize_message(m) for m in row_copy["prompt"]],
            "completions": [[_normalize_message(m) for m in comp] for comp in row_copy["completions"]],
        }
        if str(row_norm.get("origin") or "") == "general_replay":
            if row_norm.get("tools") is not None:
                raise ValueError(f"Replay row {row_norm.get('prompt_id')} must have tools=None")
            replay_rows.append(row_norm)
        else:
            if row_norm.get("tools") != TOOLS_JSON:
                raise ValueError(f"Audit row {row_norm.get('prompt_id')} has unexpected tools field")
            doc_id = str(row_norm.get("doc_id") or row_norm["prompt_id"])
            if doc_id in holdout_ids:
                raise ValueError(f"Leakage detected: doc_id {doc_id} appears in holdout set")
            audit_rows.append(row_norm)

        if tokenizer is not None:
            prompt_tok_counts.append(_verify_row_with_tokenizer(row_norm, tokenizer, max_prompt_tokens))
        kept.append(row_norm)

    if not kept:
        raise ValueError("Zero non-degenerate GRPO rows remain after filtering")

    if audit_rows and holdout_rows:
        require_disjoint_splits(audit_rows, holdout_rows)
    _check_ifeval_holdout_overlap(replay_rows, ifeval_eval_jsonl)

    train_rows, val_rows = _split_entity_disjoint(kept, val_fraction=val_fraction, seed=seed)
    train_doc_ids = {str(r.get("doc_id") or r["prompt_id"]) for r in train_rows}
    val_doc_ids = {str(r.get("doc_id") or r["prompt_id"]) for r in val_rows}
    if train_doc_ids & val_doc_ids:
        raise AssertionError("Train/val doc_id overlap detected after entity-disjoint split")

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "train.jsonl"
    val_out = out_dir / "val.jsonl"
    train_pq = out_dir / "train.parquet"
    val_pq = out_dir / "val.parquet"

    train_ser = [_format_grpo_row(r) for r in train_rows]
    val_ser = [_format_grpo_row(r) for r in val_rows]
    train_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_ser) + ("\n" if train_ser else ""),
        encoding="utf-8",
    )
    val_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_ser) + ("\n" if val_ser else ""),
        encoding="utf-8",
    )

    upload_files: list[tuple[Path, str]] = [
        (train_out, "train.jsonl"),
        (val_out, "val.jsonl"),
        (meta_dir / "dataset_stats.json", "metadata/dataset_stats.json"),
    ]
    if Dataset is not None and load_dataset is not None:
        features = _grpo_arrow_features()
        Dataset.from_list(train_ser, features=features).to_parquet(str(train_pq))
        if val_ser:
            Dataset.from_list(val_ser, features=features).to_parquet(str(val_pq))
            load_dataset("parquet", data_files={"train": str(train_pq), "validation": str(val_pq)})
            upload_files = [
                (train_pq, "train.parquet"),
                (val_pq, "val.parquet"),
                (meta_dir / "dataset_stats.json", "metadata/dataset_stats.json"),
            ]
        else:
            load_dataset("parquet", data_files={"train": str(train_pq)})
            upload_files = [
                (train_pq, "train.parquet"),
                (meta_dir / "dataset_stats.json", "metadata/dataset_stats.json"),
            ]

    prompt_tok_counts.sort()
    stats: dict[str, object] = {
        "input_groups_loaded": total_loaded,
        "input_groups": len(raw_rows),
        "dropped_duplicate_prompt_id": total_loaded - len(raw_rows),
        "kept_groups": len(kept),
        "dropped_degenerate": dropped_degenerate,
        "dropped_malformed": dropped_bad,
        "wc_matched_completions": wc_matched_completions,
        "train_groups": len(train_ser),
        "val_groups": len(val_ser),
        "train_by_group_type": dict(Counter(str(r["group_type"]) for r in train_ser)),
        "val_by_group_type": dict(Counter(str(r["group_type"]) for r in val_ser)),
        "train_by_source": dict(Counter(str(r["source"]) for r in train_ser)),
        "tokenizer_verified": tokenizer is not None,
        "prompt_token_max": prompt_tok_counts[-1] if prompt_tok_counts else None,
        "prompt_token_p95": prompt_tok_counts[min(len(prompt_tok_counts) - 1, int(0.95 * len(prompt_tok_counts)))]
        if prompt_tok_counts
        else None,
    }
    (meta_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if push_to_hub:
        if HfApi is None:
            raise ImportError("huggingface_hub is required for --push-to-hub")
        api = HfApi()
        api.create_repo(repo_id=push_to_hub, repo_type="dataset", private=True, exist_ok=True)
        for local_path, repo_path in upload_files:
            if local_path.exists() and local_path.stat().st_size > 0:
                api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=repo_path,
                    repo_id=push_to_hub,
                    repo_type="dataset",
                )
        logger.info("Uploaded Offline GRPO dataset to private HF repo %s", push_to_hub)

    return stats


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building Halo Offline GRPO datasets and White Circle shards."""
    parser = argparse.ArgumentParser(description="Build Halo 1.3.1 Stage-2 Offline GRPO dataset.")
    parser.add_argument("--export-wc-shards-dir", type=Path, default=None)
    parser.add_argument("--turn2-jsonl", nargs="+", type=Path, default=None)
    parser.add_argument("--shard-size", type=int, default=350)
    parser.add_argument("--rollout-jsonls", nargs="*", type=Path, default=[])
    parser.add_argument("--wc-sidecar-dir", type=Path, default=None)
    parser.add_argument("--wc-weight", type=float, default=0.15)
    parser.add_argument("--disjoint-from", nargs="*", type=Path, default=[])
    parser.add_argument("--ifeval-eval-jsonl", type=Path, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--max-prompt-tokens", type=int, default=12288)
    parser.add_argument("--val-fraction", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--push-to-hub", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    """Run Offline GRPO dataset builder / WC shard exporter CLI."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    if args.export_wc_shards_dir is not None:
        if args.turn2_jsonl is None:
            raise ValueError("--turn2-jsonl is required with --export-wc-shards-dir")
        res = export_whitecircle_shards(args.turn2_jsonl, args.export_wc_shards_dir, shard_size=args.shard_size)
        logger.info("White Circle shard export: %s", json.dumps(res, indent=2))
        return
    if not args.rollout_jsonls or args.out_dir is None:
        raise ValueError("--rollout-jsonls and --out-dir are required unless --export-wc-shards-dir is used")
    stats = build_grpo_dataset(
        rollout_jsonls=args.rollout_jsonls,
        out_dir=args.out_dir,
        wc_sidecar_dir=args.wc_sidecar_dir,
        wc_weight=args.wc_weight,
        disjoint_from=args.disjoint_from,
        ifeval_eval_jsonl=args.ifeval_eval_jsonl,
        tokenizer_id=args.tokenizer,
        max_prompt_tokens=args.max_prompt_tokens,
        val_fraction=args.val_fraction,
        seed=args.seed,
        push_to_hub=args.push_to_hub,
    )
    logger.info("GRPO dataset stats: %s", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
