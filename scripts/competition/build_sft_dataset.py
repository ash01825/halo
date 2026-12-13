"""Assemble Halo 1.3.1 Stage-1 packed LoRA SFT datasets (domain + general replay, Arrow-uniform schema)."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import random
from collections import Counter
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

try:
    from huggingface_hub import HfApi
except ImportError:
    HfApi = None

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None

from scripts.competition.perturbator import require_disjoint_splits  # noqa: E402
from scripts.competition.protocol import SYSTEM_PROMPT, TOOLS_JSON  # noqa: E402
from scripts.competition.verifier import parse_verdict_json  # noqa: E402

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _row_char_length(messages: list[dict[str, object]], tools: str | None) -> int:
    total = len(tools or "")
    for m in messages:
        total += len(str(m.get("content") or ""))
        total += len(str(m.get("reasoning_content") or ""))
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return total


def _validate_audit_row(row: dict[str, object]) -> None:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 4:
        raise ValueError(f"Row {row.get('id')}: invalid messages list")
    if msgs[0].get("role") != "system" or msgs[0].get("content") != SYSTEM_PROMPT:
        raise ValueError(f"Row {row.get('id')}: system prompt does not match protocol.SYSTEM_PROMPT")
    if row.get("tools") != TOOLS_JSON:
        raise ValueError(f"Row {row.get('id')}: tools field does not match protocol.TOOLS_JSON")
    final_msg = msgs[-1]
    if final_msg.get("role") != "assistant":
        raise ValueError(f"Row {row.get('id')}: final message must be assistant")
    parsed, err = parse_verdict_json(str(final_msg.get("content") or ""))
    if parsed is None:
        raise ValueError(f"Row {row.get('id')}: invalid Turn-2 JSON verdict ({err})")


def _load_hf_replay_rows(n_replay: int, gsm8k_fraction: float, seed: int) -> list[dict[str, object]]:
    """Sample clean UltraChat 200K + GSM8K replay rows with `tools: None`."""
    if n_replay <= 0:
        return []
    if load_dataset is None:
        raise ImportError("datasets is required to load HF replay rows")

    rng = random.Random(seed)
    n_gsm = min(n_replay, max(0, round(n_replay * gsm8k_fraction)))
    n_ultra = n_replay - n_gsm
    out: list[dict[str, object]] = []

    if n_gsm > 0:
        gsm_ds = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed)
        for idx, ex in enumerate(gsm_ds):
            if len(out) >= n_gsm:
                break
            q = str(ex.get("question") or "").strip()
            a = str(ex.get("answer") or "").strip()
            if not q or "####" not in a:
                continue
            out.append(
                {
                    "id": f"replay_gsm8k_{idx}",
                    "source": "replay_gsm8k",
                    "origin": "general_replay",
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                    "tools": None,
                }
            )

    if n_ultra > 0:
        ultra_ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=seed)
        added_ultra = 0
        for idx, ex in enumerate(ultra_ds):
            if added_ultra >= n_ultra:
                break
            msgs = ex.get("messages") or []
            if (
                not isinstance(msgs, list)
                or len(msgs) < 2
                or len(msgs) > 8
                or any(not str(m.get("content") or "").strip() for m in msgs)
            ):
                continue
            clean_msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in msgs]
            if clean_msgs[0]["role"] != "user" or clean_msgs[-1]["role"] != "assistant":
                continue
            out.append(
                {
                    "id": f"replay_ultrachat_{idx}",
                    "source": "replay_ultrachat",
                    "origin": "general_replay",
                    "messages": clean_msgs,
                    "tools": None,
                }
            )
            added_ultra += 1

    rng.shuffle(out)
    return out


def _format_serialized_row(row: dict[str, object]) -> dict[str, object]:
    tools_val = row.get("tools")
    if tools_val is not None and not isinstance(tools_val, str):
        tools_val = json.dumps(tools_val, ensure_ascii=False)
    return {
        "id": str(row.get("id") or ""),
        "source": str(row.get("source") or ""),
        "origin": str(row.get("origin") or ""),
        "messages": json.dumps(row["messages"], ensure_ascii=False),
        "tools": tools_val,
    }


def _check_id_disjoint(a: list[dict[str, object]], b: list[dict[str, object]], label: str) -> None:
    ids_a = {str(r.get("id") or "") for r in a if r.get("id")}
    ids_b = {str(r.get("id") or "") for r in b if r.get("id")}
    overlap = sorted(ids_a & ids_b)
    if overlap:
        raise ValueError(f"ID overlap ({label}): {overlap[:10]}")


def _messages_for_template(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    """Parse OpenAI wire-form JSON string `function.arguments` into dicts for Jinja chat templates."""
    out: list[dict[str, object]] = []
    for msg in messages:
        copied = dict(msg)
        tcs = copied.get("tool_calls")
        if isinstance(tcs, list):
            parsed_tcs: list[dict[str, object]] = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                tc_copy = dict(tc)
                fn = tc_copy.get("function")
                if isinstance(fn, dict):
                    fn_copy = dict(fn)
                    raw_args = fn_copy.get("arguments")
                    if isinstance(raw_args, str):
                        with contextlib.suppress(json.JSONDecodeError):
                            fn_copy["arguments"] = json.loads(raw_args)
                    tc_copy["function"] = fn_copy
                parsed_tcs.append(tc_copy)
            copied["tool_calls"] = parsed_tcs
        out.append(copied)
    return out


def _filter_length(
    rows: list[dict[str, object]],
    max_chars: int,
    max_tokens: int,
    tokenizer_id: str | None,
) -> tuple[list[dict[str, object]], int]:
    tokenizer = None
    if tokenizer_id:
        if AutoTokenizer is None:
            logger.warning("transformers not installed; falling back to max_chars=%d", max_chars)
        else:
            try:
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
            except Exception as exc:
                logger.warning("Could not load tokenizer %s (%s); falling back to max_chars=%d", tokenizer_id, exc, max_chars)
    else:
        logger.warning("No --tokenizer supplied; filtering rows by character proxy max_chars=%d", max_chars)

    kept: list[dict[str, object]] = []
    dropped = 0
    for r in rows:
        msgs = r["messages"]
        tools_val = r.get("tools")
        if tokenizer is not None:
            kwargs: dict[str, object] = {"tokenize": False, "add_generation_prompt": False}
            if tools_val:
                kwargs["tools"] = json.loads(str(tools_val))
            rendered = tokenizer.apply_chat_template(_messages_for_template(msgs), **kwargs)
            n_tokens = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
            if n_tokens > max_tokens:
                dropped += 1
                continue
        elif _row_char_length(msgs, str(tools_val) if tools_val else None) > max_chars:
            dropped += 1
            continue
        kept.append(r)
    return kept, dropped


def _balance_clean_rows(
    rows: list[dict[str, object]],
    target_clean_ratio: float,
    seed: int,
) -> tuple[list[dict[str, object]], int, float]:
    """Cap excess plain `origin == 'clean'` rows while keeping 100% of `clean_ulp_trap` and `clean_trap`."""
    error_rows: list[dict[str, object]] = []
    protected_clean: list[dict[str, object]] = []
    plain_clean: list[dict[str, object]] = []
    for r in rows:
        parsed, _ = parse_verdict_json(str(r["messages"][-1].get("content") or ""))
        verdict = parsed["verdict"] if parsed else ""
        if verdict == "CLEAN":
            if str(r.get("origin") or "") == "clean":
                plain_clean.append(r)
            else:
                protected_clean.append(r)
        else:
            error_rows.append(r)

    dropped = 0
    if 0.0 < target_clean_ratio < 1.0 and error_rows:
        max_clean = round(len(error_rows) * target_clean_ratio / (1.0 - target_clean_ratio))
        allowed_plain = max(0, max_clean - len(protected_clean))
        if len(plain_clean) > allowed_plain:
            rng = random.Random(seed)
            shuffled_plain = list(plain_clean)
            rng.shuffle(shuffled_plain)
            dropped = len(plain_clean) - allowed_plain
            plain_clean = shuffled_plain[:allowed_plain]

    balanced = error_rows + protected_clean + plain_clean
    total_clean = len(protected_clean) + len(plain_clean)
    clean_ratio = round(total_clean / max(len(balanced), 1), 4)
    return balanced, dropped, clean_ratio


def build_sft_dataset(
    train_sft_jsonl: Path,
    val_sft_jsonl: Path | None,
    out_dir: Path,
    disjoint_from: list[Path] | None = None,
    replay_ratio: float = 0.20,
    gsm8k_fraction: float = 0.35,
    seed: int = 42,
    max_chars: int = 40000,
    max_tokens: int = 16384,
    tokenizer_id: str | None = None,
    target_clean_ratio: float = 0.42,
    skip_replay: bool = False,
    replay_local_jsonl: Path | None = None,
    push_to_hub: str | None = None,
) -> dict[str, object]:
    """Validate, mix general replay, enforce split isolation, and write Halo-ready train/val JSONLs."""
    train_audit = _read_jsonl(train_sft_jsonl)
    val_audit = _read_jsonl(val_sft_jsonl) if (val_sft_jsonl and val_sft_jsonl.exists()) else []

    for r in train_audit + val_audit:
        _validate_audit_row(r)

    if val_audit:
        _check_id_disjoint(train_audit, val_audit, "train vs val")
        require_disjoint_splits(train_audit, val_audit)

    holdout_rows: list[dict[str, object]] = []
    for p in disjoint_from or []:
        holdout_rows.extend(_read_jsonl(p))
    if holdout_rows:
        _check_id_disjoint(train_audit + val_audit, holdout_rows, "sft vs holdout")
        require_disjoint_splits(train_audit + val_audit, holdout_rows)

    train_audit_filt, train_dropped_len = _filter_length(train_audit, max_chars, max_tokens, tokenizer_id)
    val_audit_filt, val_dropped_len = _filter_length(val_audit, max_chars, max_tokens, tokenizer_id)
    train_audit_bal, train_dropped_clean, train_clean_ratio = _balance_clean_rows(
        train_audit_filt, target_clean_ratio, seed
    )

    replay_rows: list[dict[str, object]] = []
    if not skip_replay and replay_ratio > 0.0 and train_audit_bal:
        target_replay = round(len(train_audit_bal) * replay_ratio / max(1.0 - replay_ratio, 1e-6))
        if replay_local_jsonl is not None:
            local_replay = _read_jsonl(replay_local_jsonl)
            rng = random.Random(seed)
            rng.shuffle(local_replay)
            replay_rows = [
                {
                    "id": str(r.get("id") or f"replay_local_{i}"),
                    "source": str(r.get("source") or "replay_local"),
                    "origin": "general_replay",
                    "messages": r["messages"],
                    "tools": None,
                }
                for i, r in enumerate(local_replay[:target_replay])
            ]
        else:
            replay_rows = _load_hf_replay_rows(target_replay, gsm8k_fraction, seed)
        replay_rows, _ = _filter_length(replay_rows, max_chars, max_tokens, tokenizer_id)

    rng = random.Random(seed)
    combined_train = list(train_audit_bal) + list(replay_rows)
    rng.shuffle(combined_train)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "train.jsonl"
    val_out = out_dir / "val.jsonl"

    train_ser = [_format_serialized_row(r) for r in combined_train]
    val_ser = [_format_serialized_row(r) for r in val_audit_filt]

    train_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_ser) + ("\n" if train_ser else ""),
        encoding="utf-8",
    )
    val_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_ser) + ("\n" if val_ser else ""),
        encoding="utf-8",
    )

    stats = {
        "train_total": len(train_ser),
        "train_audit": len(train_audit_bal),
        "train_audit_clean_ratio": train_clean_ratio,
        "train_dropped_clean_balance": train_dropped_clean,
        "train_replay": len(replay_rows),
        "train_replay_fraction": round(len(replay_rows) / max(len(train_ser), 1), 4),
        "train_dropped_length": train_dropped_len,
        "val_total": len(val_ser),
        "val_dropped_length": val_dropped_len,
        "train_by_source": dict(Counter(str(r["source"]) for r in train_ser)),
        "train_by_origin": dict(Counter(str(r["origin"]) for r in train_ser)),
        "val_by_source": dict(Counter(str(r["source"]) for r in val_ser)),
        "disjoint_checked_files": [str(p) for p in (disjoint_from or [])],
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if push_to_hub:
        if HfApi is None:
            raise ImportError("huggingface_hub is required for --push-to-hub")
        api = HfApi()
        api.create_repo(repo_id=push_to_hub, repo_type="dataset", private=True, exist_ok=True)
        for fname in ("train.jsonl", "val.jsonl", "dataset_stats.json"):
            fpath = out_dir / fname
            if fpath.exists() and fpath.stat().st_size > 0:
                api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=push_to_hub, repo_type="dataset")
        logger.info("Uploaded SFT dataset to private HF repo %s", push_to_hub)

    return stats


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building Halo 1.3.1 SFT datasets."""
    parser = argparse.ArgumentParser(description="Build Halo-ready Stage-1 SFT train/val JSONLs.")
    parser.add_argument("--train-sft-jsonl", type=Path, required=True)
    parser.add_argument("--val-sft-jsonl", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--disjoint-from", nargs="*", type=Path, default=[])
    parser.add_argument("--replay-ratio", type=float, default=0.20)
    parser.add_argument("--gsm8k-fraction", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-chars", type=int, default=40000)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--target-clean-ratio", type=float, default=0.42)
    parser.add_argument("--skip-replay", action="store_true")
    parser.add_argument("--replay-local-jsonl", type=Path, default=None)
    parser.add_argument("--push-to-hub", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    """Run SFT dataset builder CLI."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    stats = build_sft_dataset(
        train_sft_jsonl=args.train_sft_jsonl,
        val_sft_jsonl=args.val_sft_jsonl,
        out_dir=args.out_dir,
        disjoint_from=args.disjoint_from,
        replay_ratio=args.replay_ratio,
        gsm8k_fraction=args.gsm8k_fraction,
        seed=args.seed,
        max_chars=args.max_chars,
        max_tokens=args.max_tokens,
        tokenizer_id=args.tokenizer,
        target_clean_ratio=args.target_clean_ratio,
        skip_replay=args.skip_replay,
        replay_local_jsonl=args.replay_local_jsonl,
        push_to_hub=args.push_to_hub,
    )
    logger.info("SFT dataset stats: %s", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
