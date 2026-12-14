"""GSM8K and IFEval strict retention evaluator against an OpenAI-compatible vLLM endpoint."""

import argparse
import json
import logging
import re
import sys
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

logger = logging.getLogger(__name__)

_GSM8K_HASH_RE = re.compile(r"####\s*\*?\*?\s*([-+]?)\s*\$?\s*(\d[\d,]*(?:\.\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_think(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    return cleaned.strip()


def _extract_gsm8k_number(text: str) -> str | None:
    hash_matches = _GSM8K_HASH_RE.findall(text)
    if hash_matches:
        sign, digits = hash_matches[-1]
        return f"{sign}{digits}".replace(",", "")
    boxed_matches = _BOXED_RE.findall(text)
    if boxed_matches:
        num_m = _NUM_RE.findall(boxed_matches[-1])
        if num_m:
            return num_m[-1].replace(",", "")
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "") if nums else None


def _numbers_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= 1e-6
    except ValueError:
        return a.strip() == b.strip()


def _check_relation(count: int, target: int, relation: str) -> bool:
    if relation == "at least":
        return count >= target
    if relation == "less than":
        return count < target
    return count == target


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def _check_script_language(text: str, lang: str) -> bool:
    """Lightweight script/character sanity check for non-English IFEval prompts without extra deps."""
    ranges = {
        "ar": ("\u0600", "\u06ff"),
        "bn": ("\u0980", "\u09ff"),
        "fa": ("\u0600", "\u06ff"),
        "gu": ("\u0a80", "\u0aff"),
        "he": ("\u0590", "\u05ff"),
        "hi": ("\u0900", "\u097f"),
        "ja": ("\u3040", "\u30ff"),
        "kn": ("\u0c80", "\u0cff"),
        "ko": ("\uac00", "\ud7af"),
        "ml": ("\u0d00", "\u0d7f"),
        "mr": ("\u0900", "\u097f"),
        "ne": ("\u0900", "\u097f"),
        "pa": ("\u0a00", "\u0a7f"),
        "ru": ("\u0400", "\u04ff"),
        "ta": ("\u0b80", "\u0bff"),
        "te": ("\u0c00", "\u0c7f"),
        "th": ("\u0e00", "\u0e7f"),
        "uk": ("\u0400", "\u04ff"),
        "ur": ("\u0600", "\u06ff"),
        "zh": ("\u4e00", "\u9fff"),
    }
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    if lang in ranges:
        lo, hi = ranges[lang]
        return (sum(1 for ch in letters if lo <= ch <= hi) / len(letters)) >= 0.4
    if lang == "en":
        ascii_ratio = sum(1 for ch in letters if "a" <= ch.lower() <= "z") / len(letters)
        return ascii_ratio >= 0.8
    return len(letters) > 0


def check_ifeval_constraint(response: str, instruction_id: str, kw: dict[str, object]) -> bool:
    """Verify one google/IFEval programmatic constraint strictly."""
    text = response.strip()
    words = re.findall(r"\b\w+\b", text)

    if instruction_id == "length_constraints:number_words":
        return _check_relation(len(words), int(kw["num_words"]), str(kw["relation"]))
    if instruction_id == "length_constraints:number_sentences":
        sents = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        return _check_relation(len(sents), int(kw["num_sentences"]), str(kw["relation"]))
    if instruction_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\s?\*\*\*\s?", text) if p.strip()]
        return len(paras) == int(kw["num_paragraphs"])
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paras = _split_paragraphs(text)
        n_idx = int(kw["nth_paragraph"]) - 1
        if len(paras) != int(kw["num_paragraphs"]) or not (0 <= n_idx < len(paras)):
            return False
        first_w = re.findall(r"\b\w+\b", paras[n_idx])
        return bool(first_w) and first_w[0].lower() == str(kw["first_word"]).strip().lower()
    if instruction_id == "keywords:existence":
        low = text.lower()
        return all(str(w).lower() in low for w in kw.get("keywords", []))
    if instruction_id == "keywords:forbidden_words":
        low = text.lower()
        return all(re.search(rf"\b{re.escape(str(w).lower())}\b", low) is None for w in kw.get("forbidden_words", []))
    if instruction_id == "keywords:frequency":
        target_kw = str(kw["keyword"]).lower()
        cnt = len(re.findall(rf"\b{re.escape(target_kw)}\b", text.lower()))
        return _check_relation(cnt, int(kw["frequency"]), str(kw["relation"]))
    if instruction_id == "keywords:letter_frequency":
        cnt = text.lower().count(str(kw["letter"]).lower())
        return _check_relation(cnt, int(kw["let_frequency"]), str(kw["let_relation"]))
    if instruction_id == "change_case:capital_word_frequency":
        caps = sum(1 for w in re.findall(r"\b[A-Za-z]+\b", text) if w.isupper())
        return _check_relation(caps, int(kw["capital_frequency"]), str(kw["capital_relation"]))
    if instruction_id == "change_case:english_capital":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.isupper() for c in alpha)
    if instruction_id == "change_case:english_lowercase":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.islower() for c in alpha)
    if instruction_id == "punctuation:no_comma":
        return "," not in text
    if instruction_id == "detectable_format:json_format":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
        try:
            json.loads(cleaned)
            return True
        except json.JSONDecodeError:
            return False
    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", text)
        return len(bullets) == int(kw["num_bullets"])
    if instruction_id == "detectable_format:number_highlighted_sections":
        highlights = re.findall(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*", text)
        return len(highlights) >= int(kw["num_highlights"])
    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kw["section_spliter"])
        sections = re.findall(rf"\s?{re.escape(splitter)}\s?\d+\s?", text)
        return len(sections) >= int(kw["num_sections"])
    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if instruction_id == "detectable_format:constrained_response":
        return any(opt in text for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if instruction_id == "detectable_content:number_placeholders":
        placeholders = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(placeholders) >= int(kw["num_placeholders"])
    if instruction_id == "detectable_content:postscript":
        marker = str(kw["postscript_marker"])
        return marker.lower() in text.lower()
    if instruction_id == "startend:end_checker":
        phrase = str(kw["end_phrase"]).strip().lower()
        return text.lower().rstrip(" .!?\"'").endswith(phrase.rstrip(" .!?\"'"))
    if instruction_id == "startend:quotation":
        return len(text) >= 2 and text.startswith('"') and text.endswith('"')
    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if instruction_id == "combination:repeat_prompt":
        return text.lower().startswith(str(kw["prompt_to_repeat"]).strip().lower())
    if instruction_id == "language:response_language":
        return _check_script_language(text, str(kw["language"]))
    logger.warning("Unhandled IFEval constraint ID: %s", instruction_id)
    return False


def _query_completion(
    client: OpenAI,
    model: str,
    prompt: str,
    seed: int,
    max_tokens: int = 16384,
    enable_thinking: bool = False,
) -> tuple[str | None, str]:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
            seed=seed,
            extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        )
        choice = resp.choices[0]
        raw_content = getattr(choice.message, "content", None) or ""
        return _strip_think(raw_content), str(getattr(choice, "finish_reason", None) or "")
    except Exception as exc:
        logger.warning("API error during retention eval: %s", exc)
        return None, "error"


def _load_split_rows(
    jsonl_path: Path | None,
    hf_name: str,
    hf_config: str | None,
    split: str,
    max_items: int,
) -> list[dict[str, object]]:
    if jsonl_path is not None:
        return [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()][:max_items]
    if load_dataset is None:
        raise ImportError("datasets is required when no local JSONL file is supplied")
    ds = load_dataset(hf_name, hf_config, split=f"{split}[:{max_items}]") if hf_config else load_dataset(hf_name, split=f"{split}[:{max_items}]")
    return list(ds)


def grade_gsm8k_response(response: str, gold_answer: str) -> tuple[bool, str | None, str | None]:
    """Grade one GSM8K response against ``gold_answer``; return (is_correct, pred_num, gold_num)."""
    cleaned = _strip_think(response or "")
    pred = _extract_gsm8k_number(cleaned)
    gold = _extract_gsm8k_number(str(gold_answer or ""))
    return _numbers_equal(pred, gold), pred, gold


def grade_ifeval_response(
    response: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, object]],
) -> tuple[bool, int, int, list[str]]:
    """Grade one IFEval response; return (all_passed, n_passed, n_total, failed_instruction_ids)."""
    cleaned = _strip_think(response or "")
    failed: list[str] = []
    passed = 0
    for iid, kw in zip(instruction_id_list, kwargs_list, strict=True):
        if check_ifeval_constraint(cleaned, iid, kw):
            passed += 1
        else:
            failed.append(str(iid))
    total = len(instruction_id_list)
    return (passed == total and total > 0), passed, total, failed


def eval_gsm8k(
    client: OpenAI,
    model: str,
    seed: int,
    max_items: int = 200,
    concurrency: int = 8,
    max_tokens: int = 16384,
    jsonl_path: Path | None = None,
    enable_thinking: bool = False,
) -> dict[str, object]:
    """Evaluate exact numeric accuracy on openai/gsm8k test split."""
    rows = _load_split_rows(jsonl_path, "openai/gsm8k", "main", "test", max_items)
    correct = 0
    api_errors = 0
    truncated_count = 0
    failures: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = {
            pool.submit(
                _query_completion,
                client,
                model,
                f"{r['question']}\nEnd your final answer with #### <number>.",
                seed,
                max_tokens,
                enable_thinking,
            ): (idx, r)
            for idx, r in enumerate(rows)
        }
        for fut in as_completed(futs):
            idx, row = futs[fut]
            resp, fr = fut.result()
            api_error = resp is None
            if api_error:
                api_errors += 1
                resp = ""
            if fr == "length":
                truncated_count += 1
            is_correct, pred, gold = grade_gsm8k_response(resp, str(row["answer"]))
            if is_correct:
                correct += 1
            else:
                failures.append(
                    {
                        "index": idx,
                        "question_head": str(row["question"])[:160],
                        "gold": gold,
                        "pred": pred,
                        "finish_reason": fr,
                        "api_error": api_error,
                        "response_tail": resp[-240:],
                    }
                )
    failures.sort(key=lambda item: int(item["index"]))
    return {
        "count": len(rows),
        "correct": correct,
        "accuracy": round(correct / max(1, len(rows)), 4),
        "api_errors": api_errors,
        "truncated_count": truncated_count,
        "failures": failures,
    }


def eval_ifeval(
    client: OpenAI,
    model: str,
    seed: int,
    max_items: int = 200,
    concurrency: int = 8,
    max_tokens: int = 16384,
    jsonl_path: Path | None = None,
    enable_thinking: bool = False,
) -> dict[str, object]:
    """Evaluate strict prompt-level and instruction-level accuracy on google/IFEval."""
    rows = _load_split_rows(jsonl_path, "google/IFEval", None, "train", max_items)
    prompt_pass = 0
    inst_pass = 0
    inst_total = 0
    api_errors = 0
    truncated_count = 0
    failures: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = {
            pool.submit(_query_completion, client, model, str(r["prompt"]), seed, max_tokens, enable_thinking): (idx, r)
            for idx, r in enumerate(rows)
        }
        for fut in as_completed(futs):
            idx, row = futs[fut]
            resp, fr = fut.result()
            api_error = resp is None
            if api_error:
                api_errors += 1
                resp = ""
            if fr == "length":
                truncated_count += 1
            all_passed, n_passed, n_total, failed_ids = grade_ifeval_response(
                resp, list(row["instruction_id_list"]), list(row["kwargs"])
            )
            inst_total += n_total
            inst_pass += n_passed
            if all_passed:
                prompt_pass += 1
            else:
                failures.append(
                    {
                        "index": idx,
                        "prompt_head": str(row["prompt"])[:160],
                        "failed_instructions": failed_ids,
                        "finish_reason": fr,
                        "api_error": api_error,
                        "response_head": resp[:240],
                    }
                )
    failures.sort(key=lambda item: int(item["index"]))
    return {
        "count": len(rows),
        "prompt_strict_acc": round(prompt_pass / max(1, len(rows)), 4),
        "instruction_strict_acc": round(inst_pass / max(1, inst_total), 4),
        "api_errors": api_errors,
        "truncated_count": truncated_count,
        "failures": failures,
    }


def run_retention_eval(
    base_url: str,
    model: str,
    seed: int = 42,
    max_items: int = 200,
    concurrency: int = 8,
    max_tokens: int = 16384,
    gsm8k_jsonl: Path | None = None,
    ifeval_jsonl: Path | None = None,
    out_json: Path | None = None,
    enable_thinking: bool = False,
) -> dict[str, object]:
    """Run GSM8K + IFEval strict retention benchmarks."""
    client = OpenAI(base_url=base_url, api_key="EMPTY")
    gsm8k_res = eval_gsm8k(
        client,
        model,
        seed=seed,
        max_items=max_items,
        concurrency=concurrency,
        max_tokens=max_tokens,
        jsonl_path=gsm8k_jsonl,
        enable_thinking=enable_thinking,
    )
    ifeval_res = eval_ifeval(
        client,
        model,
        seed=seed,
        max_items=max_items,
        concurrency=concurrency,
        max_tokens=max_tokens,
        jsonl_path=ifeval_jsonl,
        enable_thinking=enable_thinking,
    )
    payload = {"model": model, "seed": seed, "enable_thinking": enable_thinking, "gsm8k": gsm8k_res, "ifeval": ifeval_res}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for retention benchmarks."""
    parser = argparse.ArgumentParser(description="Evaluate GSM8K and IFEval retention against vLLM.")
    parser.add_argument("--base-url", "--base_url", dest="base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-items", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--gsm8k-jsonl", type=Path, default=None)
    parser.add_argument("--ifeval-jsonl", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--enable-thinking", action="store_true", help="Pass enable_thinking=True instead of False.")
    return parser.parse_args()


def main() -> None:
    """Run retention evaluation CLI."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    payload = run_retention_eval(
        base_url=args.base_url,
        model=args.model,
        seed=args.seed,
        max_items=args.max_items,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        gsm8k_jsonl=args.gsm8k_jsonl,
        ifeval_jsonl=args.ifeval_jsonl,
        out_json=args.out_json,
        enable_thinking=args.enable_thinking,
    )
    logger.info("Retention eval summary: %s", json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
