#!/usr/bin/env python
"""Unit tests for Phase D0 eval polish and Phase D1 Factorized Offline GRPO pipeline."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from scripts.competition import build_grpo_dataset as grpo_bld
from scripts.competition import eval_retention as ret
from scripts.competition import generate_grpo_rollouts as grpo_gen
from scripts.competition.protocol import TOOLS_JSON


def _audit_item(
    item_id: str = "sec_1",
    cik: str = "0000001234",
    source: str = "sec_edgar",
    origin: str = "clean",
) -> dict[str, object]:
    return {
        "id": item_id,
        "source": source,
        "origin": origin,
        "wrapper": "markdown_table",
        "length_bucket": "short",
        "split": "train_val",
        "metadata": {"cik": cik, "company_name": f"Co {cik}"}
        if source == "sec_edgar"
        else {"journal_key": cik, "pmcid": item_id},
        "document_text": (
            "Revenue breakdown (in millions): Product A = 142, Product B = 158, Product C = 200, "
            "Total revenue = 500. Net income = 85."
        ),
        "ground_truth": {"verdict": "CLEAN", "findings": []},
    }


def _make_choice(
    content: str = "",
    tool_calls: list[dict[str, object]] | None = None,
    reasoning_content: str | None = None,
    finish_reason: str = "stop",
) -> SimpleNamespace:
    tcs = [
        SimpleNamespace(
            id=tc["id"],
            type="function",
            function=SimpleNamespace(name=tc["name"], arguments=tc["arguments"]),
        )
        for tc in (tool_calls or [])
    ]
    msg = SimpleNamespace(content=content, tool_calls=tcs, reasoning_content=reasoning_content)
    return SimpleNamespace(message=msg, finish_reason=finish_reason)


class _MultiChoiceFakeClient:
    def __init__(self, responses: list[list[SimpleNamespace]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        choices = self.responses.pop(0)
        return SimpleNamespace(choices=choices)


_VALID_PY_A = (
    "from decimal import Decimal\n"
    "s = Decimal('142') + Decimal('158') + Decimal('200')\n"
    "print(f'total={s}, net=85')\n"
)
_VALID_PY_B = (
    "from decimal import Decimal\n"
    "x = Decimal('142') + Decimal('158') + Decimal('200')\n"
    "print('total=' + str(x) + ', net=85  ')\n"
)
_CRASH_PY = "from decimal import Decimal\nprint(1 / 0)\n"
_UNGROUNDED_PY = "print('ok 123')\n"
_CLEAN_JSON = 'Verified against stdout.\n```json\n{"verdict": "CLEAN", "findings": []}\n```'
_BAD_FP_JSON = (
    'Discrepancy found.\n```json\n{"verdict": "ERROR_FOUND", "findings": '
    '[{"error_type": "ARITHMETIC_SUM", "claim_text": "Total = 500", '
    '"reported_value": 500.0, "computed_value": 490.0, "tolerance": 0.5}]}\n```'
)


@pytest.mark.cpu
def test_d0_eval_scripts_run_outside_repo_cwd() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    for script in ("eval_auditor.py", "eval_retention.py"):
        proc = subprocess.run(
            [sys.executable, str(repo_root / "scripts" / "competition" / script), "--help"],
            cwd="/tmp",
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


@pytest.mark.cpu
def test_d0_retention_grading_and_failure_logs(tmp_path: Path) -> None:
    ok_gsm, pred, gold = ret.grade_gsm8k_response("<think>99</think>\nFinal #### $1,250", "#### 1250")
    assert ok_gsm is True
    assert pred == "1250"
    assert gold == "1250"

    all_ok, n_pass, n_tot, failed = ret.grade_ifeval_response(
        "Hello world",
        ["punctuation:no_comma", "keywords:existence"],
        [{}, {"keywords": ["missingword"]}],
    )
    assert all_ok is False
    assert n_pass == 1
    assert n_tot == 2
    assert failed == ["keywords:existence"]

    gsm_path = tmp_path / "gsm.jsonl"
    gsm_path.write_text(
        json.dumps({"question": "2+2?", "answer": "#### 4"}) + "\n" + json.dumps({"question": "3+3?", "answer": "#### 6"}) + "\n",
        encoding="utf-8",
    )
    if_path = tmp_path / "if.jsonl"
    if_path.write_text(
        json.dumps({"prompt": "Say ok without comma", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )
    client = _MultiChoiceFakeClient(
        [
            [_make_choice("#### 4")],
            [_make_choice("#### 5", finish_reason="length")],
            [_make_choice("oops, comma")],
        ]
    )
    out_json = tmp_path / "ret.json"
    orig_openai = ret.OpenAI
    ret.OpenAI = lambda **kwargs: client  # type: ignore[assignment]
    try:
        payload = ret.run_retention_eval(
            base_url="http://mock/v1",
            model="mock",
            gsm8k_jsonl=gsm_path,
            ifeval_jsonl=if_path,
            out_json=out_json,
            concurrency=1,
        )
    finally:
        ret.OpenAI = orig_openai  # type: ignore[assignment]
    assert payload["gsm8k"]["accuracy"] == 0.5
    assert payload["gsm8k"]["truncated_count"] == 1
    assert len(payload["gsm8k"]["failures"]) == 1
    assert payload["gsm8k"]["failures"][0]["index"] == 1
    assert payload["gsm8k"]["failures"][0]["finish_reason"] == "length"
    assert payload["ifeval"]["prompt_strict_acc"] == 0.0
    assert payload["ifeval"]["failures"][0]["failed_instructions"] == ["punctuation:no_comma"]


@pytest.mark.cpu
def test_turn1_penalties_and_stdout_dedup_broadcast(tmp_path: Path) -> None:
    item = _audit_item()
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(json.dumps(item) + "\n", encoding="utf-8")

    # G=6 Turn-1 samples:
    # 0: length truncation -> -1.0
    # 1: empty {} args -> -1.0
    # 2: sandbox crash -> -0.9
    # 3: ungrounded -> -0.5
    # 4 & 5: two distinct scripts producing identical normalized stdout -> ONE greedy Turn-2 call, +1.0 broadcast!
    t1_choices = [
        _make_choice("", [{"id": "c0", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY_A})}], finish_reason="length"),
        _make_choice("", [{"id": "c1", "name": "run_python", "arguments": "{}"}], finish_reason="stop"),
        _make_choice("", [{"id": "c2", "name": "run_python", "arguments": json.dumps({"code": _CRASH_PY})}], finish_reason="stop"),
        _make_choice("", [{"id": "c3", "name": "run_python", "arguments": json.dumps({"code": _UNGROUNDED_PY})}], finish_reason="stop"),
        _make_choice("", [{"id": "c4", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY_A})}], finish_reason="stop"),
        _make_choice("", [{"id": "c5", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY_B})}], finish_reason="stop"),
    ]
    greedy_t2 = [_make_choice(_CLEAN_JSON, finish_reason="stop")]
    # Turn-2 group (G=6): clean, fp, extra tool call, truncated, invalid json, clean
    t2_choices = [
        _make_choice(_CLEAN_JSON, finish_reason="stop"),
        _make_choice(_BAD_FP_JSON, finish_reason="stop"),
        _make_choice("", [{"id": "cx", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY_A})}], finish_reason="stop"),
        _make_choice(_CLEAN_JSON, finish_reason="length"),
        _make_choice("not json", finish_reason="stop"),
        _make_choice(_CLEAN_JSON, finish_reason="stop"),
    ]
    client = _MultiChoiceFakeClient([t1_choices, greedy_t2, t2_choices])

    orig_openai = grpo_gen.OpenAI
    grpo_gen.OpenAI = lambda **kwargs: client  # type: ignore[assignment]
    try:
        out_dir = tmp_path / "rollouts"
        summary = grpo_gen.generate_grpo_rollouts(
            base_url="http://mock/v1",
            model="mock",
            train_jsonl=train_jsonl,
            out_dir=out_dir,
            group_size=6,
            max_audit_prompts=1,
            max_turn2_prompts=1,
            max_replay_prompts=0,
            concurrency=1,
        )
    finally:
        grpo_gen.OpenAI = orig_openai  # type: ignore[assignment]

    # Exactly 3 LLM calls total: 1 Turn-1 batch + 1 deduplicated greedy Turn-2 + 1 Turn-2 batch.
    assert len(client.calls) == 3
    assert summary["stdout_dedup_savings_ratio"] == 2.0

    t1_row = json.loads((out_dir / "turn1_rollouts.jsonl").read_text(encoding="utf-8").strip())
    assert t1_row["rewards"] == [-1.0, -1.0, -0.9, -0.5, 1.0, 1.0]
    assert t1_row["tools"] == TOOLS_JSON

    t2_row = json.loads((out_dir / "turn2_rollouts.jsonl").read_text(encoding="utf-8").strip())
    assert t2_row["doc_id"] == item["id"]
    assert t2_row["rewards"] == [1.0, -1.0, -1.0, -1.0, -1.0, 1.0]


@pytest.mark.cpu
def test_mixed_mode_replay_purity_and_grpo_dataset_builder(tmp_path: Path) -> None:
    gsm_path = tmp_path / "gsm_train.jsonl"
    gsm_path.write_text(
        json.dumps({"question": "1+1?", "answer": "#### 2"}) + "\n" + json.dumps({"question": "2+3?", "answer": "#### 5"}) + "\n",
        encoding="utf-8",
    )
    if_path = tmp_path / "if_tail.jsonl"
    if_path.write_text(
        json.dumps({"key": 500, "prompt": "Say hi cleanly", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )
    if_eval_path = tmp_path / "if_eval.jsonl"
    if_eval_path.write_text(
        json.dumps({"key": 10, "prompt": "Eval prompt 10", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )

    specs = grpo_gen.load_replay_prompts(
        3,
        seed=42,
        gsm8k_local_jsonl=gsm_path,
        ifeval_local_jsonl=if_path,
    )
    # GSM8K index 0 -> think=True; IFEval index 0 -> think=True (pure per group)
    assert len(specs) == 2
    assert specs[0]["enable_thinking"] is True
    assert specs[1]["enable_thinking"] is True

    # Test _generate_replay_group directly for both think=True and think=False purity.
    c_think = _MultiChoiceFakeClient(
        [[_make_choice("#### 2", reasoning_content="1+1=2"), _make_choice("#### 3", reasoning_content="wrong")]]
    )
    row_think, _ = grpo_gen._generate_replay_group(
        c_think, "mock", {**specs[0], "enable_thinking": True}, group_size=2, temperature=0.8, max_tokens=256, seed=42
    )
    assert row_think["tools"] is None
    assert row_think["rewards"] == [1.0, -0.5]
    assert all("reasoning_content" in comp[0] for comp in row_think["completions"])

    c_nothink = _MultiChoiceFakeClient(
        [[_make_choice("hi", reasoning_content="ignored"), _make_choice("hi, there", reasoning_content="ignored")]]
    )
    row_nothink, _ = grpo_gen._generate_replay_group(
        c_nothink, "mock", {**specs[1], "enable_thinking": False}, group_size=2, temperature=0.8, max_tokens=256, seed=42
    )
    assert row_nothink["rewards"] == [1.0, -0.5]
    assert all("reasoning_content" not in comp[0] for comp in row_nothink["completions"])

    # Verify WC shard export + sidecar merge surviving dropped completions + entity-disjoint train/val split.
    doc1_t1 = {
        "prompt_id": "doc_1",
        "doc_id": "doc_1",
        "group_type": "turn1_codegen",
        "source": "sec_edgar",
        "origin": "clean",
        "metadata": {"cik": "0001"},
        "prompt": [{"role": "user", "content": "audit 1"}],
        "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
        "rewards": [1.0, -0.5],
        "tools": TOOLS_JSON,
    }
    doc1_t2 = {
        "prompt_id": "doc_1__t2",
        "doc_id": "doc_1",
        "group_type": "turn2_verdict",
        "source": "sec_edgar",
        "origin": "clean",
        "metadata": {"cik": "0001"},
        "prompt": [{"role": "user", "content": "audit 1 t2"}],
        "completions": [
            [{"role": "assistant", "content": "clean verdict"}],
            [{"role": "assistant", "content": "dropped by wc"}],
            [{"role": "assistant", "content": "bad verdict"}],
        ],
        "rewards": [1.0, 0.2, -1.0],
        "tools": TOOLS_JSON,
    }
    doc2_t1 = {
        "prompt_id": "doc_2",
        "doc_id": "doc_2",
        "group_type": "turn1_codegen",
        "source": "pmc_oa",
        "origin": "clean",
        "metadata": {"journal_key": "j2"},
        "prompt": [{"role": "user", "content": "audit 2"}],
        "completions": [[{"role": "assistant", "content": "c"}], [{"role": "assistant", "content": "d"}]],
        "rewards": [1.0, -1.0],
        "tools": TOOLS_JSON,
    }
    degen_row = {
        "prompt_id": "doc_degen",
        "doc_id": "doc_degen",
        "group_type": "turn1_codegen",
        "source": "pmc_oa",
        "origin": "clean",
        "metadata": {"journal_key": "j3"},
        "prompt": [{"role": "user", "content": "degen"}],
        "completions": [[{"role": "assistant", "content": "x"}], [{"role": "assistant", "content": "y"}]],
        "rewards": [1.0, 1.0],
        "tools": TOOLS_JSON,
    }

    r_t1 = tmp_path / "t1.jsonl"
    r_t2 = tmp_path / "t2.jsonl"
    r_rp = tmp_path / "rp.jsonl"
    r_t1.write_text("\n".join(json.dumps(x) for x in (doc1_t1, doc2_t1, degen_row)) + "\n", encoding="utf-8")
    stale_t2 = {**doc1_t2, "completions": [[{"role": "assistant", "content": "stale"}]]}
    r_t2.write_text(json.dumps(stale_t2) + "\n" + json.dumps(doc1_t2) + "\n", encoding="utf-8")
    r_rp.write_text("\n".join(json.dumps(x) for x in (row_think, row_nothink)) + "\n", encoding="utf-8")

    shards_dir = tmp_path / "wc_shards"
    shard_res = grpo_bld.export_whitecircle_shards(r_t2, shards_dir, shard_size=2)
    assert shard_res["num_shards"] == 1
    assert shard_res["exported_rows"] == 1

    # Simulated White Circle output dropped the middle completion ("dropped by wc")!
    sidecar_dir = tmp_path / "wc_scored"
    sidecar_dir.mkdir()
    (sidecar_dir / "wc_scored_000.jsonl").write_text(
        json.dumps(
            {
                "prompt_id": "doc_1__t2",
                "prompt": doc1_t2["prompt"],
                "completions": [doc1_t2["completions"][0], doc1_t2["completions"][2]],
                "rewards": [1.0, 0.0],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    built_dir = tmp_path / "built_grpo"
    stats = grpo_bld.build_grpo_dataset(
        rollout_jsonls=[r_t1, r_t2, r_rp],
        out_dir=built_dir,
        wc_sidecar_dir=sidecar_dir,
        wc_weight=0.15,
        ifeval_eval_jsonl=if_eval_path,
        val_fraction=0.25,
        seed=42,
    )
    assert stats["dropped_degenerate"] == 1
    assert stats["wc_matched_completions"] == 2
    assert (built_dir / "metadata" / "dataset_stats.json").exists()

    all_built = [
        json.loads(line)
        for fname in ("train.jsonl", "val.jsonl")
        for line in (built_dir / fname).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    t2_merged = next(r for r in all_built if r["prompt_id"] == "doc_1__t2")
    assert t2_merged["rewards"] == [1.15, 0.275, -1.0]

    train_docs = {json.loads(l)["doc_id"] for l in (built_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    val_docs = {json.loads(l)["doc_id"] for l in (built_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    assert not (train_docs & val_docs)


@pytest.mark.cpu
def test_build_grpo_dataset_refuses_test_leakage(tmp_path: Path) -> None:
    roll = {
        "prompt_id": "leak_1",
        "doc_id": "leak_1",
        "group_type": "turn1_codegen",
        "source": "sec_edgar",
        "origin": "clean",
        "metadata": {"cik": "0000999999"},
        "prompt": [{"role": "user", "content": "x"}],
        "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
        "rewards": [1.0, -1.0],
        "tools": TOOLS_JSON,
    }
    r_path = tmp_path / "r.jsonl"
    r_path.write_text(json.dumps(roll) + "\n", encoding="utf-8")
    test_path = tmp_path / "audit_test.jsonl"
    test_path.write_text(json.dumps(_audit_item("other_id", cik="0000999999")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        grpo_bld.build_grpo_dataset(
            rollout_jsonls=[r_path],
            out_dir=tmp_path / "out",
            disjoint_from=[test_path],
        )


@pytest.mark.cpu
def test_stage2_grpo_and_whitecircle_configs() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    cfg_dir = repo_root / "scripts" / "competition" / "configs"

    grpo_cfg = yaml.safe_load((cfg_dir / "grpo_nemotron_lightning_ep4_lora.yaml").read_text(encoding="utf-8"))
    assert grpo_cfg["model_name_or_path"] == "ash01825/nemotron-3.5-lightning-auditor-sft"
    assert grpo_cfg["expert_parallel_size"] == 4
    assert grpo_cfg["moe_balancing"] == "none"
    assert grpo_cfg["tools_field"] == "tools"
    assert grpo_cfg["use_peft"] is True
    assert grpo_cfg["merge_expert_lora_on_save"] is True
    assert grpo_cfg["loss_type"] == "grpo"
    assert grpo_cfg["advantage_method"] == "z_norm"
    assert grpo_cfg["drop_degenerate_groups"] is True
    assert grpo_cfg["kl_beta"] == 0.04
    assert grpo_cfg["use_chunked_grpo_logprobs"] is True
    assert grpo_cfg["max_prompt_length"] == 12288
    assert grpo_cfg["max_completion_length"] == 4096
    assert grpo_cfg["generate_eval_examples"] is False
    assert "num_eval_examples" not in grpo_cfg
    assert "test_size" not in grpo_cfg

    wc_policies = json.loads((cfg_dir / "whitecircle_epistemic_policies.json").read_text(encoding="utf-8"))
    assert "epistemic" in wc_policies
    assert wc_policies["epistemic"]["checklist"]
    assert [it["name"] for it in wc_policies["epistemic"]["items"]] == [
        "fabricated_evidence",
        "unsupported_conclusion",
    ]

    wc_cfg = yaml.safe_load((cfg_dir / "whitecircle_score_offline_grpo.yaml").read_text(encoding="utf-8"))
    assert len(wc_cfg["rewards"]) == 1
    term = wc_cfg["rewards"][0]
    assert term["source"] == "whitecircle"
    assert term["view"] == "final"
    assert term["max_concurrency"] == 1
    assert term["on_error"] == "invalid"
    assert len(term["checklist"]) == 2


@pytest.mark.cpu
def test_count_prompt_tokens_parses_wire_form_tool_calls() -> None:
    class _DictCheckingTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            for msg in messages:
                for tc in msg.get("tool_calls") or []:
                    args = tc["function"]["arguments"]
                    assert isinstance(args, dict), f"expected dict arguments, got {type(args)}"
                    _ = list(args.items())
            return "rendered ok"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2, 3]}

    msgs = [
        {"role": "user", "content": "check"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": '{"code": "print(1)"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "1"},
        {"role": "user", "content": "done"},
    ]
    assert grpo_gen._count_prompt_tokens(_DictCheckingTokenizer(), msgs, TOOLS_JSON) == 3
    # Original wire-form string must stay untouched.
    assert isinstance(msgs[1]["tool_calls"][0]["function"]["arguments"], str)


@pytest.mark.cpu
def test_malformed_tool_calls_stripped_and_non_native_penalized(tmp_path: Path) -> None:
    trunc_msg = _make_choice(
        "partial",
        [{"id": "c_bad", "name": "run_python", "arguments": '{"code": "print(1)'}],
        finish_reason="length",
    ).message
    comp_msg = grpo_gen._build_completion_message(trunc_msg, include_reasoning=False, include_tools=True)
    assert "tool_calls" not in comp_msg

    norm_msg = grpo_bld._normalize_message(
        {
            "role": "assistant",
            "content": "partial",
            "tool_calls": [{"id": "c_bad", "type": "function", "function": {"name": "run_python", "arguments": "[1, 2]"}}],
        }
    )
    assert norm_msg["tool_calls"] is None

    # Non-native fenced python in Turn-1 must receive -1.0 rather than +1.0.
    item = _audit_item()
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(json.dumps(item) + "\n", encoding="utf-8")
    fenced_reply = f"```python\n{_VALID_PY_A}\n```"
    client = _MultiChoiceFakeClient(
        [
            [
                _make_choice(fenced_reply, finish_reason="stop"),
                _make_choice("", [{"id": "c_ok", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY_A})}], finish_reason="stop"),
            ],
            [_make_choice(_CLEAN_JSON, finish_reason="stop")],
        ]
    )
    orig_openai = grpo_gen.OpenAI
    grpo_gen.OpenAI = lambda **kwargs: client  # type: ignore[assignment]
    try:
        out_dir = tmp_path / "r"
        grpo_gen.generate_grpo_rollouts(
            base_url="http://mock/v1",
            model="mock",
            train_jsonl=train_jsonl,
            out_dir=out_dir,
            group_size=2,
            max_audit_prompts=1,
            max_turn2_prompts=0,
            max_replay_prompts=0,
            concurrency=1,
        )
    finally:
        grpo_gen.OpenAI = orig_openai  # type: ignore[assignment]
    row = json.loads((out_dir / "turn1_rollouts.jsonl").read_text(encoding="utf-8").strip())
    assert row["rewards"] == [-1.0, 1.0]


@pytest.mark.cpu
def test_resume_recovers_imperfect_turn2_seeds() -> None:
    item = _audit_item()
    row = {
        "prompt_id": item["id"],
        "completions": [
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c_fn", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": _VALID_PY_A})}}],
                }
            ]
        ],
        "rewards": [-0.8],
    }
    recovered = grpo_gen._seed_context_from_existing_turn1(item, row)
    assert recovered is not None
    assert recovered["greedy_reward"] == -0.8


@pytest.mark.cpu
def test_entity_split_and_duplicate_prompt_id_dedup(tmp_path: Path) -> None:
    def _mk(pid: str, doc_id: str, cik: str, rewards: list[float]) -> dict[str, object]:
        return {
            "prompt_id": pid,
            "doc_id": doc_id,
            "group_type": "turn1_codegen",
            "source": "sec_edgar",
            "origin": "clean",
            "metadata": {"cik": cik},
            "prompt": [{"role": "user", "content": pid}],
            "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
            "rewards": rewards,
            "tools": TOOLS_JSON,
        }

    rows = [
        _mk("p1", "d1", "0001", [0.0, 0.0]),  # overwritten by duplicate below
        _mk("p1", "d1", "0001", [1.0, -1.0]),
        _mk("p2", "d2", "0001", [1.0, -0.5]),  # same CIK as d1
        _mk("p3", "d3", "0002", [1.0, -0.5]),
    ]
    in_path = tmp_path / "dup.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "built"
    stats = grpo_bld.build_grpo_dataset(rollout_jsonls=[in_path], out_dir=out_dir, val_fraction=0.5, seed=42)
    assert stats["dropped_duplicate_prompt_id"] == 1
    assert stats["kept_groups"] == 3
    train_pids = {json.loads(l)["prompt_id"] for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    val_pids = {json.loads(l)["prompt_id"] for l in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    # p1 and p2 share cik=0001 so they must stay in the exact same split.
    assert ({"p1", "p2"} <= train_pids) or ({"p1", "p2"} <= val_pids)


@pytest.mark.cpu
def test_modal_resolve_grpo_config_path_patches_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("modal") is None:
        fake_modal = ModuleType("modal")

        class _FakeObj:
            def __getattr__(self, _name: str):
                return self

            def __call__(self, *args, **kwargs):
                return self

            def function(self, *args, **kwargs):
                return lambda fn: fn

            def local_entrypoint(self, *args, **kwargs):
                return lambda fn: fn

        fake_modal.App = lambda *a, **k: _FakeObj()
        fake_modal.Volume = _FakeObj()
        fake_modal.Image = _FakeObj()
        fake_modal.Secret = _FakeObj()
        monkeypatch.setitem(sys.modules, "modal", fake_modal)

    from scripts.competition import modal_train_grpo as mtg  # noqa: PLC0415

    base_cfg = Path(__file__).resolve().parents[3] / "scripts" / "competition" / "configs" / "grpo_nemotron_lightning_ep4_lora.yaml"
    assert mtg._resolve_grpo_config_path(mtg.GRPO_DATASET_REPO_DEFAULT, base_cfg) == base_cfg
    patched = mtg._resolve_grpo_config_path("ash01825/custom-grpo", base_cfg)
    assert patched != base_cfg
    loaded = yaml.safe_load(patched.read_text(encoding="utf-8"))
    assert loaded["dataset"] == ["ash01825/custom-grpo"]


@pytest.mark.cpu
def test_sharded_rollout_partition_and_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items = [_audit_item(f"doc_{i}", cik=f"{i:04d}") for i in range(4)]
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")

    gsm_path = tmp_path / "gsm.jsonl"
    gsm_path.write_text(
        "\n".join(json.dumps({"question": f"{i}+1?", "answer": f"#### {i + 1}"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    if_path = tmp_path / "if.jsonl"
    if_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "key": 500 + i,
                    "prompt": f"Say word {i}",
                    "instruction_id_list": ["punctuation:no_comma"],
                    "kwargs": [{}],
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "sharded_rollouts"
    orig_openai = grpo_gen.OpenAI
    try:
        for s_idx in range(2):
            # Per shard: 2 Turn-1 prompts (each: 1 T1 call + 1 greedy T2 call), 1 Turn-2 prompt, 4 replay prompts (2 think + 2 nothink).
            responses = [
                [
                    _make_choice("", [{"id": "c0", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY_A})}]),
                    _make_choice("", [{"id": "c0b", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY_B})}]),
                ],
                [_make_choice(_CLEAN_JSON)],
                [
                    _make_choice("", [{"id": "c1", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY_A})}]),
                    _make_choice("", [{"id": "c1b", "name": "run_python", "arguments": json.dumps({"code": _CRASH_PY})}]),
                ],
                [_make_choice(_BAD_FP_JSON)],
                [_make_choice(_CLEAN_JSON), _make_choice(_BAD_FP_JSON)],
                [_make_choice("#### 1", reasoning_content="r"), _make_choice("#### 99", reasoning_content="w")],
                [_make_choice("#### 2"), _make_choice("#### 99")],
                [_make_choice("ok", reasoning_content="r"), _make_choice("bad, comma", reasoning_content="w")],
                [_make_choice("ok"), _make_choice("bad, comma")],
            ]
            fake = _MultiChoiceFakeClient(responses)
            grpo_gen.OpenAI = lambda **kwargs: fake  # type: ignore[assignment]
            grpo_gen.generate_grpo_rollouts(
                base_url="http://mock/v1",
                model="mock",
                train_jsonl=train_jsonl,
                out_dir=out_dir,
                group_size=2,
                max_audit_prompts=4,
                max_turn2_prompts=2,
                max_replay_prompts=8,
                concurrency=1,
                num_shards=2,
                shard_idx=s_idx,
                gsm8k_local_jsonl=gsm_path,
                ifeval_local_jsonl=if_path,
            )
    finally:
        grpo_gen.OpenAI = orig_openai  # type: ignore[assignment]

    t1_shards = sorted(out_dir.glob("turn1_rollouts_shard*.jsonl"))
    t2_shards = sorted(out_dir.glob("turn2_rollouts_shard*.jsonl"))
    rp_shards = sorted(out_dir.glob("replay_rollouts_shard*.jsonl"))
    assert len(t1_shards) == 2 and len(t2_shards) == 2 and len(rp_shards) == 2

    all_t1_ids = [json.loads(line)["prompt_id"] for p in t1_shards for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_t2_ids = [json.loads(line)["prompt_id"] for p in t2_shards for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_rp_rows = [json.loads(line) for p in rp_shards for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert sorted(all_t1_ids) == ["doc_0", "doc_1", "doc_2", "doc_3"]
    assert len(set(all_t2_ids)) == 2
    assert len({r["prompt_id"] for r in all_rp_rows}) == 8

    # Verify each replay shard got balanced think=True / think=False.
    for rp_path in rp_shards:
        rows = [json.loads(line) for line in rp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert sum(1 for r in rows if r["metadata"]["enable_thinking"]) == 2
        assert sum(1 for r in rows if not r["metadata"]["enable_thinking"]) == 2

    wc_res = grpo_bld.export_whitecircle_shards(t2_shards, tmp_path / "wc", shard_size=10)
    assert wc_res["exported_rows"] == 2

    if importlib.util.find_spec("modal") is None:
        fake_modal = ModuleType("modal")

        class _FakeObj:
            def __getattr__(self, _name: str):
                return self

            def __call__(self, *args, **kwargs):
                return self

            def function(self, *args, **kwargs):
                return lambda fn: fn

            def local_entrypoint(self, *args, **kwargs):
                return lambda fn: fn

        fake_modal.App = lambda *a, **k: _FakeObj()
        fake_modal.Volume = _FakeObj()
        fake_modal.Image = _FakeObj()
        fake_modal.Secret = _FakeObj()
        monkeypatch.setitem(sys.modules, "modal", fake_modal)

    from scripts.competition import modal_train_grpo as mtg  # noqa: PLC0415

    assert mtg._discover_rollout_files(out_dir, "turn2_rollouts") == t2_shards


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
