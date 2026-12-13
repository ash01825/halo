#!/usr/bin/env python
"""Unit tests for Nebius SFT trajectory generation and Halo 1.3.1 SFT dataset assembly."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from scripts.competition import build_sft_dataset as bld
from scripts.competition import generate_sft_data as gen
from scripts.competition.build_sft_dataset import build_sft_dataset
from scripts.competition.protocol import MISSING_CODE_RESULT, SYSTEM_PROMPT, TOOLS_JSON, validate_tool_call_messages


def _sample_audit_item(item_id: str = "item_clean_1", cik: str = "0000001234", verdict: str = "CLEAN") -> dict[str, object]:
    doc = (
        "Revenue breakdown (in millions): Product A = 142, Product B = 158, Product C = 200, "
        "Total revenue = 500. Net income = 85."
    )
    gt = (
        {"verdict": "CLEAN", "findings": []}
        if verdict == "CLEAN"
        else {
            "verdict": "ERROR_FOUND",
            "findings": [
                {
                    "error_type": "ARITHMETIC_SUM",
                    "claim_text": "Total revenue = 500",
                    "reported_value": 510.0,
                    "computed_value": 500.0,
                    "tolerance": 0.5,
                }
            ],
        }
    )
    return {
        "id": item_id,
        "source": "sec_edgar",
        "origin": "clean",
        "wrapper": "markdown_table",
        "length_bucket": "short",
        "split": "train_val",
        "metadata": {"cik": cik, "company_name": f"Co {cik}"},
        "document_text": doc,
        "ground_truth": gt,
    }


def _make_choice(
    content: str = "",
    tool_calls: list[dict[str, object]] | None = None,
    reasoning_content: str | None = None,
    finish_reason: str = "stop",
    completion_tokens: int = 120,
) -> SimpleNamespace:
    tcs = []
    for tc in tool_calls or []:
        tcs.append(
            SimpleNamespace(
                id=tc["id"],
                type="function",
                function=SimpleNamespace(name=tc["name"], arguments=tc["arguments"]),
            )
        )
    msg = SimpleNamespace(content=content, tool_calls=tcs, reasoning_content=reasoning_content)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
        usage=SimpleNamespace(completion_tokens=completion_tokens),
    )


class _FakeClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


_VALID_PY = (
    "from decimal import Decimal\n"
    "s = Decimal('142') + Decimal('158') + Decimal('200')\n"
    "print(f'computed={s}, reported=500, net=85')\n"
)
_VALID_T2_CLEAN = 'All line items sum cleanly to 500.\n```json\n{"verdict": "CLEAN", "findings": []}\n```'


@pytest.mark.cpu
def test_steering_stripped_and_turn2_reasoning_preserved() -> None:
    item = _sample_audit_item()
    client = _FakeClient(
        [
            _make_choice(
                content="",
                tool_calls=[{"id": "call_1", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY})}],
                reasoning_content="Turn-1 internal thought that must NOT be saved.",
                finish_reason="tool_calls",
            ),
            _make_choice(
                content=_VALID_T2_CLEAN,
                reasoning_content="142 + 158 + 200 = 500 exactly, matches reported.",
                finish_reason="stop",
            ),
        ]
    )

    accepted, diag = gen.generate_single_trajectory(
        client, item, "Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", turn2_enable_thinking=True
    )
    assert diag["accepted"] is True
    assert accepted is not None

    # API Turn 1 received teacher steering, while saved SFT row has exact SYSTEM_PROMPT.
    assert "Additional methodological discipline" in client.calls[0]["messages"][0]["content"]
    assert accepted["messages"][0]["content"] == SYSTEM_PROMPT
    assert accepted["tools"] == TOOLS_JSON

    # Turn-1 assistant omits reasoning_content; Turn-2 assistant preserves it.
    t1_asst = accepted["messages"][2]
    t2_asst = accepted["messages"][-1]
    assert t1_asst["role"] == "assistant"
    assert "reasoning_content" not in t1_asst
    assert t2_asst["role"] == "assistant"
    assert t2_asst["reasoning_content"] == "142 + 158 + 200 = 500 exactly, matches reported."


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("code", "t2_content", "t2_finish", "t2_extra_call", "expected_reason_prefix"),
    [
        (_VALID_PY, 'Wrong.\n```json\n{"verdict": "ERROR_FOUND", "findings": [{"error_type": "ARITHMETIC_SUM", "claim_text": "500", "reported_value": 500, "computed_value": 400, "tolerance": 0.5}]}\n```', "stop", False, "low_reward:"),
        ("print('ok')\n", _VALID_T2_CLEAN, "stop", False, "ungrounded:"),
        (_VALID_PY, _VALID_T2_CLEAN, "stop", True, "turn2_extra_call"),
        (_VALID_PY, _VALID_T2_CLEAN, "length", False, "truncated"),
        (_VALID_PY, "Per rule 4 above:\n" + _VALID_T2_CLEAN, "stop", False, "leaked_steering"),
    ],
)
def test_acceptance_gate_rejections(
    code: str,
    t2_content: str,
    t2_finish: str,
    t2_extra_call: bool,
    expected_reason_prefix: str,
) -> None:
    item = _sample_audit_item()
    t2_calls = [{"id": "call_2", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY})}] if t2_extra_call else []
    client = _FakeClient(
        [
            _make_choice(tool_calls=[{"id": "call_1", "name": "run_python", "arguments": json.dumps({"code": code})}], finish_reason="tool_calls"),
            _make_choice(content=t2_content, tool_calls=t2_calls, reasoning_content="brief check", finish_reason=t2_finish),
        ]
    )

    accepted, diag = gen.generate_single_trajectory(client, item, "Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", max_attempts=1)
    assert accepted is None
    assert diag["accepted"] is False
    assert str(diag["reject_reason"]).startswith(expected_reason_prefix)


@pytest.mark.cpu
def test_resume_skips_completed_and_rejected_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    in_jsonl = tmp_path / "in.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    rej_jsonl = tmp_path / "rej.jsonl"
    summary_json = tmp_path / "summary.json"

    items = [_sample_audit_item("id_done_ok", "001"), _sample_audit_item("id_done_rej", "002"), _sample_audit_item("id_new", "003")]
    in_jsonl.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    # Pre-populate id_done_ok and id_done_rej
    out_jsonl.write_text(json.dumps({"id": "id_done_ok", "source": "sec_edgar", "origin": "clean", "t1_comp_tokens": 100, "t2_comp_tokens": 50}) + "\n", encoding="utf-8")
    rej_jsonl.write_text(json.dumps({"id": "id_done_rej", "reject_reason": "low_reward:-1.0"}) + "\n", encoding="utf-8")

    called_ids: list[str] = []

    def _fake_gen(client, item, *args, **kwargs):
        called_ids.append(str(item["id"]))
        return (
            {
                "id": item["id"],
                "source": item["source"],
                "origin": item["origin"],
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
                "tools": TOOLS_JSON,
                "t1_comp_tokens": 80,
                "t2_comp_tokens": 40,
            },
            {"id": item["id"], "accepted": True},
        )

    monkeypatch.setenv("NEBIUS_API_KEY", "dummy-test-key")
    monkeypatch.setattr(gen, "generate_single_trajectory", _fake_gen)

    summary = gen.run_generation(
        input_jsonl=in_jsonl,
        out_jsonl=out_jsonl,
        rejected_jsonl=rej_jsonl,
        summary_json=summary_json,
        base_url="https://api.tokenfactory.nebius.com/v1/",
        turn1_model="Qwen/Qwen3.8-27B",
        turn2_model="Qwen/Qwen3.8-27B",
        concurrency=1,
        resume=True,
    )
    assert called_ids == ["id_new"]
    assert summary["accepted_count"] == 2
    assert summary["rejected_count"] == 1


@pytest.mark.cpu
def test_build_sft_dataset_schema_replay_and_disjoint_guard(tmp_path: Path) -> None:
    train_raw = tmp_path / "train_sft.jsonl"
    val_raw = tmp_path / "val_sft.jsonl"
    replay_raw = tmp_path / "replay.jsonl"
    test_holdout = tmp_path / "test.jsonl"
    out_dir = tmp_path / "out"

    def _accepted(rid: str, cik: str) -> dict[str, object]:
        return {
            "id": rid,
            "source": "sec_edgar",
            "origin": "clean",
            "metadata": {"cik": cik, "company_name": f"Co {cik}"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Audit 142 + 158 = 300"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(300)"})}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "exit_code=0\nstdout:\n300"},
                {"role": "user", "content": "Respond."},
                {"role": "assistant", "content": _VALID_T2_CLEAN, "reasoning_content": "Checked."},
            ],
            "tools": TOOLS_JSON,
        }

    train_rows = [_accepted(f"tr_{i}", f"cik_tr_{i}") for i in range(8)]
    val_rows = [_accepted("va_0", "cik_va_0")]
    replay_rows = [
        {"id": f"rep_{i}", "source": "replay_gsm8k", "messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"A{i} #### {i}"}]}
        for i in range(4)
    ]
    holdout_rows = [_sample_audit_item("te_0", cik="cik_te_0")]

    train_raw.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_raw.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
    replay_raw.write_text("\n".join(json.dumps(r) for r in replay_rows) + "\n", encoding="utf-8")
    test_holdout.write_text("\n".join(json.dumps(r) for r in holdout_rows) + "\n", encoding="utf-8")

    stats = build_sft_dataset(
        train_sft_jsonl=train_raw,
        val_sft_jsonl=val_raw,
        out_dir=out_dir,
        disjoint_from=[test_holdout],
        replay_ratio=0.20,
        replay_local_jsonl=replay_raw,
    )
    assert stats["train_audit"] == 8
    assert stats["train_replay"] == 2
    assert stats["train_total"] == 10
    assert stats["val_total"] == 1

    out_rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all(isinstance(r["messages"], str) for r in out_rows)
    audit_tools = [r["tools"] for r in out_rows if r["origin"] != "general_replay"]
    replay_tools = [r["tools"] for r in out_rows if r["origin"] == "general_replay"]
    assert all(t == TOOLS_JSON for t in audit_tools)
    assert all(t is None for t in replay_tools)

    # Disjointness guard must raise if holdout shares a CIK
    leaky_holdout = tmp_path / "leaky_test.jsonl"
    leaky_holdout.write_text(json.dumps(_sample_audit_item("te_leak", cik="cik_tr_0")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        build_sft_dataset(
            train_sft_jsonl=train_raw,
            val_sft_jsonl=val_raw,
            out_dir=tmp_path / "out_leak",
            disjoint_from=[leaky_holdout],
            skip_replay=True,
        )


@pytest.mark.cpu
def test_turn2_reasoning_stripped_when_thinking_disabled() -> None:
    item = _sample_audit_item()
    client = _FakeClient(
        [
            _make_choice(
                tool_calls=[{"id": "call_1", "name": "run_python", "arguments": json.dumps({"code": _VALID_PY})}],
                finish_reason="tool_calls",
            ),
            _make_choice(
                content=_VALID_T2_CLEAN,
                reasoning_content="Hidden fallback CoT that must not leak when thinking is disabled.",
                finish_reason="stop",
            ),
        ]
    )
    accepted, diag = gen.generate_single_trajectory(
        client, item, "Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", turn2_enable_thinking=False
    )
    assert diag["accepted"] is True
    assert accepted is not None
    assert "reasoning_content" not in accepted["messages"][-1]


@pytest.mark.cpu
def test_build_sft_dataset_clean_ratio_cap_preserves_traps(tmp_path: Path) -> None:
    train_raw = tmp_path / "train_sft.jsonl"
    out_dir = tmp_path / "out_bal"

    err_t2 = (
        'Mismatch.\n```json\n{"verdict": "ERROR_FOUND", "findings": [{"error_type": "ARITHMETIC_SUM", '
        '"claim_text": "500", "reported_value": 510, "computed_value": 500, "tolerance": 0.5}]}\n```'
    )

    def _row(rid: str, cik: str, origin: str, content: str) -> dict[str, object]:
        return {
            "id": rid,
            "source": "sec_edgar",
            "origin": origin,
            "metadata": {"cik": cik, "company_name": f"Co {cik}"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Audit"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(500)"})}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "exit_code=0\nstdout:\n500"},
                {"role": "user", "content": "Respond."},
                {"role": "assistant", "content": content},
            ],
            "tools": TOOLS_JSON,
        }

    rows = (
        [_row(f"err_{i}", f"cik_e_{i}", "perturbed", err_t2) for i in range(6)]
        + [_row(f"ulp_{i}", f"cik_u_{i}", "clean_ulp_trap", _VALID_T2_CLEAN) for i in range(2)]
        + [_row("trap_0", "cik_t_0", "clean_trap", _VALID_T2_CLEAN)]
        + [_row(f"plain_{i}", f"cik_p_{i}", "clean", _VALID_T2_CLEAN) for i in range(7)]
    )
    train_raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # 6 error rows with target_clean_ratio=0.40 -> max_clean = round(6 * 0.4 / 0.6) = 4
    # 3 protected clean (2 ulp + 1 trap) + 1 plain clean = 4 total clean (6 plain clean dropped).
    stats = build_sft_dataset(
        train_sft_jsonl=train_raw,
        val_sft_jsonl=None,
        out_dir=out_dir,
        target_clean_ratio=0.40,
        skip_replay=True,
    )
    assert stats["train_audit"] == 10
    assert stats["train_dropped_clean_balance"] == 6
    assert stats["train_audit_clean_ratio"] == 0.4
    out_rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    origins = [r["origin"] for r in out_rows]
    assert origins.count("clean_ulp_trap") == 2
    assert origins.count("clean_trap") == 1
    assert origins.count("clean") == 1


@pytest.mark.cpu
def test_filter_length_transformers_v5_and_wire_form_tool_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
            assert tokenize is False
            for m in messages:
                for tc in m.get("tool_calls") or []:
                    assert isinstance(tc["function"]["arguments"], dict)
            return json.dumps(messages)

        def __call__(self, text, add_special_tokens=False):
            # 1 token per 2 chars so we can test exact max_tokens threshold cleanly.
            return {"input_ids": list(range(len(text) // 2))}

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(_model_id: str):
            return _FakeTokenizer()

    monkeypatch.setattr(bld, "AutoTokenizer", _FakeAutoTokenizer)

    def _row(rid: str, cik: str, code_len: int) -> dict[str, object]:
        return {
            "id": rid,
            "source": "sec_edgar",
            "origin": "clean",
            "metadata": {"cik": cik, "company_name": f"Co {cik}"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Audit"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "run_python", "arguments": json.dumps({"code": "x" * code_len})},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "exit_code=0\nstdout:\n500"},
                {"role": "user", "content": "Respond."},
                {"role": "assistant", "content": _VALID_T2_CLEAN},
            ],
            "tools": TOOLS_JSON,
        }

    train_raw = tmp_path / "train_len.jsonl"
    train_raw.write_text(
        "\n".join([json.dumps(_row("short_row", "cik_1", 10)), json.dumps(_row("long_row", "cik_2", 3000))]) + "\n",
        encoding="utf-8",
    )
    stats = build_sft_dataset(
        train_sft_jsonl=train_raw,
        val_sft_jsonl=None,
        out_dir=tmp_path / "out_len",
        tokenizer_id="fake/nemotron",
        max_tokens=1200,
        skip_replay=True,
    )
    assert stats["train_total"] == 1
    assert stats["train_dropped_length"] == 1


@pytest.mark.cpu
def test_resume_retries_api_errors_and_sanitizes_partial_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    in_jsonl = tmp_path / "in.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    rej_jsonl = tmp_path / "rej.jsonl"
    summary_json = tmp_path / "summary.json"

    items = [
        _sample_audit_item("id_ok", "001"),
        _sample_audit_item("id_rej_perm", "002"),
        _sample_audit_item("id_api_err", "003"),
    ]
    in_jsonl.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    # Simulate partial trailing corrupt JSON without newline in out_jsonl, and an api_error in rej_jsonl.
    valid_ok_line = json.dumps(
        {
            "id": "id_ok",
            "source": "sec_edgar",
            "origin": "clean",
            "t1_comp_tokens": 100,
            "t2_comp_tokens": 50,
        }
    )
    out_jsonl.write_text(valid_ok_line + '\n{"id": "truncated_crash', encoding="utf-8")
    rej_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"id": "id_rej_perm", "reject_reason": "low_reward:-1.0"}),
                json.dumps({"id": "id_api_err", "reject_reason": "api_error"}),
            ]
        ),
        encoding="utf-8",
    )

    retried_ids: list[str] = []

    def _fake_gen(client, item, *args, **kwargs):
        retried_ids.append(str(item["id"]))
        return (
            {
                "id": item["id"],
                "source": item["source"],
                "origin": item["origin"],
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
                "tools": TOOLS_JSON,
                "t1_comp_tokens": 90,
                "t2_comp_tokens": 40,
            },
            {"id": item["id"], "accepted": True},
        )

    monkeypatch.setenv("NEBIUS_API_KEY", "dummy-test-key")
    monkeypatch.setattr(gen, "generate_single_trajectory", _fake_gen)

    summary = gen.run_generation(
        input_jsonl=in_jsonl,
        out_jsonl=out_jsonl,
        rejected_jsonl=rej_jsonl,
        summary_json=summary_json,
        base_url="https://api.tokenfactory.nebius.com/v1/",
        turn1_model="Qwen/Qwen3.8-27B",
        turn2_model="Qwen/Qwen3.8-27B",
        concurrency=1,
        resume=True,
    )
    assert retried_ids == ["id_api_err"]
    assert summary["accepted_count"] == 2
    assert summary["rejected_count"] == 1
    assert summary["total_processed"] == 3


@pytest.mark.cpu
def test_validate_tool_call_messages_rejects_malformed_and_missing_code() -> None:
    bad_double = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Audit"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_python", "arguments": json.dumps({"arguments": '{"code": "print(1)"}'})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "exit_code=0"},
        {"role": "assistant", "content": _VALID_T2_CLEAN},
    ]
    assert validate_tool_call_messages(bad_double) == "bad_tool_args_keys"

    bad_multi = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})}},
                {"id": "c2", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(2)"})}},
            ],
        },
        {"role": "assistant", "content": _VALID_T2_CLEAN},
    ]
    assert validate_tool_call_messages(bad_multi) == "expected_single_tool_call"

    bad_missing_res = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": f"exit_code=1\nstderr:\n{MISSING_CODE_RESULT['stderr']}"},
        {"role": "assistant", "content": _VALID_T2_CLEAN},
    ]
    assert validate_tool_call_messages(bad_missing_res) == "missing_code_tool_result"


@pytest.mark.cpu
def test_generate_rejects_malformed_turn1a_without_retry() -> None:
    item = _sample_audit_item()
    # Provide only 1 response; if Turn-1b were called it would pop from an empty list and crash.
    client = _FakeClient(
        [
            _make_choice(
                tool_calls=[
                    {
                        "id": "bad_1",
                        "name": "run_python",
                        "arguments": json.dumps({"arguments": json.dumps({"code": _VALID_PY})}),
                    }
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    accepted, diag = gen.generate_single_trajectory(
        client, item, "Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", max_attempts=1
    )
    assert accepted is None
    assert diag["reject_reason"] == "malformed_turn1_tool_call"
    assert len(client.calls) == 1


@pytest.mark.cpu
def test_build_sft_dataset_drops_malformed_and_upsamples_pmc(tmp_path: Path) -> None:
    train_raw = tmp_path / "train_sft.jsonl"
    val_raw = tmp_path / "val_sft.jsonl"
    out_dir = tmp_path / "out_pmc"

    err_t2 = (
        'Mismatch.\n```json\n{"verdict": "ERROR_FOUND", "findings": [{"error_type": "ARITHMETIC_SUM", '
        '"claim_text": "500", "reported_value": 510, "computed_value": 500, "tolerance": 0.5}]}\n```'
    )

    def _row(rid: str, source: str, key: str, content: str, args_dict: dict[str, object]) -> dict[str, object]:
        meta = {"cik": key, "company_name": key} if source == "sec_edgar" else {"pmcid": key, "journal_key": key}
        return {
            "id": rid,
            "source": source,
            "origin": "clean" if "CLEAN" in content else "perturbed",
            "metadata": meta,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Audit"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps(args_dict)}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "exit_code=0\nstdout:\n500"},
                {"role": "user", "content": "Respond."},
                {"role": "assistant", "content": content},
            ],
            "tools": TOOLS_JSON,
        }

    train_rows = [
        _row("sec_1", "sec_edgar", "c1", err_t2, {"code": "print(500)"}),
        _row("sec_2", "sec_edgar", "c2", err_t2, {"code": "print(500)"}),
        _row("sec_bad", "sec_edgar", "c_bad", err_t2, {"arguments": "bad"}),
        _row("pmc_err_1", "pmc_oa", "PMC1", err_t2, {"code": "print(500)"}),
        _row("pmc_err_2", "pmc_oa", "PMC2", err_t2, {"code": "print(500)"}),
        _row("pmc_cln_1", "pmc_oa", "PMC3", _VALID_T2_CLEAN, {"code": "print(500)"}),
        _row("pmc_cln_2", "pmc_oa", "PMC4", _VALID_T2_CLEAN, {"code": "print(500)"}),
    ]
    val_rows = [
        _row("val_ok", "pmc_oa", "PMC_V1", _VALID_T2_CLEAN, {"code": "print(500)"}),
        _row("val_bad", "sec_edgar", "c_vbad", err_t2, {"arguments": "bad"}),
    ]
    train_raw.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_raw.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    stats = build_sft_dataset(
        train_sft_jsonl=train_raw,
        val_sft_jsonl=val_raw,
        out_dir=out_dir,
        target_clean_ratio=0.0,
        pmc_error_upsample=2.0,
        pmc_clean_upsample=1.5,
        skip_replay=True,
    )
    assert stats["train_dropped_malformed_tool_call"] == 1
    assert stats["val_dropped_malformed_tool_call"] == 1
    # Train: 2 sec + (2*2=4 pmc_err) + (round(2*1.5)=3 pmc_cln) = 9 total, 3 upsampled added
    assert stats["train_pmc_upsampled_added"] == 3
    assert stats["train_audit"] == 9
    assert stats["val_total"] == 1


@pytest.mark.cpu
def test_build_sft_dataset_tokenizer_fail_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bld, "AutoTokenizer", None)
    valid_row = {
        "id": "x1",
        "source": "sec_edgar",
        "origin": "clean",
        "metadata": {"cik": "001", "company_name": "Co 001"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Audit"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "exit_code=0\nstdout:\n1"},
            {"role": "user", "content": "Respond."},
            {"role": "assistant", "content": _VALID_T2_CLEAN},
        ],
        "tools": TOOLS_JSON,
    }
    train_raw = tmp_path / "t.jsonl"
    train_raw.write_text(json.dumps(valid_row) + "\n", encoding="utf-8")
    with pytest.raises(ImportError, match="transformers is required"):
        build_sft_dataset(
            train_sft_jsonl=train_raw,
            val_sft_jsonl=None,
            out_dir=tmp_path / "out",
            tokenizer_id="fake/nemotron",
            skip_replay=True,
        )


@pytest.mark.cpu
def test_build_sft_dataset_push_to_hub_isolates_stats_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, object]] = []
    uploaded: list[tuple[str, str, str]] = []

    class _FakeHfApi:
        def create_repo(self, repo_id: str, repo_type: str, private: bool, exist_ok: bool) -> None:
            created.append({"repo_id": repo_id, "repo_type": repo_type, "private": private, "exist_ok": exist_ok})

        def upload_file(self, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str) -> None:
            uploaded.append((Path(path_or_fileobj).name, path_in_repo, repo_type))

    monkeypatch.setattr(bld, "HfApi", _FakeHfApi)

    def _row(rid: str, cik: str) -> dict[str, object]:
        return {
            "id": rid,
            "source": "sec_edgar",
            "origin": "clean",
            "metadata": {"cik": cik, "company_name": f"Co {cik}"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Audit"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "exit_code=0\nstdout:\n1"},
                {"role": "user", "content": "Respond."},
                {"role": "assistant", "content": _VALID_T2_CLEAN},
            ],
            "tools": TOOLS_JSON,
        }

    train_raw = tmp_path / "train_sft.jsonl"
    val_raw = tmp_path / "val_sft.jsonl"
    train_raw.write_text(json.dumps(_row("tr_1", "cik_1")) + "\n", encoding="utf-8")
    val_raw.write_text(json.dumps(_row("va_1", "cik_2")) + "\n", encoding="utf-8")

    build_sft_dataset(
        train_sft_jsonl=train_raw,
        val_sft_jsonl=val_raw,
        out_dir=tmp_path / "out",
        skip_replay=True,
        push_to_hub="ash01825/halo-audit-sft",
    )

    assert created == [
        {"repo_id": "ash01825/halo-audit-sft", "repo_type": "dataset", "private": True, "exist_ok": True}
    ]
    assert uploaded == [
        ("train.jsonl", "train.jsonl", "dataset"),
        ("val.jsonl", "val.jsonl", "dataset"),
        ("dataset_stats.json", "metadata/dataset_stats.json", "dataset"),
    ]


@pytest.mark.cpu
def test_stage1_sft_yaml_invariants() -> None:
    cfg_path = Path(__file__).resolve().parents[3] / "scripts/competition/configs/sft_nemotron_lightning_ep4_lora.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model_name_or_path"] == "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    assert cfg["expert_parallel_size"] == 4
    assert cfg["merge_expert_lora_on_save"] is True
    assert cfg["tools_field"] == "tools"
    assert cfg["train_on_completions_only"] is True
    assert cfg["assistant_message_template"] == "<|im_start|>assistant\n"
    assert cfg["pad_token"] == "<unk>"
    assert cfg["packing"] is True
    assert cfg["max_length"] == 16384
    assert "test_size" not in cfg
    assert "conv1d" not in cfg["lora_target_modules"]
    assert cfg["lora_r"] % 8 == 0
    assert cfg["push_to_hub"] is False


@pytest.mark.cpu
def test_locate_merged_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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

    from scripts.competition.modal_train_sft import UPLOAD_IGNORE_PATTERNS, locate_merged_export  # noqa: PLC0415

    assert {
        "log/*",
        "resume_adapter/**",
        "resume_adapter.json",
        "trainer_state.json",
        "training_args.bin",
        "moe_expert_token_counts.json",
    }.issubset(set(UPLOAD_IGNORE_PATTERNS))

    def _write_export(target: Path, shard_name: str = "model-00001-of-00001.safetensors", write_shard: bool = True) -> None:
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text('{"model_type": "nemotron_h"}', encoding="utf-8")
        (target / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"backbone.embeddings.weight": shard_name}}),
            encoding="utf-8",
        )
        if write_shard:
            (target / shard_name).write_text("stub", encoding="utf-8")

    # 1. Direct export in output_dir.
    direct_dir = tmp_path / "direct"
    _write_export(direct_dir)
    assert locate_merged_export(direct_dir) == direct_dir

    # 2. Numeric checkpoint-* selection picks checkpoint-10 over checkpoint-2.
    ckpt_root = tmp_path / "ckpts"
    _write_export(ckpt_root / "checkpoint-2")
    _write_export(ckpt_root / "checkpoint-10")
    assert locate_merged_export(ckpt_root) == ckpt_root / "checkpoint-10"

    # 3. Missing export raises FileNotFoundError.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        locate_merged_export(empty_dir)

    # 4. Missing shard referenced by index raises RuntimeError.
    broken_dir = tmp_path / "broken"
    _write_export(broken_dir, write_shard=False)
    with pytest.raises(RuntimeError, match="missing shards"):
        locate_merged_export(broken_dir)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
