#!/usr/bin/env python
"""The forensic auditor's generator, verifier, sandbox and 2-turn evaluator: no label tells, complete ground truth,
no grounding stub or sandbox escape, and an evaluator that neither drops a tool call nor counts an invalid answer as
a false positive."""

import json
import os
import pickle
import random
import sys
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.competition import python_sandbox as sandbox
from scripts.competition.eval_auditor import run_eval
from scripts.competition.numeric_parsing import audit_sec_statement_totals
from scripts.competition.perturbator import (
    ROUNDING_NOTE,
    build_audit_dataset,
    require_disjoint_splits,
)
from scripts.competition.perturbator import _perturb_pmc_stat_consistency as perturb_stat
from scripts.competition.perturbator import _perturb_sec_arithmetic_sum as perturb_sum
from scripts.competition.perturbator import _perturb_sec_sign_flip as perturb_sign
from scripts.competition.pmc_organic_miner import STAT_PATTERNS, check_p_contradiction, compute_stat_p_interval
from scripts.competition.protocol import TURN2_INSTRUCTION, build_parity_rows
from scripts.competition.python_sandbox import run_python_sandbox
from scripts.competition.verifier import check_ast_grounding, score_audit_response

_BALANCE_SHEET = [
    ["Current assets", "", ""],
    ["Cash", "100", "90"],
    ["Receivables", "200", "180"],
    ["Inventory", "300", "250"],
    ["Total current assets", "600", "520"],
    ["PP&E", "400", "380"],
    ["Goodwill", "150", "150"],
    ["Total assets", "1,150", "1,050"],
]


def _sec_record(idx: int, rng: random.Random) -> dict[str, object]:
    cash, rec, inv, ppe, gw, tax = (rng.randint(60, 900) for _ in range(6))
    tca, tot = cash + rec + inv, cash + rec + inv + ppe + gw
    rows = [
        ["Current assets", "", ""],
        ["Cash", f"{cash:,}", f"{cash - 7:,}"],
        ["Receivables", f"{rec:,}", f"{rec + 11:,}"],
        ["Inventory", f"{inv:,}", f"{inv + 3:,}"],
        ["Total current assets", f"{tca:,}", f"{tca + 7:,}"],
        ["PP&E", f"{ppe:,}", f"{ppe:,}"],
        ["Goodwill", f"{gw:,}", f"{gw:,}"],
        ["Total assets", f"{tot:,}", f"{tot + 7:,}"],
        ["Income tax", f"({tax})", f"({tax})"],
        ["Operating income", f"{tax + 500:,}", f"{tax + 500:,}"],
        ["Total other", f"{500:,}", f"{500:,}"],
    ]
    if idx % 2:
        # Half the statements carry no Total rows, so only narrative mutations apply, as for most real filings.
        rows = [row for row in rows if not row[0].startswith("Total")]
    return {
        "doc_id": f"sec_{idx:04d}",
        "source": "sec_edgar",
        "split": "test",
        "cik": f"{idx:010d}",
        "company_name": f"Company {idx}",
        "form": "10-K",
        "filing_date": "2025-02-01",
        "filing_year": 2025,
        "report_name": "Balance Sheet",
        "unit_scale": "in millions",
        "headers": [["", "Dec. 31, 2024", "Dec. 31, 2023"]],
        "rows": rows,
        "footnotes": [],
    }


def test_sec_narrative_and_rounding_note_carry_no_label(tmp_path):
    rng = random.Random(0)
    sec = tmp_path / "sec.jsonl"
    sec.write_text("\n".join(json.dumps(_sec_record(i, rng)) for i in range(160)) + "\n")
    summary = build_audit_dataset(sec, None, None, tmp_path / "out.jsonl", seed=3)
    balance = summary["sec_label_balance"]
    assert balance["CLEAN"]["count"] >= 30 and balance["ERROR_FOUND"]["count"] >= 30
    assert balance["ERROR_FOUND"]["narrative_rate"] > 0.2
    assert abs(balance["CLEAN"]["narrative_rate"] - balance["ERROR_FOUND"]["narrative_rate"]) <= 0.1
    assert balance["CLEAN"]["rounding_note_rate"] > 0.1
    assert abs(balance["CLEAN"]["rounding_note_rate"] - balance["ERROR_FOUND"]["rounding_note_rate"]) <= 0.1
    items = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    noted_errors = [x for x in items if x["ground_truth"]["verdict"] == "ERROR_FOUND" and ROUNDING_NOTE in x["document_text"]]
    assert any(x["ground_truth"]["findings"][0]["error_type"] == "ARITHMETIC_SUM" for x in noted_errors)


def test_a_perturbed_total_is_the_only_broken_total():
    rec = {"rows": _BALANCE_SHEET, "headers": [["", "2024", "2023"]]}
    for seed in range(60):
        mut, _, findings = perturb_sum(rec, random.Random(seed))
        failed = audit_sec_statement_totals(mut["rows"])["failed_checks"]
        assert len(failed) == len(findings) == 1
        assert failed[0]["label"] in findings[0]["claim_text"]
        # The consumed subtotal is never the one changed: that would also break "Total assets".
        assert not findings[0]["claim_text"].startswith("Total current assets")


def test_a_sign_flip_accepts_the_item_level_reading():
    rows = [["Revenue", "500", "450"], ["Costs", "(120)", "(100)"], ["Other", "60", "50"], ["Total", "440", "400"]]
    mut, _, findings = perturb_sign({"rows": rows, "headers": [["", "2024", "2023"]]}, random.Random(0))
    assert len(audit_sec_statement_totals(mut["rows"])["failed_checks"]) == 1
    gt = {"verdict": "ERROR_FOUND", "findings": findings}
    item_level = {"error_type": "UNIT_OR_SIGN", "claim_text": "Costs", "tolerance": 0}
    shown = 120.0 if "120" in findings[0]["claim_text"] else 100.0
    answer = json.dumps({"verdict": "ERROR_FOUND", "findings": [{**item_level, "reported_value": shown, "computed_value": -shown}]})
    assert score_audit_response(f"```json\n{answer}\n```", gt, grounded=True)["tp"] == 1


def test_a_stat_perturbation_samples_a_clearly_inconsistent_p():
    prose = "The groups differed, t(48) = 2.80, p = 0.007."
    seen = set()
    for seed in range(20):
        mut, _, findings = perturb_stat({"results_prose": prose}, random.Random(seed))
        finding = findings[0]
        seen.add(finding["reported_value"])
        match = next(STAT_PATTERNS[0][1].finditer(mut["results_prose"]))
        p_min, p_max, _ = compute_stat_p_interval("t", match.group("stat"), (48.0,))
        assert check_p_contradiction((p_min, p_max), "=", match.group("pval"))[0]
        assert finding["alt_computed_values"] == [pytest.approx(finding["computed_value"] / 2, abs=1e-6)]
    assert len(seen) > 5 and not seen & {0.42, 0.003}


def test_build_refuses_shared_entities_and_mixed_splits(tmp_path):
    with pytest.raises(ValueError, match="leakage"):
        require_disjoint_splits([{"journal_title": "BMJ Open"}], [{"journal_title": "bmj open"}])
    with pytest.raises(ValueError, match="leakage"):
        require_disjoint_splits([{"cik": "0000000001"}], [{"cik": "0000000001"}])
    rng = random.Random(1)
    sec = tmp_path / "sec.jsonl"
    sec.write_text(json.dumps(_sec_record(1, rng)) + "\n" + json.dumps({**_sec_record(2, rng), "split": "train_val"}) + "\n")
    with pytest.raises(ValueError, match="mix splits"):
        build_audit_dataset(sec, None, None, tmp_path / "out.jsonl")


@pytest.mark.parametrize(
    ("verified_manual", "origin", "expected"),
    [(True, "organic_verified_auto", "organic_verified_manual"), (False, "organic_verified_auto", "organic_verified_auto")],
)
def test_only_manually_verified_organic_rows_are_labeled_so(tmp_path, verified_manual, origin, expected):
    rng = random.Random(2)
    record = {**_sec_record(5, rng), "doc_id": "org_1"}
    org = {"doc_id": "org_1", "origin": origin, "verified_manual": verified_manual, "record": record,
           "ground_truth": {"verdict": "ERROR_FOUND", "findings": []}}
    path = tmp_path / "org.jsonl"
    path.write_text(json.dumps(org) + "\n")
    summary = build_audit_dataset(None, None, path, tmp_path / "out.jsonl")
    assert summary["by_origin"] == {expected: 1}


class _SystemCall:
    def __reduce__(self):
        return (os.system, ("true",))


def test_the_operator_frame_escape_is_blocked(tmp_path):
    marker = tmp_path / "pwned.txt"
    exploit = (
        "from operator import attrgetter\n"
        "try:\n    1/0\nexcept ZeroDivisionError as e:\n    tb = attrgetter('__traceback__')(e)\n"
        "g = attrgetter('tb_frame.f_back.f_globals')(tb)\n"
        f"g['os'].system('touch {marker}')\n"
    )
    for code in (exploit, exploit.replace("from operator import attrgetter", "import operator\nattrgetter = operator.attrgetter")):
        result = run_python_sandbox(code)
        assert result["exit_code"] != 0 and "Blocked import" in result["stderr"]
    gadget = "import string\nprint(string.Formatter().get_field('0.__class__', (1,), {}))"
    assert "Blocked attribute" in run_python_sandbox(gadget)["stderr"]
    assert "Blocked import name" in run_python_sandbox("from string import Formatter")["stderr"]
    for gadget in (
        'import statistics\nstatistics.random._os.mkfifo("/tmp/x")',
        "import numpy.f2py\nprint(numpy.f2py.subprocess)",
        "from numpy.f2py import subprocess",
        "import re\nprint(re.enum.bltns)",
        'import statistics\nprint(getattr(statistics, "random"))',
    ):
        assert run_python_sandbox(gadget)["exit_code"] != 0
    escape_read = f'import pandas as pd\nprint(pd.read_csv("{sys.prefix}/../../../../{marker}"))'
    marker.write_text("SECRET")
    assert "Host file read blocked" in run_python_sandbox(escape_read)["stderr"]
    marker.unlink()
    pickled = pickle.dumps(_SystemCall())
    assert "pickle.find_class" in run_python_sandbox(f"import pandas as pd, io\npd.read_pickle(io.BytesIO({pickled!r}))")["stderr"]
    assert not marker.exists()
    ok = run_python_sandbox("from decimal import Decimal\nprint(Decimal('14.2') + Decimal('15.3'))")
    assert ok["exit_code"] == 0 and ok["stdout"].strip() == "29.5"
    traceback = run_python_sandbox("x = 1/0")["stderr"]
    assert "ZeroDivisionError" in traceback and "<audit_python>" in traceback


@pytest.mark.parametrize(
    "action",
    [
        'o.system("touch {marker}")',
        'o.mkdir("{marker}")',
        'o.truncate("{victim}", 0)',
        'print(o.listdir("/"))',
        'o.read(o.open("/etc/hosts", o.O_RDONLY), 10)',
    ],
)
def test_the_audit_hook_holds_even_when_os_is_reachable(tmp_path, monkeypatch, action):
    """Drop the AST ban on ``os`` to stand in for any unknown gadget; the hook alone must still refuse, also from a
    finalizer that runs while a library import is in progress."""
    monkeypatch.setattr(sandbox, "_BLOCKED_ATTRS", sandbox._BLOCKED_ATTRS - {"os"})
    marker, victim = tmp_path / "pwned", tmp_path / "victim.txt"
    victim.write_text("abcdef")
    act = action.format(marker=marker, victim=victim)
    direct = sandbox.run_python_sandbox(f"import pandas as pd\no = pd.io.common.os\n{act}")
    assert direct["exit_code"] != 0 and "blocked" in direct["stderr"].lower()
    in_import = (
        "import pandas as pd\no = pd.io.common.os\nclass D:\n    def __del__(self):\n        try:\n"
        f"            {act}\n            print('ACTED')\n        except Exception:\n            pass\n"
        "for i in range(3000):\n    a = D(); b = D(); a.o = b; b.o = a\ndel a, b\nimport scipy.stats\n"
    )
    assert "ACTED" not in sandbox.run_python_sandbox(in_import)["stdout"]
    assert not marker.exists() and victim.read_text() == "abcdef"


_PD_EVAL_ESCAPE = """
import pandas as pd, numpy as np
out = {{}}
class D:
    def __del__(self):
        if "ok" in out:
            return
        try:
            out["ok"] = pd.eval("m.f2py.os.mkfifo('{fifo}')", local_dict={{"m": np}}, engine="python")
        except Exception as e:
            out["err"] = repr(e)[:60]
def make():
    for i in range(2000):
        a = D(); b = D(); a.o = b; b.o = a
make()
import scipy.stats, scipy.optimize, scipy.signal, scipy.interpolate
print(sorted(out))
"""


def test_pandas_eval_and_finalizers_cannot_reach_the_filesystem(tmp_path):
    fifo = tmp_path / "fifo"
    result = run_python_sandbox(_PD_EVAL_ESCAPE.format(fifo=fifo))
    assert not fifo.exists() and "ok" not in result["stdout"]
    assert "Blocked attribute: eval" in result["stderr"]
    assert run_python_sandbox("import pandas as pd\ndf = pd.DataFrame({'a': [1]})\ndf.query('a > 0')")["exit_code"] != 0


def test_string_annotations_evaluated_by_the_library_cannot_reach_os(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "_BLOCKED_ATTRS", sandbox._BLOCKED_ATTRS - {"register", "singledispatch", "f2py", "os"})
    fifo = tmp_path / "fifo"
    code = (
        "import functools, numpy as np\n@functools.singledispatch\ndef f(x):\n    return x\n"
        f"def g(x: \"np.f2py.os.mkfifo('{fifo}')\"):\n    return x\n"
        "try:\n    f.register(g)\nexcept Exception as e:\n    print(type(e).__name__)\n"
    )
    result = sandbox.run_python_sandbox(code)
    assert not fifo.exists() and "PermissionError" in result["stdout"] + result["stderr"]


def test_class_patterns_cannot_read_attributes_around_the_guard(tmp_path):
    fifo = tmp_path / "fifo"
    escape = f"import numpy as np\nmatch np:\n    case object(f2py=object(os=object(mkfifo=MK))):\n        MK('{fifo}')\n"
    assert "Class patterns are blocked" in run_python_sandbox(escape)["stderr"] and not fifo.exists()
    positional = (
        "import numpy as np\nclass Any(type):\n    def __instancecheck__(cls, obj):\n        return True\n"
        "class P(metaclass=Any):\n    __match_args__ = ('f2py',)\nmatch np:\n    case P(f):\n        print(f)\n"
    )
    assert run_python_sandbox(positional)["exit_code"] != 0
    rebound = (
        "import numpy as np\nAny = type('Any', (type,), {'__instancecheck__': lambda cls, obj: True})\n"
        "def get(obj, name):\n    int = Any('P', (), {'__match' + '_args__': (name,)})\n    match obj:\n"
        "        case int(v):\n            return v\nprint(get(np, 'f2py'))\n"
    )
    assert "Class patterns are blocked" in run_python_sandbox(rebound)["stderr"]
    ok = run_python_sandbox("match {'a': 5}:\n    case {'a': v}:\n        print(v + 1)")
    assert ok["exit_code"] == 0 and ok["stdout"].strip() == "6"


def test_native_pandas_writers_cannot_touch_host_files(tmp_path, monkeypatch):
    """pyarrow writes in C++ with no audit event: it is hidden from pandas, and the writers are refused by name even
    where that does not hold (the attribute bans are dropped here to prove the module hiding alone)."""
    victim = tmp_path / "victim.txt"
    victim.write_text("important host data")
    assert run_python_sandbox(f"import pandas as pd\npd.DataFrame({{'a': [1]}}).to_parquet('{victim}')")["exit_code"] != 0
    monkeypatch.setattr(sandbox, "_BLOCKED_ATTRS", sandbox._BLOCKED_ATTRS - {"to_parquet"})
    result = run_python_sandbox(f"import pandas as pd\npd.DataFrame({{'a': [1]}}).to_parquet('{victim}')")
    assert result["exit_code"] != 0 and victim.read_text() == "important host data"


def test_xslt_in_pandas_cannot_read_or_write_host_files(tmp_path, monkeypatch):
    victim, secret = tmp_path / "victim.txt", tmp_path / "secret.xml"
    victim.write_text("important host data")
    secret.write_text("<s>sk-secret</s>")
    monkeypatch.setattr(sandbox, "_BLOCKED_ATTRS", sandbox._BLOCKED_ATTRS - {"to_xml", "stylesheet"})
    write = (
        "import pandas as pd, io\nxslt = \'\'\'<xsl:stylesheet version=\"1.0\" xmlns:xsl=\"http://www.w3.org/1999/XSL/Transform\""
        ' xmlns:exsl=\"http://exslt.org/common\" extension-element-prefixes=\"exsl\">'
        f'<xsl:template match=\"/\"><exsl:document href=\"{victim}\" method=\"text\">pwned</exsl:document>'
        "</xsl:template></xsl:stylesheet>\'\'\'\npd.DataFrame({'a': [1.5]}).to_xml(stylesheet=io.StringIO(xslt))\n"
    )
    result = run_python_sandbox(write)
    assert result["exit_code"] != 0 and victim.read_text() == "important host data"
    assert "sk-secret" not in run_python_sandbox(write.replace("pwned", f"{secret}"))["stdout"]


def test_a_dataclass_carries_document_data_into_its_methods():
    code = (
        "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass R:\n    rev: float\n    cost: float\n"
        "    def gp(self):\n        return self.rev - self.cost\nprint(R(10582.0, 12115.0).gp(), 65354.0)"
    )
    assert check_ast_grounding(code, _DOC, _RAN)["grounded"]


def test_a_finalizer_run_inside_an_import_cannot_use_frames(tmp_path, monkeypatch):
    """An evicted ``re`` cache entry runs a user ``__del__`` mid-import. Drop the AST ban on ``computation`` so the
    audit hook alone has to refuse the frame access pandas' expression scope needs."""
    monkeypatch.setattr(sandbox, "_BLOCKED_ATTRS", sandbox._BLOCKED_ATTRS - {"computation", "eval", "query", "os"})
    fifo = tmp_path / "fifo"
    code = (
        "import re, pandas as pd, numpy as np\nout = {}\nclass S(str):\n    def __del__(self):\n"
        '        if "ok" in out:\n            return\n        try:\n'
        '            sc = pd.core.computation.scope.Scope(0, local_dict={"m": np})\n'
        f'            pd.core.computation.expr.Expr("m.f2py.os.mkfifo(\'{fifo}\')", env=sc)\n'
        '            out["ok"] = 1\n        except Exception:\n            pass\n'
        'for i in range(600):\n    re.compile(S("zz%d" % i))\nimport scipy.stats, scipy.optimize, scipy.signal\nprint(out)\n'
    )
    result = sandbox.run_python_sandbox(code, timeout_sec=60)
    assert not fifo.exists() and "ok" not in result["stdout"]


@pytest.mark.parametrize(
    "code",
    [
        "class T:\n    def __init__(self):\n        self._sum = 0.0\n    def add(self, x):\n        self._sum += x\n"
        "t = T(); t.add(2.5); print(t._sum)",
        "from collections import namedtuple\nP = namedtuple('P', 'a b')\np = P(1, 2)\nprint(p._asdict(), p._replace(a=3))",
        "try:\n    1 / 0\nexcept ZeroDivisionError as e:\n    print(type(e).__name__)",
        "def f():\n    pass\nprint(f.__name__)",
    ],
)
def test_ordinary_private_and_dunder_name_use_still_runs(code):
    result = run_python_sandbox(code)
    assert result["exit_code"] == 0, result["stderr"]


def test_a_data_carrying_instance_attribute_is_grounded():
    code = (
        "class Check:\n    def __init__(self, rows):\n        self.rows = rows\n    def total(self):\n"
        "        return sum(self.rows.values())\n"
        'c = Check({"cash": 10582.0, "rec": 12115.0, "inv": 65354.0}); print(c.total(), c.rows["cash"], 4869.0)'
    )
    assert check_ast_grounding(code, _DOC, _RAN)["grounded"]


_DOC = "Cash 10,582 Receivables 12,115 Inventories 65,354 Prepaid 4,869 Total current assets 92,920"
_RAN = {"exit_code": 0, "stdout": "92920\n", "timed_out": False}


@pytest.mark.parametrize(
    "code",
    [
        'x = "Cash 10,582 Receivables 12,115 Inventories 65,354 Total 92,920"\nprint("checked 5 values")',
        'x = "Cash 10,582 Receivables 12,115 Inventories 65,354 Total 92,920"\nprint(len(x.split()))',
        'doc = """Cash 10,582 Receivables 12,115 Inventories 65,354 Total 92,920"""\ndoc.strip()\nprint(1 + 1)',
        'doc = """Cash 10,582 Receivables 12,115 Inventories 65,354"""\nprint(float("3") * 7)',
    ],
)
def test_a_pasted_document_without_computation_is_ungrounded(code):
    assert not check_ast_grounding(code, _DOC, _RAN)["grounded"]


@pytest.mark.parametrize(
    "code",
    [
        'from decimal import Decimal\nprint(Decimal("10,582".replace(",", "")) + Decimal("12115") + Decimal("65354"))',
        'import io\nimport pandas as pd\ndata = """item,v\nCash,10582\nRec,12115\nInv,65354"""\n'
        'df = pd.read_csv(io.StringIO(data))\nprint(df["v"].sum())',
        'from decimal import Decimal\nvals = ["10582", "12115", "65354", "4869"]\nprint(sum(Decimal(v) for v in vals))',
        "print(10582 + 12115 + 65354 + 4869)",
        'from decimal import Decimal\ndef foot(*xs):\n    return sum(xs)\nprint(foot(Decimal("10582"), Decimal("12115"), Decimal("65354")))',
        'from decimal import Decimal\ndata = """Cash 10,582\nRec 12,115\nInv 65,354"""\ntotal = Decimal(0)\n'
        'for line in data.splitlines():\n    total += Decimal(line.split()[-1].replace(",", ""))\nprint(total)',
        'from decimal import Decimal as D\nrev = D("10582"); cost = D("12115"); gp = D("65354")\nprint(rev - cost - gp)',
        'def num(s):\n    s = s.replace(",", "")\n    return float(s)\ndef pct(a, b):\n    return (a - b) / b * 100\n'
        'print(pct(num("10,582"), num("12,115")), num("65,354") + num("4,869"))',
    ],
)
def test_real_verification_code_stays_grounded(code):
    assert check_ast_grounding(code, _DOC, _RAN)["grounded"]


def test_stat_tolerance_is_not_capped_but_unit_scale_still_is():
    stat_gt = {"verdict": "ERROR_FOUND", "findings": [
        {"error_type": "STAT_CONSISTENCY", "reported_value": 0.42, "computed_value": 0.007341, "tolerance": 0.01}]}
    pred = {"error_type": "STAT_CONSISTENCY", "claim_text": "t(48)", "reported_value": 0.42, "computed_value": 0.008, "tolerance": 0}
    text = "```json\n" + json.dumps({"verdict": "ERROR_FOUND", "findings": [pred]}) + "\n```"
    assert score_audit_response(text, stat_gt, grounded=True)["tp"] == 1
    unit_gt = {"verdict": "ERROR_FOUND", "findings": [
        {"error_type": "UNIT_OR_SIGN", "reported_value": 142000.0, "computed_value": 142000000.0, "tolerance": 1420000.0}]}
    wrong = {**pred, "error_type": "UNIT_OR_SIGN", "reported_value": 142000.0, "computed_value": 142000.0}
    text = "```json\n" + json.dumps({"verdict": "ERROR_FOUND", "findings": [wrong]}) + "\n```"
    assert score_audit_response(text, unit_gt, grounded=True)["tp"] == 0


def test_parity_rows_cover_multiturn_prompts():
    items = [{"id": f"d{i}", "document_text": f"Revenue {100 + i} Cost 42.5"} for i in range(4)]
    rows = build_parity_rows(items)
    multi = [r for r in rows if r["kind"] == "multiturn"]
    assert len(rows) == 7 and len(multi) == 3
    roles = [[m["role"] for m in r["messages"]] for r in multi]
    assert roles[0] == ["system", "user", "assistant", "tool", "user"]
    assert roles[1] == ["system", "user", "assistant", "tool", "user", "assistant", "tool", "user"]
    assert roles[2][-2:] == ["assistant", "tool"]
    assert all(m["content"].startswith(TURN2_INSTRUCTION) for r in multi[:2] for m in r["messages"][-1:])


_OK_CODE = 'from decimal import Decimal\nprint(Decimal("10582") + Decimal("12115") + Decimal("65354") + Decimal("4869"))'
_ERROR_JSON = {"verdict": "ERROR_FOUND", "findings": [{"error_type": "ARITHMETIC_SUM", "claim_text": "Total", "reported_value": 92921, "computed_value": 92920, "tolerance": 0}]}


def _completion(content: str = "", tool_code: str | None = None, tool_args: dict | None = None, reasoning: str = "") -> dict:
    message: dict[str, object] = {"role": "assistant", "content": content or None, "reasoning": reasoning or None}
    finish = "stop"
    if tool_code is not None or tool_args is not None:
        args = tool_args if tool_args is not None else {"code": tool_code}
        message["tool_calls"] = [{"id": "call_1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps(args)}}]
        finish = "tool_calls"
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


def _scripted_reply(doc: str, stage: str) -> dict:
    fenced = "```json\n{}\n```"
    if doc == "A":  # Turn 2 asks for one more run, then must answer under tool_choice="none".
        return {"turn1": _completion(tool_code=_OK_CODE), "turn2": _completion(tool_code=_OK_CODE),
                "final": _completion("Done.\n" + fenced.format(json.dumps(_ERROR_JSON)))}[stage]
    if doc == "B":  # Turn 1 names the wrong argument, so no code; the retry fixes it.
        return {"turn1": _completion(tool_args={"script": _OK_CODE}), "turn1b": _completion(tool_code=_OK_CODE),
                "turn2": _completion(fenced.format(json.dumps(_ERROR_JSON)))}[stage]
    if doc == "C":  # CLEAN item, ERROR_FOUND verdict: a real false positive.
        return {"turn1": _completion(tool_code=_OK_CODE, reasoning="thinking hard"),
                "turn2": _completion(fenced.format(json.dumps(_ERROR_JSON)))}[stage]
    if doc == "E":  # Turn 2 gives a verdict and also calls the tool; the final answer comes back empty.
        return {"turn1": _completion(tool_code=_OK_CODE),
                "turn2": {**_completion(fenced.format(json.dumps(_ERROR_JSON))), "choices": [{
                    "index": 0, "finish_reason": "tool_calls", "message": {
                        **_completion(fenced.format(json.dumps(_ERROR_JSON)))["choices"][0]["message"],
                        "tool_calls": _completion(tool_code=_OK_CODE)["choices"][0]["message"]["tool_calls"]}}]},
                "final": _completion("")}[stage]
    return {"turn1": _completion(tool_code=_OK_CODE), "turn2": _completion("No JSON here.")}[stage]  # D: invalid


@pytest.fixture
def scripted_server():
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            msgs = body["messages"]
            doc = msgs[1]["content"].split("DOC_", 1)[1][0]
            last = msgs[-1]
            if last["role"] == "tool" and body.get("tool_choice") == "none":
                stage = "final"
            elif last["role"] == "user" and TURN2_INSTRUCTION in last["content"]:
                stage = "turn2"
            elif last["role"] == "user" and "script failed" in last["content"]:
                stage = "turn1b"
            else:
                stage = "turn1"
            payload = json.dumps(_scripted_reply(doc, stage)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", requests
    server.shutdown()


def test_the_evaluator_handles_turn2_calls_bad_args_and_scores_fp_apart_from_invalid(tmp_path, scripted_server):
    base_url, requests = scripted_server
    gt_error = {"verdict": "ERROR_FOUND", "findings": [{**_ERROR_JSON["findings"][0], "tolerance": 0.0}]}
    items = [
        {"id": doc, "source": "sec_edgar", "origin": "perturbed" if gt == "E" else "clean", "wrapper": "markdown_table",
         "length_bucket": "standard", "document_text": f"DOC_{doc} {_DOC} reported 92,921",
         "ground_truth": gt_error if gt == "E" else {"verdict": "CLEAN", "findings": []}}
        for doc, gt in (("A", "E"), ("B", "E"), ("C", "C"), ("D", "C"), ("E", "E"))
    ]
    data = Path(tmp_path / "items.jsonl")
    data.write_text("\n".join(json.dumps(x) for x in items) + "\n")
    payload = run_eval(base_url, "m", str(data), concurrency=1, out_json=tmp_path / "out.json")
    rows = {r["id"]: r for r in payload["items"]}

    final_calls = [r for r in requests if r.get("tool_choice") == "none"]
    assert rows["E"]["turn2_extra_call"] and rows["E"]["format_valid"] and rows["E"]["tp"] == 1
    assert len(final_calls) == 2 and final_calls[0]["tools"][0]["function"]["name"] == "run_python"
    assert rows["A"]["turn2_extra_call"] and rows["A"]["format_valid"] and rows["A"]["tp"] == 1
    assert rows["B"]["retried"] and rows["B"]["format_valid"] and rows["B"]["code"] == _OK_CODE
    retry_request = next(r for r in requests if "script failed" in str(r["messages"][-1]["content"]))
    assert any(m["role"] == "tool" and "requires a non-empty string" in m["content"] for m in retry_request["messages"])
    assert rows["C"]["turn1_reasoning_chars"] == len("thinking hard")
    assert rows["D"]["format_error"] == "no_fenced_json" and rows["D"]["turn2_text"] == "No JSON here."

    overall = payload["summary"]["overall"]
    assert overall["clean_fp_rate"] == 0.5 and overall["clean_fp_rate_format_valid"] == 1.0
    assert overall["invalid_rate"] == 0.2 and payload["summary"]["format_errors"] == {"no_fenced_json": 1}
    assert Decimal(str(overall["error_macro_f1"])) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
