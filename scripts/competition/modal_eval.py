"""Modal runner for Halo<->vLLM token-ID parity and Nemotron-3.5-Lightning H200 evals."""

import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

import modal

for _extra_path in ("/opt/halo_eval", "/workspace"):
    if Path(_extra_path).exists() and _extra_path not in sys.path:
        sys.path.insert(0, _extra_path)
if len(Path(__file__).resolve().parents) > 2:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from scripts.competition.protocol import build_parity_rows  # noqa: E402
from scripts.competition.python_sandbox import run_python_sandbox  # noqa: E402

try:
    from halo.data.chat_render import render_chat_template, tokenize_rendered
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.prompt_completion import render_prompt_completions
except ImportError:
    render_chat_template = None
    tokenize_rendered = None
    chat_template_kwargs = None
    render_prompt_completions = None

MODEL_ID_DEFAULT = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
EVAL_DATASET_DEFAULT = "ash01825/halo-audit-eval"

app = modal.App("halo-auditor-eval")
volume = modal.Volume.from_name("halo-audit-vol", create_if_missing=True, version=2)

_LOCAL_COMP_DIR = Path(__file__).resolve().parent

hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.1'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_CACHE": "/mnt/halo/hf/hub",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir(str(_LOCAL_COMP_DIR), remote_path="/opt/halo_eval/scripts/competition", ignore=["__pycache__"])
)

# Keep vllm_image's own PYTHONPATH intact per human-docs/modal.md so Halo's vLLM patches load.
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1")
    .entrypoint([])
    .run_commands("python3 -m venv --without-pip /opt/sandbox_venv && pip --python /opt/sandbox_venv/bin/python install --no-cache-dir numpy scipy pandas")
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_CACHE": "/mnt/halo/hf/hub",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir(str(_LOCAL_COMP_DIR), remote_path="/opt/halo_eval/scripts/competition", ignore=["__pycache__"])
)


@app.function(
    image=hopper_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def prepare_eval_and_parity(
    mode: str,
    model_id: str,
    dataset_repo: str,
    dataset_filename: str = "audit_test.jsonl",
) -> dict[str, object]:
    """Stage eval JSONLs on the volume and compute 5-row Halo token IDs for parity_smoke."""
    from datasets import load_dataset  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    if render_chat_template is None or tokenize_rendered is None or chat_template_kwargs is None:
        raise RuntimeError("halo.data rendering helpers are unavailable inside hopper_image")
    if Path(dataset_filename).name != dataset_filename:
        raise ValueError(f"dataset_filename must be a bare filename, got {dataset_filename!r}")

    volume.reload()
    eval_dir = Path("/mnt/halo/evals")
    eval_dir.mkdir(parents=True, exist_ok=True)

    audit_path = eval_dir / dataset_filename
    downloaded = hf_hub_download(repo_id=dataset_repo, filename=dataset_filename, repo_type="dataset")
    shutil.copyfile(downloaded, audit_path)

    if mode == "full_eval":
        gsm_path = eval_dir / "gsm8k_test200.jsonl"
        if not gsm_path.exists():
            gsm_rows = list(load_dataset("openai/gsm8k", "main", split="test[:200]"))
            gsm_path.write_text("\n".join(json.dumps(r) for r in gsm_rows) + "\n", encoding="utf-8")
        if_path = eval_dir / "ifeval_train200.jsonl"
        if not if_path.exists():
            if_rows = list(load_dataset("google/IFEval", split="train[:200]"))
            if_path.write_text("\n".join(json.dumps(r) for r in if_rows) + "\n", encoding="utf-8")

    out: dict[str, object] = {"status": "ok"}
    if mode == "parity_smoke":
        items = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()][:5]
        parity_rows = build_parity_rows(items)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        halo_parity: list[dict[str, object]] = []
        for row in parity_rows:
            kwargs = chat_template_kwargs(
                row,
                interleaved_thinking=False,
                tools_field="tools",
                reasoning_effort_field=None,
            )
            rendered = render_chat_template(
                tokenizer,
                copy.deepcopy(row["messages"]),
                add_generation_prompt=True,
                **kwargs,
            )
            encoded = tokenize_rendered(
                tokenizer,
                rendered,
                for_generation=True,
                truncation=False,
                padding=False,
            )
            halo_parity.append({"id": row["id"], "kind": row["kind"], "halo_token_ids": list(encoded["input_ids"])})
        parity_path = eval_dir / "parity_payload.json"
        parity_path.write_text(json.dumps({"parity_rows": parity_rows, "halo_parity": halo_parity}), encoding="utf-8")
        out["parity_count"] = len(halo_parity)

        # Verify Offline GRPO render_prompt_completions prefix invariant on Turn-1 and Turn-2 rows.
        if render_prompt_completions is not None and parity_rows:
            render_fn = partial(
                render_chat_template,
                tokenizer,
                **chat_template_kwargs(
                    parity_rows[0], interleaved_thinking=False, tools_field="tools", reasoning_effort_field=None
                ),
            )
            turn1_prompt = parity_rows[0]["messages"]
            turn1_comp = [{"role": "assistant", "content": '{"verdict": "CLEAN", "findings": []}'}]
            render_prompt_completions(render_fn, turn1_prompt, [("completions", turn1_comp)])
            multi_rows = [r for r in parity_rows if r["kind"] == "multiturn"]
            if multi_rows:
                turn2_prompt = multi_rows[0]["messages"]
                turn2_comp = [{"role": "assistant", "content": '```json\n{"verdict": "CLEAN", "findings": []}\n```'}]
                render_prompt_completions(render_fn, turn2_prompt, [("completions", turn2_comp)])
            out["offline_grpo_prefix_invariant"] = "ok"

    volume.commit()
    return out


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
)
def run_modal_eval(
    mode: str,
    model_id: str,
    seed: int,
    dataset_filename: str = "audit_test.jsonl",
    tag: str = "",
    enable_thinking: bool = False,
) -> dict[str, object]:
    """Boot vLLM on 1x H200 and run parity_smoke or full_eval."""
    if Path(dataset_filename).name != dataset_filename:
        raise ValueError(f"dataset_filename must be a bare filename, got {dataset_filename!r}")
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag).strip("_")
    tag_suffix = f"_{safe_tag}" if safe_tag else ""
    audit_dataset_path = str(Path("/mnt/halo/evals") / dataset_filename)
    think_flag = ["--enable-thinking"] if enable_thinking else []

    volume.reload()

    for sub in ("hf", "hf/hub", "hf/datasets", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    vllm_cmd = [
        "vllm",
        "serve",
        model_id,
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "nemotron_v3",
        "--max-model-len",
        "65536",
        "--gpu-memory-utilization",
        "0.88",
    ]
    os.environ["AUDIT_SANDBOX_PYTHON"] = "/opt/sandbox_venv/bin/python"
    log_path = Path(f"/mnt/halo/evals/vllm_serve{tag_suffix}_seed{seed}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen[bytes] | None = None

    try:
        proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 900.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_fh.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(f"vLLM exited prematurely ({proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen("http://localhost:8000/health", timeout=3.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(5.0)
        if not ready:
            raise TimeoutError("Timed out waiting for vLLM /health after 900s")

        eval_env = {**os.environ, "PYTHONPATH": f"/opt/halo_eval:{os.environ.get('PYTHONPATH', '')}"}
        results: dict[str, object] = {"mode": mode, "model_id": model_id, "seed": seed}

        if mode == "parity_smoke":
            # 1. Verify 5-row vLLM<->Halo token-ID parity via vLLM /tokenize.
            parity_payload = json.loads(Path("/mnt/halo/evals/parity_payload.json").read_text(encoding="utf-8"))
            parity_rows = parity_payload["parity_rows"]
            halo_parity = parity_payload["halo_parity"]
            assert parity_rows and halo_parity
            parity_report = []
            for row, halo_item in zip(parity_rows, halo_parity, strict=True):
                assert row["id"] == halo_item["id"]
                req_payload = json.dumps(
                    {
                        "model": model_id,
                        "messages": row["messages"],
                        "tools": json.loads(str(row["tools"])),
                        "add_generation_prompt": True,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    "http://localhost:8000/tokenize",
                    data=req_payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    vllm_tokens = json.loads(resp.read().decode("utf-8"))["tokens"]
                halo_tokens = halo_item["halo_token_ids"]
                diff_count = sum(1 for a, b in zip(vllm_tokens, halo_tokens, strict=False) if a != b) + abs(len(vllm_tokens) - len(halo_tokens))
                parity_report.append(
                    {
                        "id": row["id"],
                        "kind": row["kind"],
                        "vllm_len": len(vllm_tokens),
                        "halo_len": len(halo_tokens),
                        "token_diff": diff_count,
                    }
                )
            results["parity"] = parity_report
            mismatches = [r for r in parity_report if r["token_diff"] != 0]
            if mismatches:
                raise RuntimeError(f"vLLM<->Halo token-ID parity failed: {mismatches}")

            # 2. Verify Linux container sandbox RLIMIT_AS compatibility for heavy numerical libs.
            sandbox_checks = {}
            for name, code in (
                ("decimal", "from decimal import Decimal\nprint(Decimal('14.2') + Decimal('15.3'))"),
                ("numpy", "import numpy as np\nprint(np.sum([14.2, 15.3]))"),
                ("scipy", "from scipy import stats\nprint(round(float(2 * stats.t.sf(2.8, 48)), 6))"),
                ("pandas", "import io, pandas as pd\ndf = pd.read_csv(io.StringIO('a,b\\n14.2,15.3'))\nprint(float(df['a'].iloc[0] + df['b'].iloc[0]))"),
            ):
                sandbox_checks[name] = run_python_sandbox(code)
            results["linux_sandbox_checks"] = sandbox_checks

            # 3. Run 5-item live audit smoke eval.
            smoke_json = Path("/mnt/halo/evals/audit_smoke.json")
            subprocess.run(
                [
                    "python3",
                    "-m",
                    "scripts.competition.eval_auditor",
                    "--base-url",
                    "http://localhost:8000/v1",
                    "--model",
                    model_id,
                    "--dataset",
                    audit_dataset_path,
                    "--seed",
                    str(seed),
                    "--max-items",
                    "5",
                    "--concurrency",
                    "5",
                    "--max-tokens",
                    "16384",
                    "--out-json",
                    str(smoke_json),
                    *think_flag,
                ],
                cwd="/opt/halo_eval",
                env=eval_env,
                check=True,
            )
            audit_smoke = json.loads(smoke_json.read_text(encoding="utf-8"))
            full_out_path = Path(f"/mnt/halo/evals/parity_smoke{tag_suffix}_seed{seed}.json")
            full_results = {**results, "dataset_filename": dataset_filename, "audit_smoke": audit_smoke}
            full_out_path.write_text(json.dumps(full_results, indent=2), encoding="utf-8")
            results["audit_smoke_summary"] = audit_smoke["summary"]
            results["volume_result_file"] = full_out_path.name

        elif mode == "full_eval":
            audit_json = Path(f"/mnt/halo/evals/audit_eval{tag_suffix}_seed{seed}.json")
            retention_json = Path(f"/mnt/halo/evals/retention_eval{tag_suffix}_seed{seed}.json")
            subprocess.run(
                [
                    "python3",
                    "-m",
                    "scripts.competition.eval_auditor",
                    "--base-url",
                    "http://localhost:8000/v1",
                    "--model",
                    model_id,
                    "--dataset",
                    audit_dataset_path,
                    "--seed",
                    str(seed),
                    "--concurrency",
                    "16",
                    "--max-tokens",
                    "16384",
                    "--out-json",
                    str(audit_json),
                    *think_flag,
                ],
                cwd="/opt/halo_eval",
                env=eval_env,
                check=True,
            )
            subprocess.run(
                [
                    "python3",
                    "-m",
                    "scripts.competition.eval_retention",
                    "--base-url",
                    "http://localhost:8000/v1",
                    "--model",
                    model_id,
                    "--seed",
                    str(seed),
                    "--max-items",
                    "200",
                    "--concurrency",
                    "16",
                    "--max-tokens",
                    "16384",
                    "--gsm8k-jsonl",
                    "/mnt/halo/evals/gsm8k_test200.jsonl",
                    "--ifeval-jsonl",
                    "/mnt/halo/evals/ifeval_train200.jsonl",
                    "--out-json",
                    str(retention_json),
                    *think_flag,
                ],
                cwd="/opt/halo_eval",
                env=eval_env,
                check=True,
            )
            audit_eval = json.loads(audit_json.read_text(encoding="utf-8"))
            retention_eval = json.loads(retention_json.read_text(encoding="utf-8"))
            full_out_path = Path(f"/mnt/halo/evals/full_eval{tag_suffix}_seed{seed}.json")
            full_results = {
                **results,
                "dataset_filename": dataset_filename,
                "audit_eval": audit_eval,
                "retention_eval": retention_eval,
            }
            full_out_path.write_text(json.dumps(full_results, indent=2), encoding="utf-8")
            results["audit_summary"] = audit_eval["summary"]
            results["retention_summary"] = {k: retention_eval[k] for k in ("gsm8k", "ifeval")}
            results["volume_result_file"] = full_out_path.name
        else:
            raise ValueError(f"Unsupported mode {mode!r}")

        volume.commit()
        return results
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()
        volume.commit()


@app.function(
    image=hopper_image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def orchestrate_multi_seed_eval(
    model_id: str = MODEL_ID_DEFAULT,
    dataset_repo: str = EVAL_DATASET_DEFAULT,
    dataset_filename: str = "audit_test.jsonl",
    tag: str = "",
    seeds: str = "42,43,44",
    enable_thinking: bool = False,
    skip_stage: bool = False,
) -> dict[str, object]:
    """Run 3-seed full_eval in parallel across N x 1x H200 containers (disconnect-proof under --detach)."""
    volume.reload()
    eval_dir = Path("/mnt/halo/evals")
    required = (dataset_filename, "gsm8k_test200.jsonl", "ifeval_train200.jsonl")
    if not skip_stage or any(not (eval_dir / req).exists() for req in required):
        prepare_eval_and_parity.local(
            mode="full_eval",
            model_id=model_id,
            dataset_repo=dataset_repo,
            dataset_filename=dataset_filename,
        )
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    args = [
        ("full_eval", model_id, s, dataset_filename, tag, enable_thinking)
        for s in seed_list
    ]
    results = list(run_modal_eval.starmap(args))
    return {"status": "ok", "model_id": model_id, "tag": tag, "dataset_filename": dataset_filename, "results": results}


@app.local_entrypoint()
def main(
    mode: str = "parity_smoke",
    model_id: str = MODEL_ID_DEFAULT,
    dataset_repo: str = EVAL_DATASET_DEFAULT,
    dataset_filename: str = "audit_test.jsonl",
    tag: str = "",
    seed: int = 42,
    seeds: str = "",
    out_dir: str = "",
    enable_thinking: bool = False,
    skip_stage: bool = False,
) -> None:
    """Launch Modal parity smoke check or full Gate 1/2/3 eval (single-seed or parallel --seeds 42,43,44)."""
    if mode not in {"parity_smoke", "full_eval"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'parity_smoke' or 'full_eval'")

    if mode == "full_eval" and seeds.strip():
        res = orchestrate_multi_seed_eval.remote(
            model_id=model_id,
            dataset_repo=dataset_repo,
            dataset_filename=dataset_filename,
            tag=tag,
            seeds=seeds,
            enable_thinking=enable_thinking,
            skip_stage=skip_stage,
        )
        print("MULTI_SEED_EVAL_RESULT:", json.dumps(res, indent=2))
        return

    out_root = Path(out_dir) if out_dir else (Path.home() / "halo_audit_data/step1f")
    out_root.mkdir(parents=True, exist_ok=True)

    prepare_eval_and_parity.spawn(
        mode=mode,
        model_id=model_id,
        dataset_repo=dataset_repo,
        dataset_filename=dataset_filename,
    ).get()
    res = run_modal_eval.spawn(
        mode=mode,
        model_id=model_id,
        seed=seed,
        dataset_filename=dataset_filename,
        tag=tag,
        enable_thinking=enable_thinking,
    ).get()

    vol_file = str(res["volume_result_file"])
    out_path = out_root / vol_file
    out_path.unlink(missing_ok=True)
    subprocess.run(
        [sys.executable, "-m", "modal", "volume", "get", "halo-audit-vol", f"evals/{vol_file}", str(out_path)],
        check=True,
    )

    if mode == "parity_smoke":
        print("PARITY:", json.dumps(res["parity"], indent=2))
        print("LINUX_SANDBOX_EXIT_CODES:", {k: v["exit_code"] for k, v in res["linux_sandbox_checks"].items()})
        print("AUDIT_SMOKE_SUMMARY:", json.dumps(res["audit_smoke_summary"], indent=2))
    else:
        print("AUDIT_SUMMARY:", json.dumps(res["audit_summary"], indent=2))
        print("RETENTION_SUMMARY:", json.dumps(res["retention_summary"], indent=2))
    print("Saved:", out_path)
