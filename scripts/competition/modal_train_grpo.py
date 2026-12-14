"""Modal runner for Stage-2 Factorized Offline GRPO rollouts, dataset prep, LR sweep, and B200:4 training."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

for _extra_path in ("/opt/halo_grpo", "/workspace"):
    if Path(_extra_path).exists() and _extra_path not in sys.path:
        sys.path.insert(0, _extra_path)
if len(Path(__file__).resolve().parents) > 2:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

try:
    from scripts.competition.build_grpo_dataset import build_grpo_dataset, export_whitecircle_shards  # noqa: E402
except ImportError:
    build_grpo_dataset = None
    export_whitecircle_shards = None

STAGE1_MODEL_DEFAULT = "ash01825/nemotron-3.5-lightning-auditor-sft"
EVAL_DATASET_DEFAULT = "ash01825/halo-audit-eval"
GRPO_DATASET_REPO_DEFAULT = "ash01825/halo-audit-grpo"
GRPO_MODEL_REPO_DEFAULT = "ash01825/nemotron-3.5-lightning-auditor-grpo"
MAX_PROMPT_TOKENS_DEFAULT = 12288
STAGE2_OUTPUT_DIR_DEFAULT = "/mnt/halo/checkpoints/nemotron-3.5-lightning-grpo-stage2"
ROLLOUT_DIR_DEFAULT = "/mnt/halo/grpo_rollouts"
WC_SIDECAR_DIR_DEFAULT = "/mnt/halo/grpo_wc_scored"

_LOCAL_COMP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _LOCAL_COMP_DIR.parents[1] if len(_LOCAL_COMP_DIR.parents) > 1 else _LOCAL_COMP_DIR
_LOCAL_TESTS_COMP_DIR = _REPO_ROOT / "tests" / "cpu" / "competition"
_REMOTE_CONFIG_PATH = "/opt/halo_grpo/grpo_nemotron_lightning_ep4_lora.yaml"
_CHECKPOINT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")

UPLOAD_IGNORE_PATTERNS = [
    "checkpoint-*",
    "log/*",
    "logs/*",
    "resume_adapter/*",
    "resume_adapter/**",
    "resume_adapter.json",
    "trainer_state.json",
    "training_args.bin",
    "moe_expert_token_counts.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state*.pth",
]

app = modal.App("halo-auditor-grpo")
volume = modal.Volume.from_name("halo-audit-vol", create_if_missing=True, version=2)

hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .run_commands("pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.1'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_CACHE": "/mnt/halo/hf/hub",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir(
        str(_LOCAL_COMP_DIR),
        remote_path="/workspace/scripts/competition",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        str(_LOCAL_TESTS_COMP_DIR),
        remote_path="/workspace/tests/cpu/competition",
        ignore=["__pycache__", "*.pyc"],
    )
)

wc_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.1' "
        "'whitecircle>=0.1.0,<0.3.0'"
    )
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_CACHE": "/mnt/halo/hf/hub",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir(
        str(_LOCAL_COMP_DIR),
        remote_path="/workspace/scripts/competition",
        ignore=["__pycache__", "*.pyc"],
    )
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1")
    .entrypoint([])
    .run_commands(
        "python3 -m venv --without-pip /opt/sandbox_venv && "
        "pip --python /opt/sandbox_venv/bin/python install --no-cache-dir numpy scipy pandas"
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_CACHE": "/mnt/halo/hf/hub",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir(
        str(_LOCAL_COMP_DIR),
        remote_path="/opt/halo_grpo/scripts/competition",
        ignore=["__pycache__", "*.pyc"],
    )
)

blackwell_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
    .run_commands("pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.1'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_CACHE": "/mnt/halo/hf/hub",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_file(
        str(_LOCAL_COMP_DIR / "configs" / "grpo_nemotron_lightning_ep4_lora.yaml"),
        remote_path=_REMOTE_CONFIG_PATH,
    )
)


def locate_merged_export(output_dir: Path) -> Path:
    """Locate and validate a merged BF16 HuggingFace checkpoint directory under ``output_dir``."""
    candidates: list[Path] = [output_dir]
    if output_dir.exists():
        ckpt_dirs: list[tuple[int, Path]] = []
        for entry in output_dir.iterdir():
            if not entry.is_dir():
                continue
            match = _CHECKPOINT_STEP_RE.match(entry.name)
            if match:
                ckpt_dirs.append((int(match.group(1)), entry))
        ckpt_dirs.sort(key=lambda pair: pair[0], reverse=True)
        candidates.extend(path for _, path in ckpt_dirs)

    for candidate in candidates:
        config_path = candidate / "config.json"
        index_path = candidate / "model.safetensors.index.json"
        single_weights = candidate / "model.safetensors"
        if not config_path.exists():
            continue
        if index_path.exists():
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise RuntimeError(f"Empty or invalid weight_map in {index_path}")
            missing_shards = sorted({shard for shard in weight_map.values() if not (candidate / str(shard)).exists()})
            if missing_shards:
                raise RuntimeError(f"Merged export {candidate} is missing shards: {missing_shards[:5]}")
            return candidate
        if single_weights.exists():
            return candidate

    raise FileNotFoundError(
        f"No merged HF checkpoint (config.json + model.safetensors.index.json) found under {output_dir}"
    )


def _upload_merged_export_to_hf(export_dir: Path, push_model_repo: str) -> int:
    from huggingface_hub import HfApi  # noqa: PLC0415

    index_path = export_dir / "model.safetensors.index.json"
    tensor_count = len(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]) if index_path.exists() else 0
    api = HfApi()
    api.create_repo(repo_id=push_model_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=push_model_repo,
        repo_type="model",
        ignore_patterns=UPLOAD_IGNORE_PATTERNS,
    )
    return tensor_count


@app.function(
    image=hopper_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def stage_rollout_inputs(eval_dataset_repo: str = EVAL_DATASET_DEFAULT) -> dict[str, object]:
    """Stage audit_train/audit_test and replay JSONLs on CPU so 1x H200 spends zero time downloading datasets."""
    from datasets import load_dataset  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    volume.reload()
    raw_dir = Path("/mnt/halo/grpo_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("audit_train.jsonl", "audit_test.jsonl"):
        dl = hf_hub_download(repo_id=eval_dataset_repo, filename=fname, repo_type="dataset")
        shutil.copyfile(dl, raw_dir / fname)

    gsm_path = raw_dir / "gsm8k_train.jsonl"
    if not gsm_path.exists():
        gsm_rows = list(load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=42))
        gsm_path.write_text("\n".join(json.dumps(r) for r in gsm_rows) + "\n", encoding="utf-8")

    if_eval_path = raw_dir / "ifeval_eval200.jsonl"
    if_tail_path = raw_dir / "ifeval_train_tail.jsonl"
    if not if_eval_path.exists() or not if_tail_path.exists():
        full_if = load_dataset("google/IFEval", split="train")
        eval_rows = list(full_if.select(range(200)))
        tail_rows = list(full_if.select(range(200, len(full_if))))
        if_eval_path.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")
        if_tail_path.write_text("\n".join(json.dumps(r) for r in tail_rows) + "\n", encoding="utf-8")

    volume.commit()
    return {
        "status": "ok",
        "audit_train": str(raw_dir / "audit_train.jsonl"),
        "gsm8k_train": str(gsm_path),
        "ifeval_tail": str(if_tail_path),
        "ifeval_eval": str(if_eval_path),
    }


def _discover_rollout_files(rdir: Path, prefix: str) -> list[Path]:
    """Return sharded rollout JSONLs when present, otherwise the single-worker JSONL."""
    sharded = sorted(rdir.glob(f"{prefix}_shard*.jsonl"))
    if sharded:
        return sharded
    single = rdir / f"{prefix}.jsonl"
    return [single] if single.exists() else []


def _aggregate_shard_summaries(shard_results: list[dict[str, object]]) -> dict[str, object]:
    """Combine per-shard rollout summaries into a single dataset-level health report."""
    total_counts: dict[str, int] = {}
    totals = {
        "turn1_groups": 0,
        "turn1_non_degenerate": 0,
        "turn2_groups": 0,
        "turn2_non_degenerate": 0,
        "replay_groups": 0,
        "replay_non_degenerate": 0,
        "dropped_turn2_length": 0,
    }
    for res in shard_results:
        summary = res.get("summary") if isinstance(res.get("summary"), dict) else {}
        for k in totals:
            totals[k] += int(summary.get(k, 0))
        for ck, cv in (summary.get("counts") or {}).items():
            total_counts[str(ck)] = total_counts.get(str(ck), 0) + int(cv)
    valid_t1 = total_counts.get("t1_valid_grounded", 0)
    uniq_t1 = total_counts.get("t1_unique_stdouts", 0)
    return {
        "num_shards": len(shard_results),
        **totals,
        "stdout_dedup_savings_ratio": round(valid_t1 / max(1, uniq_t1), 3) if valid_t1 else 1.0,
        "counts": total_counts,
        "shards": [res.get("summary", {}) for res in shard_results],
    }


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_rollout_generation(
    model_id: str = STAGE1_MODEL_DEFAULT,
    out_dir: str = ROLLOUT_DIR_DEFAULT,
    max_audit_prompts: int = 900,
    max_turn2_prompts: int = 450,
    max_replay_prompts: int = 360,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS_DEFAULT,
    max_completion_tokens: int = 4096,
    temperature: float = 0.8,
    concurrency: int = 24,
    seed: int = 42,
    resume: bool = False,
    pilot: int | None = None,
    num_shards: int = 1,
    shard_idx: int = 0,
) -> dict[str, object]:
    """Serve Stage-1 checkpoint on 1x H200 vLLM and generate Factorized Offline GRPO rollouts."""
    volume.reload()
    for sub in ("hf", "hf/hub", "hf/datasets", "grpo_rollouts", "grpo_wc_shards"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    raw_dir = Path("/mnt/halo/grpo_raw")
    for req in ("audit_train.jsonl", "gsm8k_train.jsonl", "ifeval_train_tail.jsonl"):
        if not (raw_dir / req).exists():
            raise FileNotFoundError(f"Missing staged rollout input: {raw_dir / req}; run stage_rollout_inputs first")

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
    suffix = f"_shard{shard_idx:02d}of{num_shards:02d}" if num_shards > 1 else ""
    log_path = Path(out_dir) / f"vllm_rollouts{suffix}.log"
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

        cmd = [
            sys.executable,
            "-m",
            "scripts.competition.generate_grpo_rollouts",
            "--base-url",
            "http://localhost:8000/v1",
            "--model",
            model_id,
            "--train-jsonl",
            str(raw_dir / "audit_train.jsonl"),
            "--out-dir",
            out_dir,
            "--tokenizer",
            model_id,
            "--max-audit-prompts",
            str(max_audit_prompts),
            "--max-turn2-prompts",
            str(max_turn2_prompts),
            "--max-replay-prompts",
            str(max_replay_prompts),
            "--max-prompt-tokens",
            str(max_prompt_tokens),
            "--max-completion-tokens",
            str(max_completion_tokens),
            "--temperature",
            str(temperature),
            "--concurrency",
            str(concurrency),
            "--seed",
            str(seed),
            "--gsm8k-local-jsonl",
            str(raw_dir / "gsm8k_train.jsonl"),
            "--ifeval-local-jsonl",
            str(raw_dir / "ifeval_train_tail.jsonl"),
            "--num-shards",
            str(num_shards),
            "--shard-idx",
            str(shard_idx),
        ]
        if resume:
            cmd.append("--resume")
        if pilot is not None:
            cmd.extend(["--pilot", str(pilot)])

        run_env = {**os.environ, "PYTHONPATH": f"/opt/halo_grpo:{os.environ.get('PYTHONPATH', '')}"}
        subprocess.run(cmd, env=run_env, check=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()
        volume.commit()

    summary_path = Path(out_dir) / f"rollout_summary{suffix}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return {
        "status": "ok",
        "mode": "rollouts",
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "out_dir": out_dir,
        "summary": summary,
    }


@app.function(
    image=hopper_image,
    cpu=2,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=5 * 3600,
)
def orchestrate_rollouts(
    eval_dataset_repo: str = EVAL_DATASET_DEFAULT,
    model_id: str = STAGE1_MODEL_DEFAULT,
    out_dir: str = ROLLOUT_DIR_DEFAULT,
    max_audit_prompts: int = 900,
    max_turn2_prompts: int = 450,
    max_replay_prompts: int = 360,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS_DEFAULT,
    concurrency: int = 24,
    seed: int = 42,
    resume: bool = False,
    pilot: int | None = None,
    num_shards: int = 1,
    skip_stage: bool = False,
) -> dict[str, object]:
    """Remote coordinator so ``modal run --detach`` survives local disconnects across 1..N parallel H200 workers."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    volume.reload()
    raw_dir = Path("/mnt/halo/grpo_raw")
    required = ("audit_train.jsonl", "audit_test.jsonl", "gsm8k_train.jsonl", "ifeval_train_tail.jsonl", "ifeval_eval200.jsonl")
    if not skip_stage or any(not (raw_dir / req).exists() for req in required):
        stage_rollout_inputs.local(eval_dataset_repo=eval_dataset_repo)

    if num_shards == 1:
        return run_rollout_generation.remote(
            model_id=model_id,
            out_dir=out_dir,
            max_audit_prompts=max_audit_prompts,
            max_turn2_prompts=max_turn2_prompts,
            max_replay_prompts=max_replay_prompts,
            max_prompt_tokens=max_prompt_tokens,
            concurrency=concurrency,
            seed=seed,
            resume=resume,
            pilot=pilot,
            num_shards=1,
            shard_idx=0,
        )

    shard_args = [
        (
            model_id,
            out_dir,
            max_audit_prompts,
            max_turn2_prompts,
            max_replay_prompts,
            max_prompt_tokens,
            4096,
            0.8,
            concurrency,
            seed,
            resume,
            pilot,
            num_shards,
            idx,
        )
        for idx in range(num_shards)
    ]
    shard_results = list(run_rollout_generation.starmap(shard_args))
    volume.reload()
    combined = _aggregate_shard_summaries(shard_results)
    out_path = Path(out_dir) / "rollout_summary_combined.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    volume.commit()
    return {"status": "ok", "mode": "rollouts_parallel", "out_dir": out_dir, "summary": combined}


@app.function(
    image=hopper_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def prepare_and_verify_grpo(
    model_id: str = STAGE1_MODEL_DEFAULT,
    dataset_repo: str = GRPO_DATASET_REPO_DEFAULT,
    rollout_dir: str = ROLLOUT_DIR_DEFAULT,
    wc_sidecar_dir: str = WC_SIDECAR_DIR_DEFAULT,
    wc_weight: float = 0.15,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS_DEFAULT,
    export_shards_only: bool = False,
) -> dict[str, object]:
    """Run in-container hygiene + stock-image checks, export WC shards, merge sidecar, verify parity, push HF."""
    from datasets import load_dataset  # noqa: PLC0415

    if build_grpo_dataset is None or export_whitecircle_shards is None:
        raise RuntimeError("scripts.competition.build_grpo_dataset is unavailable inside hopper_image")

    for pkg in ("openai", "numpy", "scipy", "pandas"):
        __import__(pkg)

    subprocess.run(
        ["ruff", "check", "scripts/competition", "tests/cpu/competition"],
        cwd="/workspace",
        check=True,
    )
    pytest_targets = ["tests/cpu/competition"]
    if Path("/workspace/tests/cpu/conventions").exists():
        pytest_targets.append("tests/cpu/conventions")
    subprocess.run(
        ["pytest", "-o", "addopts=-ra", *pytest_targets],
        cwd="/workspace",
        check=True,
    )

    volume.reload()
    rdir = Path(rollout_dir)
    turn1_files = _discover_rollout_files(rdir, "turn1_rollouts")
    turn2_files = _discover_rollout_files(rdir, "turn2_rollouts")
    replay_files = _discover_rollout_files(rdir, "replay_rollouts")
    if not turn2_files and export_shards_only:
        raise FileNotFoundError(f"No turn2_rollouts*.jsonl files found in {rdir}")
    shard_res = (
        export_whitecircle_shards(turn2_files, Path("/mnt/halo/grpo_wc_shards"), shard_size=350)
        if turn2_files
        else {"exported_rows": 0, "num_shards": 0, "shards": []}
    )
    if export_shards_only:
        volume.commit()
        return {"status": "ok", "mode": "export_shards", "shards": shard_res}

    rollout_files = [*turn1_files, *turn2_files, *replay_files]
    if not rollout_files:
        raise FileNotFoundError(f"No rollout JSONLs found in {rdir}")

    raw_dir = Path("/mnt/halo/grpo_raw")
    sidecar = Path(wc_sidecar_dir) if wc_sidecar_dir and Path(wc_sidecar_dir).exists() else None
    built_dir = Path("/mnt/halo/grpo_built")

    stats = build_grpo_dataset(
        rollout_jsonls=rollout_files,
        out_dir=built_dir,
        wc_sidecar_dir=sidecar,
        wc_weight=wc_weight,
        disjoint_from=[raw_dir / "audit_test.jsonl"] if (raw_dir / "audit_test.jsonl").exists() else [],
        ifeval_eval_jsonl=(raw_dir / "ifeval_eval200.jsonl") if (raw_dir / "ifeval_eval200.jsonl").exists() else None,
        tokenizer_id=model_id,
        max_prompt_tokens=max_prompt_tokens,
        push_to_hub=dataset_repo,
    )
    loaded = load_dataset(dataset_repo, download_mode="force_redownload")
    if "train" not in loaded or "validation" not in loaded:
        raise RuntimeError(f"Unexpected HF dataset splits for {dataset_repo}: {list(loaded.keys())}")

    volume.commit()
    return {
        "status": "ok",
        "mode": "prep",
        "dataset_repo": dataset_repo,
        "shards": shard_res,
        "hf_splits": {k: len(loaded[k]) for k in loaded},
        "stats": stats,
    }


def _resolve_grpo_config_path(dataset_repo: str, base_config_path: Path = Path(_REMOTE_CONFIG_PATH)) -> Path:
    """Return base YAML or a temp copy patched with ``dataset`` (CLI --dataset override is refused by Halo)."""
    if dataset_repo == GRPO_DATASET_REPO_DEFAULT:
        return base_config_path
    import yaml  # noqa: PLC0415

    cfg = yaml.safe_load(base_config_path.read_text(encoding="utf-8")) or {}
    cfg["dataset"] = [dataset_repo]
    patched_path = Path("/tmp/grpo_nemotron_lightning_ep4_lora_override.yaml")
    patched_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return patched_path


@app.function(
    image=wc_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=2 * 3600,
)
def score_whitecircle(
    rollout_dir: str = ROLLOUT_DIR_DEFAULT,
    out_dir: str = WC_SIDECAR_DIR_DEFAULT,
    shards_dir: str = "",
    env_id: str = "",
    shard_size: int = 350,
    resume: bool = False,
) -> dict[str, object]:
    """Sync White Circle epistemic policies and score Turn-2 Offline GRPO shards on Modal CPU."""
    import yaml  # noqa: PLC0415

    if export_whitecircle_shards is None:
        raise RuntimeError("scripts.competition.build_grpo_dataset is unavailable inside wc_image")
    target_env = (env_id or os.environ.get("WHITECIRCLE_ENV_ID") or "").strip()
    if not target_env:
        raise ValueError("WHITECIRCLE_ENV_ID is required (set in whitecircle-secret or pass --env-id)")

    volume.reload()
    rdir = Path(rollout_dir)
    turn2_files = _discover_rollout_files(rdir, "turn2_rollouts")
    if not turn2_files:
        raise FileNotFoundError(f"No turn2_rollouts*.jsonl files found in {rdir}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    shard_path = Path(shards_dir) if shards_dir else (out_path / "shards")
    shard_res = export_whitecircle_shards(turn2_files, shard_path, shard_size=shard_size)

    policies_json = "/workspace/scripts/competition/configs/whitecircle_epistemic_policies.json"
    sync_proc = subprocess.run(
        [
            sys.executable,
            "scripts/before_training/create_whitecircle_policies.py",
            "--environment-id",
            target_env,
            "--policies",
            policies_json,
        ],
        cwd="/workspace",
        capture_output=True,
        text=True,
        check=True,
    )
    print(sync_proc.stdout)
    idx = sync_proc.stdout.rfind("rewards:")
    if idx < 0:
        raise RuntimeError(f"create_whitecircle_policies.py did not print a rewards: block:\n{sync_proc.stdout}")
    rewards_cfg = yaml.safe_load(sync_proc.stdout[idx:]) or {}
    terms = rewards_cfg.get("rewards")
    if not isinstance(terms, list) or not terms:
        raise RuntimeError(f"Parsed empty rewards config from policy sync:\n{sync_proc.stdout[idx:]}")
    for term in terms:
        term["weight"] = 1.0
        term["view"] = "final"
        term["max_concurrency"] = 1
        term["max_retries"] = 8
        term["on_error"] = "invalid"

    runtime_cfg = Path("/tmp/wc_score_runtime.yaml")
    runtime_cfg.write_text(yaml.safe_dump(rewards_cfg, sort_keys=False), encoding="utf-8")

    scored_files: list[str] = []
    total_scored_rows = 0
    try:
        for shard_file_str in shard_res["shards"]:
            shard_file = Path(str(shard_file_str))
            shard_num = shard_file.stem.split("_")[-1]
            scored_file = out_path / f"wc_scored_{shard_num}.jsonl"
            if not (resume and scored_file.exists() and scored_file.stat().st_size > 0):
                tmp_scored = out_path / f".wc_scored_{shard_num}.jsonl.tmp"
                subprocess.run(
                    [
                        sys.executable,
                        "scripts/before_training/score_offline_grpo.py",
                        str(runtime_cfg),
                        "--input",
                        str(shard_file),
                        "--output",
                        str(tmp_scored),
                    ],
                    cwd="/workspace",
                    check=True,
                )
                tmp_scored.replace(scored_file)
                volume.commit()
            rows_n = sum(1 for line in scored_file.read_text(encoding="utf-8").splitlines() if line.strip())
            total_scored_rows += rows_n
            scored_files.append(str(scored_file))
    finally:
        volume.commit()

    return {
        "status": "ok",
        "mode": "score_wc",
        "env_id": target_env,
        "rewards_config": rewards_cfg,
        "shards": shard_res,
        "scored_files": scored_files,
        "total_scored_rows": total_scored_rows,
    }


@app.function(
    image=blackwell_image,
    gpu="B200:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_single_lr_sweep(
    model_id: str = STAGE1_MODEL_DEFAULT,
    dataset_repo: str = GRPO_DATASET_REPO_DEFAULT,
    lr: float = 1.0e-5,
) -> dict[str, object]:
    """Run one 20-step LR sweep arm on its own 4x B200 container so all 3 LRs execute in parallel."""
    import whitehalo as wh  # noqa: PLC0415

    volume.reload()
    for sub in ("hf", "hf/hub", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    cfg_path = _resolve_grpo_config_path(dataset_repo)
    lr_tag = f"{lr:.1e}".replace("+", "")
    # Isolate mutable per-container caches on local NVMe /tmp so concurrent B200:4 sweep arms
    # never collide on /mnt/halo/hf/* during volume.commit() (HF_HUB_CACHE stays read-only).
    os.environ["TMPDIR"] = "/tmp"
    os.environ["HF_DATASETS_CACHE"] = f"/tmp/hf_datasets_{lr_tag}"
    os.environ["TRITON_CACHE_DIR"] = f"/tmp/triton_cache_{lr_tag}"
    os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"] = f"/tmp/fa4_cache_{lr_tag}"
    sweep_out_dir = Path(f"/mnt/halo/checkpoints/nemotron-3.5-lightning-grpo-sweep-{lr_tag}")
    overrides = [
        wh.override("model_name_or_path", model_id),
        wh.override("output_dir", str(sweep_out_dir)),
        wh.override("overwrite_output_dir", True),
        wh.override("learning_rate", float(lr)),
        wh.override("max_steps", 20),
        wh.override("warmup_steps", 4),
        wh.override("eval_steps", 10),
        wh.override("save_strategy", "no"),
        wh.override("push_to_hub", False),
        wh.override("report_to", "none"),
    ]
    result = wh.grpo(
        wh.config_file(cfg_path),
        mode=wh.GrpoMode.OFFLINE,
        nproc=4,
        overrides=overrides,
    )
    volume.commit()
    log_tail = ""
    log_file = sweep_out_dir / "log" / "run.log"
    if log_file.exists():
        log_tail = log_file.read_text(encoding="utf-8", errors="replace")[-3000:]
    if result.returncode != 0:
        raise RuntimeError(f"Stage-2 GRPO LR sweep failed at lr={lr} (code {result.returncode})\n{log_tail}")
    return {"lr": lr, "returncode": result.returncode, "output_dir": str(sweep_out_dir), "log_tail": log_tail}


@app.function(
    image=hopper_image,
    cpu=2,
    memory=4096,
    timeout=2 * 3600,
)
def orchestrate_lr_sweep(
    model_id: str = STAGE1_MODEL_DEFAULT,
    dataset_repo: str = GRPO_DATASET_REPO_DEFAULT,
    sweep_lrs: str = "5e-6,1e-5,1.5e-5",
) -> dict[str, object]:
    """Fan out all 3 LR sweep arms in parallel across 4x B200 containers (~5-6 min wall-clock)."""
    parsed_lrs = [float(x.strip()) for x in sweep_lrs.split(",") if x.strip()]
    results = list(run_single_lr_sweep.starmap([(model_id, dataset_repo, lr) for lr in parsed_lrs]))
    return {"status": "ok", "mode": "sweep_parallel", "results": results}


@app.function(
    image=blackwell_image,
    gpu="B200:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_stage2_grpo(
    mode: str = "sweep",
    model_id: str = STAGE1_MODEL_DEFAULT,
    dataset_repo: str = GRPO_DATASET_REPO_DEFAULT,
    push_model_repo: str = GRPO_MODEL_REPO_DEFAULT,
    output_dir: str = STAGE2_OUTPUT_DIR_DEFAULT,
    learning_rate: float = 1.0e-5,
    sweep_lrs: str = "5e-6,1e-5,1.5e-5",
    resume: bool = False,
    overwrite: bool = False,
) -> dict[str, object]:
    """Run 20-step Val LR sweep or full 1-epoch Stage-2 Offline GRPO on 4x B200 (EP=4, FA4)."""
    import whitehalo as wh  # noqa: PLC0415

    if mode not in {"sweep", "full"}:
        raise ValueError(f"Unsupported GRPO mode {mode!r}; expected 'sweep' or 'full'")
    if resume and overwrite:
        raise ValueError("Cannot pass both resume=True and overwrite=True")

    volume.reload()
    for sub in ("hf", "hf/hub", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    cfg_path = _resolve_grpo_config_path(dataset_repo)

    if mode == "sweep":
        sweep_results: list[dict[str, object]] = []
        for lr in [float(x.strip()) for x in sweep_lrs.split(",") if x.strip()]:
            lr_tag = f"{lr:.1e}".replace("+", "")
            sweep_out_dir = Path(f"/mnt/halo/checkpoints/nemotron-3.5-lightning-grpo-sweep-{lr_tag}")
            overrides = [
                wh.override("model_name_or_path", model_id),
                wh.override("output_dir", str(sweep_out_dir)),
                wh.override("overwrite_output_dir", True),
                wh.override("learning_rate", float(lr)),
                wh.override("max_steps", 20),
                wh.override("warmup_steps", 4),
                wh.override("eval_steps", 10),
                wh.override("save_strategy", "no"),
                wh.override("push_to_hub", False),
                wh.override("report_to", "none"),
            ]
            result = wh.grpo(
                wh.config_file(cfg_path),
                mode=wh.GrpoMode.OFFLINE,
                nproc=4,
                overrides=overrides,
            )
            volume.commit()
            log_tail = ""
            log_file = sweep_out_dir / "log" / "run.log"
            if log_file.exists():
                log_tail = log_file.read_text(encoding="utf-8", errors="replace")[-3000:]
            sweep_results.append(
                {"lr": lr, "returncode": result.returncode, "output_dir": str(sweep_out_dir), "log_tail": log_tail}
            )
            if result.returncode != 0:
                raise RuntimeError(f"Stage-2 GRPO LR sweep failed at lr={lr} (code {result.returncode})")
        return {"status": "ok", "mode": "sweep", "results": sweep_results}

    full_out_dir = Path(output_dir)
    overrides = [
        wh.override("model_name_or_path", model_id),
        wh.override("output_dir", str(full_out_dir)),
        wh.override("learning_rate", float(learning_rate)),
        wh.override("push_to_hub", False),
        wh.override("report_to", "none"),
    ]
    if resume:
        overrides.extend(
            [
                wh.override("resume_from_checkpoint", True),
                wh.override("allow_optimizer_warm_restart", True),
            ]
        )
    elif overwrite:
        overrides.append(wh.override("overwrite_output_dir", True))

    result = wh.grpo(
        wh.config_file(cfg_path),
        mode=wh.GrpoMode.OFFLINE,
        nproc=4,
        overrides=overrides,
    )
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"Halo Stage-2 Offline GRPO failed with exit code {result.returncode}")

    export_dir = locate_merged_export(full_out_dir)
    index_path = export_dir / "model.safetensors.index.json"
    tensor_count = len(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]) if index_path.exists() else 0

    uploaded_repo = None
    if push_model_repo:
        tensor_count = _upload_merged_export_to_hf(export_dir, push_model_repo)
        uploaded_repo = push_model_repo

    volume.commit()
    return {
        "status": "ok",
        "mode": "full",
        "learning_rate": learning_rate,
        "output_dir": str(full_out_dir),
        "export_dir": str(export_dir),
        "tensor_count": tensor_count,
        "uploaded_repo": uploaded_repo,
    }


@app.function(
    image=hopper_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def upload_grpo_export(
    output_dir: str = STAGE2_OUTPUT_DIR_DEFAULT,
    push_model_repo: str = GRPO_MODEL_REPO_DEFAULT,
) -> dict[str, object]:
    """Retry or run private HF Hub upload from an existing Stage-2 checkpoint on CPU."""
    if not push_model_repo:
        raise ValueError("push_model_repo must be non-empty for upload mode")
    volume.reload()
    export_dir = locate_merged_export(Path(output_dir))
    tensor_count = _upload_merged_export_to_hf(export_dir, push_model_repo)
    return {
        "status": "ok",
        "mode": "upload",
        "output_dir": output_dir,
        "export_dir": str(export_dir),
        "tensor_count": tensor_count,
        "uploaded_repo": push_model_repo,
    }


@app.local_entrypoint()
def main(
    mode: str = "rollouts",
    model_id: str = STAGE1_MODEL_DEFAULT,
    eval_dataset_repo: str = EVAL_DATASET_DEFAULT,
    dataset_repo: str = GRPO_DATASET_REPO_DEFAULT,
    push_model_repo: str = GRPO_MODEL_REPO_DEFAULT,
    output_dir: str = STAGE2_OUTPUT_DIR_DEFAULT,
    rollout_dir: str = ROLLOUT_DIR_DEFAULT,
    wc_sidecar_dir: str = WC_SIDECAR_DIR_DEFAULT,
    wc_weight: float = 0.15,
    learning_rate: float = 1.0e-5,
    max_audit_prompts: int = 900,
    max_turn2_prompts: int = 450,
    max_replay_prompts: int = 360,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS_DEFAULT,
    concurrency: int = 24,
    seed: int = 42,
    pilot: int | None = None,
    num_shards: int = 1,
    skip_stage: bool = False,
    resume: bool = False,
    overwrite: bool = False,
) -> None:
    """Run Stage-2 GRPO pipeline: rollouts, export_shards, prep, sweep, full, or upload."""
    if mode == "rollouts":
        res = orchestrate_rollouts.remote(
            eval_dataset_repo=eval_dataset_repo,
            model_id=model_id,
            out_dir=rollout_dir,
            max_audit_prompts=max_audit_prompts,
            max_turn2_prompts=max_turn2_prompts,
            max_replay_prompts=max_replay_prompts,
            max_prompt_tokens=max_prompt_tokens,
            concurrency=concurrency,
            seed=seed,
            resume=resume,
            pilot=pilot,
            num_shards=num_shards,
            skip_stage=skip_stage,
        )
        print("GRPO_ROLLOUT_RESULT:", json.dumps(res, indent=2))
    elif mode in {"export_shards", "prep"}:
        res = prepare_and_verify_grpo.remote(
            model_id=model_id,
            dataset_repo=dataset_repo,
            rollout_dir=rollout_dir,
            wc_sidecar_dir=wc_sidecar_dir,
            wc_weight=wc_weight,
            max_prompt_tokens=max_prompt_tokens,
            export_shards_only=(mode == "export_shards"),
        )
        print("GRPO_PREP_RESULT:", json.dumps(res, indent=2))
    elif mode == "score_wc":
        res = score_whitecircle.remote(
            rollout_dir=rollout_dir,
            out_dir=wc_sidecar_dir,
            resume=resume,
        )
        print("GRPO_WC_SCORE_RESULT:", json.dumps(res, indent=2))
    elif mode == "sweep":
        res = orchestrate_lr_sweep.remote(
            model_id=model_id,
            dataset_repo=dataset_repo,
        )
        print("STAGE2_GRPO_SWEEP_RESULT:", json.dumps(res, indent=2))
    elif mode == "full":
        res = run_stage2_grpo.remote(
            mode="full",
            model_id=model_id,
            dataset_repo=dataset_repo,
            push_model_repo=push_model_repo,
            output_dir=output_dir,
            learning_rate=learning_rate,
            resume=resume,
            overwrite=overwrite,
        )
        print("STAGE2_GRPO_RESULT:", json.dumps(res, indent=2))
    elif mode == "upload":
        res = upload_grpo_export.remote(output_dir=output_dir, push_model_repo=push_model_repo)
        print("UPLOAD_GRPO_RESULT:", json.dumps(res, indent=2))
    else:
        raise ValueError(
            f"Unsupported mode {mode!r}; expected rollouts, export_shards, score_wc, prep, sweep, full, or upload"
        )
