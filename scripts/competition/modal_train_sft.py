"""Modal runner for Stage-1 SFT dataset verification/upload and 4x B200 EP4 LoRA training."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import modal

for _extra_path in ("/opt/halo_sft", "/workspace"):
    if Path(_extra_path).exists() and _extra_path not in sys.path:
        sys.path.insert(0, _extra_path)
if len(Path(__file__).resolve().parents) > 2:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

try:
    from scripts.competition.build_sft_dataset import build_sft_dataset  # noqa: E402
except ImportError:
    build_sft_dataset = None

MODEL_ID_DEFAULT = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
SFT_DATASET_REPO_DEFAULT = "ash01825/halo-audit-sft"
SFT_MODEL_REPO_DEFAULT = "ash01825/nemotron-3.5-lightning-auditor-sft"
MAX_TOKENS_DEFAULT = 16384

_LOCAL_COMP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _LOCAL_COMP_DIR.parents[1] if len(_LOCAL_COMP_DIR.parents) > 1 else _LOCAL_COMP_DIR
_LOCAL_TESTS_COMP_DIR = _REPO_ROOT / "tests" / "cpu" / "competition"
_REMOTE_CONFIG_PATH = "/opt/halo_sft/sft_nemotron_lightning_ep4_lora.yaml"
_CHECKPOINT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")
STAGE1_OUTPUT_DIR_DEFAULT = "/mnt/halo/checkpoints/nemotron-3.5-lightning-sft-stage1"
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

app = modal.App("halo-auditor-sft")
volume = modal.Volume.from_name("halo-audit-vol", create_if_missing=True, version=2)

prep_image = (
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
        str(_LOCAL_COMP_DIR / "configs" / "sft_nemotron_lightning_ep4_lora.yaml"),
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


@app.function(
    image=prep_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def prepare_and_verify_sft(
    model_id: str = MODEL_ID_DEFAULT,
    dataset_repo: str = SFT_DATASET_REPO_DEFAULT,
    max_tokens: int = MAX_TOKENS_DEFAULT,
) -> dict[str, object]:
    """Run in-container ruff/CPU tests, exact tokenizer filtering, and private HF dataset upload."""
    from datasets import load_dataset  # noqa: PLC0415

    if build_sft_dataset is None:
        raise RuntimeError("scripts.competition.build_sft_dataset is unavailable inside prep_image")

    volume.reload()
    for sub in ("hf", "hf/hub", "hf/datasets", "sft_built"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["ruff", "check", "scripts/competition", "tests/cpu/competition"],
        cwd="/workspace",
        check=True,
    )
    subprocess.run(
        ["pytest", "-o", "addopts=-ra", "tests/cpu/competition"],
        cwd="/workspace",
        check=True,
    )

    raw_dir = Path("/mnt/halo/sft_raw")
    train_raw = raw_dir / "train_sft.jsonl"
    val_raw = raw_dir / "val_sft.jsonl"
    test_holdout = raw_dir / "audit_test.jsonl"
    for req in (train_raw, val_raw, test_holdout):
        if not req.exists():
            raise FileNotFoundError(f"Missing staged SFT input file on volume: {req}")

    built_dir = Path("/mnt/halo/sft_built")
    stats = build_sft_dataset(
        train_sft_jsonl=train_raw,
        val_sft_jsonl=val_raw,
        out_dir=built_dir,
        disjoint_from=[test_holdout],
        max_tokens=max_tokens,
        tokenizer_id=model_id,
        push_to_hub=dataset_repo,
    )
    if not stats.get("tokenizer_used"):
        raise RuntimeError("build_sft_dataset did not apply the exact Nemotron tokenizer")
    if int(stats.get("train_token_max", max_tokens + 1)) > max_tokens:
        raise RuntimeError(f"train_token_max exceeded {max_tokens}: {stats.get('train_token_max')}")
    if int(stats.get("val_token_max", max_tokens + 1)) > max_tokens:
        raise RuntimeError(f"val_token_max exceeded {max_tokens}: {stats.get('val_token_max')}")

    loaded = load_dataset(dataset_repo, download_mode="force_redownload")
    if "train" not in loaded or "validation" not in loaded:
        raise RuntimeError(f"Unexpected HF dataset splits for {dataset_repo}: {list(loaded.keys())}")
    if len(loaded["train"]) != int(stats["train_total"]):
        raise RuntimeError(f"HF train count {len(loaded['train'])} != built {stats['train_total']}")
    if len(loaded["validation"]) != int(stats["val_total"]):
        raise RuntimeError(f"HF validation count {len(loaded['validation'])} != built {stats['val_total']}")

    volume.commit()
    return {
        "status": "ok",
        "dataset_repo": dataset_repo,
        "hf_splits": {k: len(loaded[k]) for k in loaded},
        "stats": stats,
    }


def _upload_merged_export_to_hf(export_dir: Path, push_model_repo: str) -> int:
    """Create private HF model repo if needed, upload clean merged weights, and return tensor count."""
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
    image=prep_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def upload_sft_export(
    output_dir: str = STAGE1_OUTPUT_DIR_DEFAULT,
    push_model_repo: str = SFT_MODEL_REPO_DEFAULT,
) -> dict[str, object]:
    """Retry or run private HF Hub upload from an existing Stage-1 checkpoint on CPU."""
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


@app.function(
    image=blackwell_image,
    gpu="B200:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_stage1_sft(
    mode: str = "smoke",
    model_id: str = MODEL_ID_DEFAULT,
    push_model_repo: str = SFT_MODEL_REPO_DEFAULT,
    resume: bool = False,
    overwrite: bool = False,
) -> dict[str, object]:
    """Run 5-step smoke or full 2-epoch Stage-1 EP4 LoRA SFT on 4x B200 and push merged BF16 export."""
    import whitehalo as wh  # noqa: PLC0415

    if mode not in {"smoke", "full"}:
        raise ValueError(f"Unsupported SFT mode {mode!r}; expected 'smoke' or 'full'")
    if resume and overwrite:
        raise ValueError("Cannot pass both resume=True and overwrite=True")

    volume.reload()
    for sub in ("hf", "hf/hub", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    if mode == "smoke":
        output_dir = Path("/mnt/halo/checkpoints/nemotron-3.5-lightning-sft-smoke")
        overrides = [
            wh.override("model_name_or_path", model_id),
            wh.override("output_dir", str(output_dir)),
            wh.override("overwrite_output_dir", True),
            wh.override("max_steps", 5),
            wh.override("eval_steps", 5),
            wh.override("save_strategy", "steps"),
            wh.override("save_steps", 5),
            wh.override("push_to_hub", False),
            wh.override("report_to", "none"),
        ]
    else:
        output_dir = Path(STAGE1_OUTPUT_DIR_DEFAULT)
        overrides = [
            wh.override("model_name_or_path", model_id),
            wh.override("output_dir", str(output_dir)),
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

    os.chdir("/workspace")
    result = wh.sft(
        wh.config_file(Path(_REMOTE_CONFIG_PATH)),
        nproc=4,
        overrides=overrides,
    )
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"Halo Stage-1 SFT ({mode}) failed with exit code {result.returncode}")

    export_dir = locate_merged_export(output_dir)
    index_path = export_dir / "model.safetensors.index.json"
    tensor_count = len(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]) if index_path.exists() else 0

    uploaded_repo = None
    if mode == "full" and push_model_repo:
        tensor_count = _upload_merged_export_to_hf(export_dir, push_model_repo)
        uploaded_repo = push_model_repo

    volume.commit()
    return {
        "status": "ok",
        "mode": mode,
        "output_dir": str(output_dir),
        "export_dir": str(export_dir),
        "tensor_count": tensor_count,
        "uploaded_repo": uploaded_repo,
    }


@app.local_entrypoint()
def main(
    mode: str = "prep",
    train_sft_jsonl: str = "",
    val_sft_jsonl: str = "",
    audit_test_jsonl: str = "",
    model_id: str = MODEL_ID_DEFAULT,
    dataset_repo: str = SFT_DATASET_REPO_DEFAULT,
    push_model_repo: str = SFT_MODEL_REPO_DEFAULT,
    output_dir: str = STAGE1_OUTPUT_DIR_DEFAULT,
    max_tokens: int = MAX_TOKENS_DEFAULT,
    resume: bool = False,
    overwrite: bool = False,
) -> None:
    """Launch Phase C Stage-1 prep, 5-step smoke test, full 2-epoch SFT, or CPU-only export upload on Modal."""
    if mode == "prep":
        train_path = (
            Path(train_sft_jsonl) if train_sft_jsonl else (Path.home() / "halo_audit_data/step2_sft/train_sft_merged.jsonl")
        )
        val_path = (
            Path(val_sft_jsonl) if val_sft_jsonl else (Path.home() / "halo_audit_data/step2_sft/val_sft_accepted.jsonl")
        )
        test_path = (
            Path(audit_test_jsonl) if audit_test_jsonl else (Path.home() / "halo_audit_data/step1i_rebuilt/audit_test.jsonl")
        )
        for label, p in (("train_sft_jsonl", train_path), ("val_sft_jsonl", val_path), ("audit_test_jsonl", test_path)):
            if not p.exists():
                raise FileNotFoundError(f"{label} does not exist: {p}")

        with volume.batch_upload(force=True) as batch:
            batch.put_file(str(train_path), "sft_raw/train_sft.jsonl")
            batch.put_file(str(val_path), "sft_raw/val_sft.jsonl")
            batch.put_file(str(test_path), "sft_raw/audit_test.jsonl")

        res = prepare_and_verify_sft.remote(model_id=model_id, dataset_repo=dataset_repo, max_tokens=max_tokens)
        print("PREP_VERIFY_RESULT:", json.dumps(res, indent=2))
    elif mode in {"smoke", "full"}:
        res = run_stage1_sft.remote(
            mode=mode,
            model_id=model_id,
            push_model_repo=push_model_repo,
            resume=resume,
            overwrite=overwrite,
        )
        print("STAGE1_SFT_RESULT:", json.dumps(res, indent=2))
    elif mode == "upload":
        res = upload_sft_export.remote(output_dir=output_dir, push_model_repo=push_model_repo)
        print("UPLOAD_EXPORT_RESULT:", json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'prep', 'smoke', 'full', or 'upload'")
