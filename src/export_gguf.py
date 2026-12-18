"""Export final GRPO model to merged 16-bit, GGUF (Q4_K_M, Q8_0), and public HF repo."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.hf_config import DEFAULT_HF_REVISION, get_hf_revision

SUPPORTED_QUANTS = ("q4_k_m", "q8_0", "f16", "q4_0", "q5_k_m")

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for GGUF export and public HF publishing."""
    parser = argparse.ArgumentParser(description="Export GRPO model to GGUF and publish to HF")
    parser.add_argument(
        "--checkpoint-repo",
        default="tahadhiab/ara-reason-grpo-checkpoints",
        help="Private HF repo holding latest_checkpoint/ and eval_* JSONLs",
    )
    parser.add_argument(
        "--public-repo",
        default="tahadhiab/ara-reason-qwen3-1.7b-grpo",
        help="Public HF repo to create and populate",
    )
    parser.add_argument(
        "--checkpoint-subdir",
        default="latest_checkpoint",
        help="Subdirectory in checkpoint-repo containing the final LoRA adapter",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help=(
            "Working directory for downloaded checkpoint and exported files "
            "(uses a temporary directory if omitted)"
        ),
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_HF_REVISION,
        help="Hugging Face model/checkpoint revision to pin",
    )
    parser.add_argument(
        "--backup-dir",
        default="/kaggle/working/kaggle_backup/export_gguf",
        help="Kaggle backup directory for exported GGUF files",
    )
    parser.add_argument(
        "--quants",
        nargs="+",
        default=["q4_k_m", "q8_0"],
        help="GGUF quantization methods to export",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=1024,
        help="Max sequence length for Unsloth model loading",
    )
    parser.add_argument(
        "--model-card-path",
        default="docs/HF_MODEL_CARD.md",
        help="Path to rendered Model Card README.md",
    )
    parser.add_argument(
        "--eval-manifest-path",
        default="docs/eval_manifest.json",
        help="Path to docs/eval_manifest.json",
    )
    parser.add_argument(
        "--assets-dir",
        default="docs/assets",
        help="Directory containing evaluation PNG charts",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-merge and overwrite existing model.safetensors on public-repo",
    )
    return parser.parse_args(argv)


def validate_export_config(args: argparse.Namespace) -> None:
    """Validate export CLI arguments before starting GPU export."""
    if not args.checkpoint_repo or "/" not in args.checkpoint_repo:
        raise ValueError(f"Invalid --checkpoint-repo: {args.checkpoint_repo!r}")
    if not args.public_repo or "/" not in args.public_repo:
        raise ValueError(f"Invalid --public-repo: {args.public_repo!r}")
    if args.max_seq_length < 256:
        raise ValueError(f"--max-seq-length must be >= 256, got {args.max_seq_length}")
    invalid = [q for q in args.quants if q.lower() not in SUPPORTED_QUANTS]
    if invalid:
        raise ValueError(
            f"Unsupported GGUF quantizations {invalid}; supported: {SUPPORTED_QUANTS}"
        )


def _run(cmd: list[str]) -> None:
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _prepare_llama_cpp(llama_dir: Path) -> tuple[Path, Path]:
    """Clone llama.cpp (if needed) and build llama-quantize without CUDA/CURL."""
    if not (llama_dir / "convert_hf_to_gguf.py").exists():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_dir),
            ]
        )
    build_dir = llama_dir / "build"
    quant_bin = build_dir / "bin" / "llama-quantize"
    if not quant_bin.exists():
        _run(
            [
                "cmake",
                "-B",
                str(build_dir),
                "-S",
                str(llama_dir),
                "-DLLAMA_CURL=OFF",
                "-DGGML_CUDA=OFF",
            ]
        )
        _run(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--target",
                "llama-quantize",
                "-j",
                "4",
            ]
        )
    return llama_dir / "convert_hf_to_gguf.py", quant_bin


def export_and_publish(args: argparse.Namespace) -> dict[str, Any]:
    """Download step-1000 LoRA, export merged + GGUF, back up, and upload to public HF repo."""
    validate_export_config(args)

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    revision = get_hf_revision(getattr(args, "revision", None))
    temp_dir_ctx = (
        tempfile.TemporaryDirectory(prefix="export_gguf_") if args.work_dir is None else None
    )
    work_dir = Path(temp_dir_ctx.name) if temp_dir_ctx is not None else Path(args.work_dir)
    ckpt_root = work_dir / "ckpt"
    merged_dir = work_dir / "merged_16bit"
    gguf_dir = work_dir / "gguf"
    llama_dir = work_dir / "llama.cpp"
    backup_dir = Path(args.backup_dir)
    for d in (work_dir, ckpt_root, merged_dir, gguf_dir):
        d.mkdir(parents=True, exist_ok=True)

    try:

        api = HfApi()
        api.create_repo(repo_id=args.public_repo, repo_type="model", private=False, exist_ok=True)

        existing_files = set(api.list_repo_files(args.public_repo, repo_type="model"))
        if "model.safetensors" in existing_files and not args.force:
            logger.info(
                "Merged weights already on %s; downloading merged_16bit...", args.public_repo
            )
            snapshot_download(
                repo_id=args.public_repo,
                repo_type="model",
                revision=revision,
                local_dir=str(merged_dir),
                ignore_patterns=["*.gguf", "eval_results/*", "docs/*", "adapter/*"],
            )
        else:
            logger.info("Downloading %s/%s...", args.checkpoint_repo, args.checkpoint_subdir)
            snapshot_download(
                repo_id=args.checkpoint_repo,
                repo_type="model",
                revision=revision,
                local_dir=str(ckpt_root),
                allow_patterns=[f"{args.checkpoint_subdir}/*"],
            )
            adapter_dir = ckpt_root / args.checkpoint_subdir
            if not (adapter_dir / "adapter_config.json").exists():
                raise FileNotFoundError(f"adapter_config.json not found in {adapter_dir}")

            # Upload LoRA adapter under adapter/
            adapter_upload_files = [
                "adapter_config.json",
                "adapter_model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "README.md",
            ]
            for fname in adapter_upload_files:
                fpath = adapter_dir / fname
                if fpath.exists():
                    api.upload_file(
                        path_or_fileobj=str(fpath),
                        path_in_repo=f"adapter/{fname}",
                        repo_id=args.public_repo,
                        repo_type="model",
                    )

            import torch

            if torch.cuda.is_available():
                from unsloth import FastLanguageModel

                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name=str(adapter_dir),
                    max_seq_length=args.max_seq_length,
                    dtype=None,
                    load_in_4bit=True,
                )
                logger.info("Saving merged 16-bit weights to %s...", merged_dir)
                model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
            else:
                from peft import PeftModel
                from transformers import AutoModelForCausalLM, AutoTokenizer

                cfg_text = (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
                cfg_data = json.loads(cfg_text)
                base_id = str(cfg_data.get("base_model_name_or_path", "unsloth/Qwen3-1.7B"))
                if base_id.endswith("-unsloth-bnb-4bit"):
                    base_id = base_id[: -len("-unsloth-bnb-4bit")]
                logger.info("CPU merge fallback: loading %s in float16...", base_id)
                tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_id,
                    revision=revision,
                    torch_dtype=torch.float16,
                    low_cpu_mem_usage=True,
                )
                peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
                merged_model = peft_model.merge_and_unload()
                merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(merged_dir))

            api.upload_folder(
                folder_path=str(merged_dir),
                repo_id=args.public_repo,
                repo_type="model",
            )

        convert_script, quant_bin = _prepare_llama_cpp(llama_dir)
        f16_gguf = gguf_dir / "model-f16.gguf"
        if not f16_gguf.exists():
            _run(
                [
                    "python",
                    str(convert_script),
                    str(merged_dir),
                    "--outfile",
                    str(f16_gguf),
                    "--outtype",
                    "f16",
                ]
            )

        exported_ggufs: list[str] = []
        repo_slug = args.public_repo.split("/")[-1]
        for quant in args.quants:
            q_upper = quant.upper()
            target_name = f"{repo_slug}-{q_upper}.gguf"
            out_gguf = gguf_dir / target_name
            if q_upper == "F16":
                shutil.copy2(f16_gguf, out_gguf)
            else:
                _run([str(quant_bin), str(f16_gguf), str(out_gguf), q_upper])

            api.upload_file(
                path_or_fileobj=str(out_gguf),
                path_in_repo=target_name,
                repo_id=args.public_repo,
                repo_type="model",
            )
            exported_ggufs.append(target_name)
            try:
                backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_gguf, backup_dir / target_name)
            except OSError as exc:
                logger.warning("Backup copy failed for %s: %s", target_name, exc)

        # Upload evaluation provenance JSONLs from private checkpoint repo
        for remote_src, remote_dst in (
            ("eval_baseline/merged.jsonl", "eval_results/eval_baseline.jsonl"),
            ("eval_grpo/merged.jsonl", "eval_results/eval_grpo_v1_0.jsonl"),
            ("eval_grpo_v1_1/merged.jsonl", "eval_results/eval_grpo_v1_1.jsonl"),
        ):
            try:
                local_jsonl = hf_hub_download(
                    repo_id=args.checkpoint_repo,
                    filename=remote_src,
                    repo_type="model",
                )
                api.upload_file(
                    path_or_fileobj=local_jsonl,
                    path_in_repo=remote_dst,
                    repo_id=args.public_repo,
                    repo_type="model",
                )
            except Exception as exc:
                logger.warning("Skipping %s -> %s: %s", remote_src, remote_dst, exc)

        # Upload eval_manifest.json, Modelfile, LICENSE, NOTICE, Model Card README.md, & PNG charts
        manifest_path = Path(args.eval_manifest_path)
        if manifest_path.exists():
            for dst in ("eval_results/eval_manifest.json", "docs/eval_manifest.json"):
                api.upload_file(
                    path_or_fileobj=str(manifest_path),
                    path_in_repo=dst,
                    repo_id=args.public_repo,
                    repo_type="model",
                )

        for root_file in ("Modelfile", "LICENSE", "NOTICE"):
            fpath = Path(root_file)
            if fpath.exists():
                api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=root_file,
                    repo_id=args.public_repo,
                    repo_type="model",
                )

        card_path = Path(args.model_card_path)
        if card_path.exists():
            api.upload_file(
                path_or_fileobj=str(card_path),
                path_in_repo="README.md",
                repo_id=args.public_repo,
                repo_type="model",
            )

        assets_dir = Path(args.assets_dir)
        if assets_dir.exists():
            for png in sorted(assets_dir.glob("*.png")):
                api.upload_file(
                    path_or_fileobj=str(png),
                    path_in_repo=f"docs/assets/{png.name}",
                    repo_id=args.public_repo,
                    repo_type="model",
                )

        return {
            "public_repo": args.public_repo,
            "exported_ggufs": exported_ggufs,
        }


    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    result = export_and_publish(args)
    print(result)


if __name__ == "__main__":
    main()
