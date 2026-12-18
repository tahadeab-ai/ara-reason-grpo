"""Arabic CoT SFT cold-start warmup on Qwen3-1.7B prior to GRPO."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

from src.hf_config import get_hf_revision
from typing import Any

try:
    import unsloth  # noqa: F401
except ImportError:
    pass

from src.callbacks import backup_to_kaggle_dir
from src.data_loader import format_prompt_for_qwen3, load_arabic_gsm8k
from src.rewards import arabic_letter_ratio
from src.train_grpo import filter_supported_kwargs

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Arabic CoT SFT cold-start."""
    parser = argparse.ArgumentParser(description="Arabic CoT SFT cold-start for Qwen3-1.7B")
    parser.add_argument("--model-name", default="unsloth/Qwen3-1.7B")
    parser.add_argument("--dataset-name", default="IFM/Arabic-gsm8k_verified")
    parser.add_argument(
        "--dataset-revision",
        default="7004c5c0783fb16da73e62f5a47cab1c0820fae2",
    )
    parser.add_argument("--eval-manifest-path", default="docs/eval_manifest.json")
    parser.add_argument("--hf-checkpoint-repo", default="tahadhiab/ara-reason-grpo-checkpoints")
    parser.add_argument("--hf-run-prefix", default="runs/sft_coldstart_v1_1")
    parser.add_argument("--output-dir", default="outputs/sft_coldstart_v1_1")
    parser.add_argument("--num-examples", type=int, default=400)
    parser.add_argument("--min-arabic-ratio", type=float, default=0.60)
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=896)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def load_manifest_test_ids(manifest_path: str | Path) -> set[str]:
    """Load test `problem_id` values from `docs/eval_manifest.json` if present."""
    path = Path(manifest_path)
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("problem_ids"), list):
        return {str(pid) for pid in payload["problem_ids"]}
    return set()


def extract_sft_steps(raw_answer: str) -> str:
    """Extract clean reasoning steps from a GSM8K reference solution."""
    text = str(raw_answer).strip()
    if "####" in text:
        text = text.rsplit("####", maxsplit=1)[0].strip()
    return text


def format_sft_target(steps: str, ground_truth: str) -> str:
    """Format target strictly as `<think>\\n{steps}\\n</think>\\n<answer>{num}</answer>`."""
    return f"<think>\n{steps.strip()}\n</think>\n<answer>{str(ground_truth).strip()}</answer>"


def build_sft_examples(
    train_rows: list[dict[str, str]],
    forbidden_test_ids: set[str],
    num_examples: int = 400,
    min_arabic_ratio: float = 0.60,
    min_steps_chars: int = 20,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Filter clean Arabic CoT examples strictly disjoint from `forbidden_test_ids`."""
    candidates: list[dict[str, str]] = []
    for row in train_rows:
        pid = str(row.get("problem_id", ""))
        if pid in forbidden_test_ids:
            continue
        steps = extract_sft_steps(row.get("raw_answer", ""))
        if len(steps) < min_steps_chars:
            continue
        ratio = arabic_letter_ratio(steps)
        if ratio < min_arabic_ratio:
            continue
        gt = str(row.get("ground_truth", "")).strip()
        if not gt:
            continue
        candidates.append(
            {
                "problem_id": pid,
                "question": str(row["question"]).strip(),
                "ground_truth": gt,
                "target": format_sft_target(steps, gt),
            }
        )

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:num_examples]
    logger.info(
        "Filtered %d clean Arabic CoT candidates (>= %.0f%% Arabic); selected %d.",
        len(candidates),
        min_arabic_ratio * 100.0,
        len(selected),
    )
    return selected


def run_sft_coldstart(args: argparse.Namespace) -> Path:
    """Run 2-epoch QLoRA SFT warmup and upload adapter to HF + Kaggle backup."""
    out_dir = Path(args.output_dir)
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    splits = load_arabic_gsm8k(
        dataset_name=args.dataset_name,
        revision=args.dataset_revision,
        seed=args.seed,
    )
    forbidden_ids = load_manifest_test_ids(args.eval_manifest_path) | {
        r["problem_id"] for r in splits["test"]
    }
    examples = build_sft_examples(
        train_rows=splits["train"],
        forbidden_test_ids=forbidden_ids,
        num_examples=args.num_examples,
        min_arabic_ratio=args.min_arabic_ratio,
        seed=args.seed,
    )
    if not examples:
        raise RuntimeError("No clean Arabic CoT examples found for SFT cold-start.")

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        revision=get_hf_revision(getattr(args, "revision", None)),
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        fast_inference=False,
        max_lora_rank=args.lora_rank,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    eos = tokenizer.eos_token or ""
    sft_rows = [
        {"text": format_prompt_for_qwen3(tokenizer, ex["question"]) + ex["target"] + eos}
        for ex in examples
    ]
    train_dataset = Dataset.from_list(sft_rows)

    sft_kwargs = {
        "output_dir": str(out_dir / "checkpoints"),
        "num_train_epochs": args.num_epochs,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "learning_rate": args.learning_rate,
        "optim": "paged_adamw_8bit",
        "fp16": True,
        "bf16": False,
        "logging_steps": 10,
        "save_strategy": "no",
        "max_seq_length": args.max_seq_length,
        "dataset_text_field": "text",
        "seed": args.seed,
        "report_to": "none",
    }
    filtered_sft_kwargs, _ = filter_supported_kwargs(SFTConfig, sft_kwargs)
    sft_config = SFTConfig(**filtered_sft_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_dataset,
        "dataset_text_field": "text",
        "max_seq_length": args.max_seq_length,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
    }
    filtered_trainer_kwargs, _ = filter_supported_kwargs(SFTTrainer, trainer_kwargs)
    trainer = SFTTrainer(**filtered_trainer_kwargs)
    trainer.train()

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    manifest_path = out_dir / "sft_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "model_name": args.model_name,
                "dataset_name": args.dataset_name,
                "dataset_revision": args.dataset_revision,
                "num_examples": len(examples),
                "num_epochs": args.num_epochs,
                "learning_rate": args.learning_rate,
                "lora_rank": args.lora_rank,
                "min_arabic_ratio": args.min_arabic_ratio,
                "seed": args.seed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    backup_to_kaggle_dir(
        run_id="sft_coldstart_v1_1",
        files=[manifest_path],
        checkpoint_dir=adapter_dir,
    )

    if args.hf_checkpoint_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            folder_path=str(adapter_dir),
            path_in_repo=f"{args.hf_run_prefix}/adapter",
            repo_id=args.hf_checkpoint_repo,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo=f"{args.hf_run_prefix}/sft_manifest.json",
            repo_id=args.hf_checkpoint_repo,
            repo_type="model",
        )
        logger.info(
            "Uploaded SFT cold-start adapter to %s/%s/adapter",
            args.hf_checkpoint_repo,
            args.hf_run_prefix,
        )

    return adapter_dir


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    args = parse_args(argv)
    run_sft_coldstart(args)


if __name__ == "__main__":
    main()
