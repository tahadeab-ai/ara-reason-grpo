"""Phase M3: Mixed/long-CoT Arabic SFT (E03) with assistant-only loss masking."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.callbacks import WallClockGuard, backup_to_kaggle_dir, capture_env_snapshot
from src.data_loader import ARABIC_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def mask_prompt_labels(input_ids: list[int], prompt_len: int) -> list[int]:
    """Return label IDs with system/user prompt tokens masked to -100."""
    if prompt_len < 0:
        raise ValueError(f"prompt_len must be >= 0, got {prompt_len}")
    if prompt_len >= len(input_ids):
        return [-100] * len(input_ids)
    return [-100] * prompt_len + list(input_ids[prompt_len:])


def _capture_vram_profile() -> dict[str, Any]:
    profile: dict[str, Any] = {}
    try:
        import torch

        if torch.cuda.is_available():
            profile = {
                "cuda_allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 2),
                "cuda_reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 2),
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6, 2),
            }
    except Exception:
        pass
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        profile["nvidia_smi"] = (proc.stdout or proc.stderr or "").strip()
    except Exception:
        profile["nvidia_smi"] = "unavailable"
    return profile


def _format_prompt_and_target(
    tokenizer: Any,
    question: str,
    completion: str,
) -> tuple[str, str]:
    messages = [
        {"role": "system", "content": ARABIC_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    stripped = prompt.rstrip()
    if stripped.endswith("<think>"):
        prompt = stripped[: -len("<think>")]
    eos = tokenizer.eos_token or ""
    target = completion.strip() + eos
    return prompt, target


def run_sft_v2(config_path: str | Path, dataset_parquet: str | None = None) -> None:
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = cfg["run_id"]
    ckpt_repo = cfg["dataset_repo"]

    env_path = capture_env_snapshot(str(out_dir / "env_snapshot.txt"))

    if dataset_parquet is None:
        dataset_parquet = hf_hub_download(
            repo_id=ckpt_repo,
            filename=cfg["dataset_filename"],
            repo_type="model",
        )
    raw_ds = load_dataset("parquet", data_files=dataset_parquet, split="train")
    logger.info("Loaded %d SFT v2 examples from %s", len(raw_ds), dataset_parquet)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_len = int(cfg["max_seq_length"])

    def _tokenize(example: dict[str, Any]) -> dict[str, Any]:
        prompt, target = _format_prompt_and_target(
            tokenizer,
            str(example["question"]),
            str(example["completion"]),
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + target_ids)[:max_len]
        labels = mask_prompt_labels(input_ids, len(prompt_ids))
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    tok_ds = raw_ds.map(_tokenize, remove_columns=raw_ds.column_names)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=int(cfg["lora_rank"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg.get("lora_dropout", 0.0)),
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def _collate(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_b = max(len(f["input_ids"]) for f in features)
        pad_id = tokenizer.pad_token_id
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_len = max_b - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [pad_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    eff_batch = int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"])
    total_steps = max(1, (len(tok_ds) // eff_batch) * int(cfg["num_train_epochs"]))
    warmup_steps = max(1, int(total_steps * float(cfg.get("warmup_ratio", 0.05))))

    train_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=float(cfg["num_train_epochs"]),
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        learning_rate=float(cfg["learning_rate"]),
        warmup_steps=warmup_steps,
        lr_scheduler_type=str(cfg.get("lr_scheduler_type", "cosine")),
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        fp16=bool(cfg.get("fp16", True)),
        bf16=bool(cfg.get("bf16", False)),
        optim=str(cfg.get("optim", "paged_adamw_8bit")),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 50)),
        save_total_limit=2,
        report_to=[],
        seed=int(cfg.get("seed", 42)),
    )

    guard = WallClockGuard(
        max_wall_clock_minutes=float(cfg.get("max_wall_clock_minutes", 90)),
        save_interval_minutes=float(cfg.get("save_interval_minutes", 15)),
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tok_ds,
        data_collator=_collate,
        callbacks=[guard],
    )

    existing_ckpts = sorted(out_dir.glob("checkpoint-*"))
    resume_from = str(existing_ckpts[-1]) if existing_ckpts else None
    train_result = trainer.train(resume_from_checkpoint=resume_from)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    manifest = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "num_examples": len(tok_ds),
        "global_step": int(trainer.state.global_step),
        "train_metrics": train_result.metrics,
        "stop_reason": guard.stop_reason or "completed",
        "vram_profile": _capture_vram_profile(),
    }
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    backup_to_kaggle_dir(run_id, [manifest_path, env_path], checkpoint_dir=adapter_dir)

    api = HfApi()
    api.upload_folder(
        folder_path=str(adapter_dir),
        path_in_repo=f"runs/{run_id}/adapter",
        repo_id=ckpt_repo,
        repo_type="model",
    )
    for fp in (manifest_path, env_path):
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=f"runs/{run_id}/{fp.name}",
            repo_id=ckpt_repo,
            repo_type="model",
        )
    logger.info("SFT v2 (%s) uploaded to %s/runs/%s/", run_id, ckpt_repo, run_id)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase M3 SFT v2 (E03)")
    parser.add_argument("--config", default="configs/sft/sft_v2_t4.yaml")
    parser.add_argument("--dataset-parquet", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    args = parse_args(argv)
    run_sft_v2(args.config, dataset_parquet=args.dataset_parquet)


if __name__ == "__main__":
    main()
