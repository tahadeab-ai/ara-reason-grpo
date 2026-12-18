"""Sharded, resumable evaluation runner and Bootstrap CI summary utilities."""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from pathlib import Path

from src.hf_config import get_hf_revision
from typing import Any

from src.callbacks import backup_to_kaggle_dir
from src.data_loader import format_prompt_for_qwen3, load_arabic_gsm8k
from src.rewards import compute_all_rewards, extract_answer_tag, extract_final_number, extract_tags

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_ENG_RE = re.compile(r"[A-Za-z]{3,}")


def compute_think_leakage(completion: str) -> tuple[bool, bool]:
    """Detect English (`[A-Za-z]{3,}`) and CJK leakage strictly inside `<think>` text."""
    think_text, _, _ = extract_tags(completion)
    if not think_text:
        return False, False
    return bool(_ENG_RE.search(think_text)), bool(_CJK_RE.search(think_text))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for sharded resumable evaluation."""
    parser = argparse.ArgumentParser(description="Resumable sharded evaluation for Arabic GRPO")
    parser.add_argument("--model-path", default=None, help="Local path or HF model ID")
    parser.add_argument("--dataset-name", default=None, help="HF dataset ID")
    parser.add_argument("--dataset-revision", default=None, help="Pinned HF dataset commit")
    parser.add_argument("--output-jsonl", default=None, help="Path to output JSONL file")
    parser.add_argument("--hf-repo", default=None, help="HF Hub repo for partial/final sync")
    parser.add_argument("--hf-path", default=None, help="Path inside HF Hub repo")
    parser.add_argument("--shard-id", type=int, default=0, help="0-based shard index")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards")
    parser.add_argument("--batch-size", type=int, default=8, help="Generation batch size")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max new tokens")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--sync-every", type=int, default=50, help="Upload JSONL every N items")
    parser.add_argument(
        "--merge-inputs",
        nargs="+",
        default=None,
        help="Merge shard JSONL files and summarize without running generation",
    )
    parser.add_argument("--merged-output", default="outputs/eval_merged.jsonl", help="Merged JSONL")
    parser.add_argument(
        "--summary-output",
        default="outputs/eval_summary.json",
        help="Summary JSON path",
    )
    parser.add_argument("--run-id", default="eval_baseline", help="Backup folder name")
    return parser.parse_args(argv)


def load_completed_ids(jsonl_path: str | Path) -> set[str]:
    """Read valid JSON lines from an existing JSONL file and return completed problem_ids."""
    path = Path(jsonl_path)
    if not path.exists():
        return set()

    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            problem_id = record.get("problem_id")
            if isinstance(problem_id, str) and problem_id:
                completed.add(problem_id)
    return completed


def filter_shard_and_pending(
    rows: list[dict[str, Any]],
    shard_id: int,
    num_shards: int,
    completed_ids: set[str],
) -> list[dict[str, Any]]:
    """Select rows belonging to `shard_id` that have not yet been evaluated."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not 0 <= shard_id < num_shards:
        raise ValueError(f"shard_id must be in [0, {num_shards}), got {shard_id}")

    return [
        row
        for idx, row in enumerate(rows)
        if idx % num_shards == shard_id and row["problem_id"] not in completed_ids
    ]


def evaluate_row_record(row: dict[str, Any], completion: str) -> dict[str, Any]:
    """Score a single completion and construct the output JSONL record."""
    think_text, _, is_strict = extract_tags(completion)
    answer_text = extract_answer_tag(completion)
    extracted_answer = extract_final_number(answer_text) if answer_text is not None else None
    rewards = compute_all_rewards(completion, str(row["ground_truth"]))
    has_eng, has_cjk = compute_think_leakage(completion)
    return {
        "problem_id": row["problem_id"],
        "question": row["question"],
        "ground_truth": row["ground_truth"],
        "completion": completion,
        "extracted_answer": extracted_answer,
        "rewards": rewards,
        "correct": bool(rewards["correctness"] >= 2.0),
        "format_valid": bool(is_strict),
        "arabic_score": float(rewards["arabic_consistency"]),
        "think_chars": len(think_text) if think_text is not None else 0,
        "english_leakage": has_eng,
        "cjk_leakage": has_cjk,
    }


def _try_download_hf_jsonl(hf_repo: str, hf_path: str, local_path: Path) -> None:
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(repo_id=hf_repo, filename=hf_path, repo_type="model")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(Path(downloaded).read_bytes())
        logger.info("Downloaded existing partial JSONL from %s/%s", hf_repo, hf_path)
    except Exception as exc:
        logger.info("No remote partial JSONL downloaded (%s/%s): %s", hf_repo, hf_path, exc)


def _upload_hf_jsonl(hf_repo: str, hf_path: str, local_path: Path) -> None:
    if not local_path.exists():
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=hf_path,
            repo_id=hf_repo,
            repo_type="model",
        )
        logger.info("Synced %s to %s/%s", local_path, hf_repo, hf_path)
    except Exception as exc:
        logger.warning("Failed to upload %s to HF Hub: %s", local_path, exc)


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
) -> list[str]:
    import torch

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    generated_ids = outputs[:, prompt_len:]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)


def _is_peft_adapter_dir(model_path: str | Path) -> bool:
    """Return True when `model_path` is a local PEFT adapter directory."""
    return (Path(model_path) / "adapter_config.json").exists()


def _load_model_and_tokenizer(model_path: str, revision: str | None = None) -> tuple[Any, Any]:
    """Load tokenizer and either a base CausalLM or a PEFT LoRA adapter model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rev = get_hf_revision(revision)
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=rev)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if _is_peft_adapter_dir(model_path):
        from peft import AutoPeftModelForCausalLM

        model = AutoPeftModelForCausalLM.from_pretrained(
            model_path,
            revision=rev,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            revision=rev,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    model.eval()
    return model, tokenizer


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """Execute resumable sharded evaluation and return summary metrics."""
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.hf_repo and args.hf_path and not output_path.exists():
        _try_download_hf_jsonl(args.hf_repo, args.hf_path, output_path)

    completed_ids = load_completed_ids(output_path)
    splits = load_arabic_gsm8k(
        args.dataset_name,
        revision=args.dataset_revision,
        seed=args.seed,
    )
    pending_rows = filter_shard_and_pending(
        splits["test"],
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        completed_ids=completed_ids,
    )

    if not pending_rows:
        logger.info("All rows for shard %d/%d already completed.", args.shard_id, args.num_shards)
        return merge_shards_and_summarize([str(output_path)], seed=args.seed)

    model, tokenizer = _load_model_and_tokenizer(args.model_path)

    processed_since_sync = 0
    try:
        with output_path.open("a", encoding="utf-8") as handle:
            for start in range(0, len(pending_rows), args.batch_size):
                batch = pending_rows[start : start + args.batch_size]
                prompts = [format_prompt_for_qwen3(tokenizer, row["question"]) for row in batch]
                completions = _generate_batch(model, tokenizer, prompts, args.max_new_tokens)

                for row, completion in zip(batch, completions, strict=True):
                    record = evaluate_row_record(row, completion)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()

                processed_since_sync += len(batch)
                if args.hf_repo and args.hf_path and processed_since_sync >= args.sync_every:
                    _upload_hf_jsonl(args.hf_repo, args.hf_path, output_path)
                    processed_since_sync = 0
    finally:
        backup_to_kaggle_dir(args.run_id, [output_path])
        if args.hf_repo and args.hf_path:
            _upload_hf_jsonl(args.hf_repo, args.hf_path, output_path)

    return merge_shards_and_summarize([str(output_path)], seed=args.seed)


def merge_shards_and_summarize(
    jsonl_paths: list[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge sharded JSONL files, deduplicate by problem_id, and compute Bootstrap CI."""
    deduped: dict[str, dict[str, Any]] = {}
    for path_str in jsonl_paths:
        path = Path(path_str)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                pid = record.get("problem_id")
                if isinstance(pid, str) and pid:
                    deduped[pid] = record

    records = list(deduped.values())
    total = len(records)
    if total == 0:
        return {
            "total": 0,
            "accuracy": 0.0,
            "format_compliance_rate": 0.0,
            "mean_arabic_score": 0.0,
            "mean_think_chars": 0.0,
            "english_leakage_rate": 0.0,
            "cjk_leakage_rate": 0.0,
            "accuracy_ci_95": [0.0, 0.0],
        }

    correct_vals = [1.0 if r.get("correct") else 0.0 for r in records]
    format_vals = [1.0 if r.get("format_valid") else 0.0 for r in records]
    arabic_vals = [float(r.get("arabic_score", 0.0)) for r in records]
    think_vals = [float(r.get("think_chars", 0)) for r in records]

    eng_cnt = 0
    cjk_cnt = 0
    for r in records:
        if "english_leakage" in r and "cjk_leakage" in r:
            eng_cnt += int(bool(r["english_leakage"]))
            cjk_cnt += int(bool(r["cjk_leakage"]))
        else:
            has_eng, has_cjk = compute_think_leakage(str(r.get("completion", "")))
            eng_cnt += int(has_eng)
            cjk_cnt += int(has_cjk)

    accuracy = sum(correct_vals) / total
    format_rate = sum(format_vals) / total
    mean_arabic = sum(arabic_vals) / total
    mean_think = sum(think_vals) / total

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_bootstrap):
        sample = rng.choices(correct_vals, k=total)
        boot_means.append(sum(sample) / total)
    boot_means.sort()

    low_idx = max(0, int(0.025 * (n_bootstrap - 1)))
    high_idx = min(n_bootstrap - 1, int(0.975 * (n_bootstrap - 1)))
    ci_95 = [boot_means[low_idx], boot_means[high_idx]]

    return {
        "total": total,
        "accuracy": accuracy,
        "format_compliance_rate": format_rate,
        "mean_arabic_score": mean_arabic,
        "mean_think_chars": mean_think,
        "english_leakage_rate": eng_cnt / total,
        "cjk_leakage_rate": cjk_cnt / total,
        "accuracy_ci_95": ci_95,
    }


def merge_and_export(args: argparse.Namespace) -> dict[str, Any]:
    """Merge shard JSONLs into a deduplicated JSONL, compute summary, back up, and upload."""
    deduped: dict[str, dict[str, Any]] = {}
    for path_str in args.merge_inputs:
        path = Path(path_str)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                pid = record.get("problem_id")
                if isinstance(pid, str) and pid:
                    deduped[pid] = record

    merged_path = Path(args.merged_output)
    merged_path.parent.mkdir(parents=True, exist_ok=True)
    with merged_path.open("w", encoding="utf-8") as handle:
        for record in deduped.values():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = merge_shards_and_summarize([str(merged_path)], seed=args.seed)
    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    backup_to_kaggle_dir(args.run_id, [merged_path, summary_path])
    if args.hf_repo:
        prefix = args.hf_path or args.run_id
        _upload_hf_jsonl(args.hf_repo, f"{prefix}/merged.jsonl", merged_path)
        _upload_hf_jsonl(args.hf_repo, f"{prefix}/{summary_path.name}", summary_path)
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    if args.merge_inputs:
        summary = merge_and_export(args)
    else:
        if not args.model_path or not args.dataset_name or not args.output_jsonl:
            raise ValueError(
                "--model-path, --dataset-name, and --output-jsonl are required for evaluation"
            )
        summary = run_evaluation(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
