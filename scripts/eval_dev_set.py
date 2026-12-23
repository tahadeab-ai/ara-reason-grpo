"""Evaluate a model or adapter on the 300-problem Held-Out Dev Set (docs/dev_manifest.json)."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from src.data_loader import format_prompt_for_qwen3, load_arabic_gsm8k
from src.evaluation.statistics import mcnemar_test, paired_bootstrap_ci, spearman_length_accuracy
from src.rewards import (
    arabic_letter_ratio,
    count_cjk_chars,
    count_reasoning_stats,
    extract_answer_tag,
    extract_final_number,
    extract_tags,
    find_english_prose_words,
    is_joint_arabic_correct,
    is_truncated,
)

logger = logging.getLogger(__name__)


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


def _load_dev_rows(dev_manifest: str, dataset_name: str, revision: str) -> list[dict[str, str]]:
    splits = load_arabic_gsm8k(dataset_name=dataset_name, revision=revision, seed=42)
    dev_ids = json.loads(Path(dev_manifest).read_text(encoding="utf-8"))["problem_ids"]
    by_id = {r["problem_id"]: r for r in splits["train"]}
    return [by_id[pid] for pid in dev_ids if pid in by_id]


def _run_shard(args: argparse.Namespace) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dev_rows = _load_dev_rows(args.dev_manifest, args.dataset_name, args.dataset_revision)
    shard_rows = [r for i, r in enumerate(dev_rows) if i % args.num_shards == args.shard_id]

    out_path = Path(args.output_dir) / f"{args.run_label}_shard_{args.shard_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["problem_id"])
    remaining = [r for r in shard_rows if r["problem_id"] not in done_ids]
    if not remaining:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    with out_path.open("a", encoding="utf-8") as fh:
        for start in range(0, len(remaining), args.batch_size):
            batch = remaining[start : start + args.batch_size]
            prompts = [format_prompt_for_qwen3(tokenizer, r["question"]) for r in batch]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for row, seq in zip(batch, outputs, strict=True):
                completion = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
                rec = {
                    "problem_id": row["problem_id"],
                    "question": row["question"],
                    "ground_truth": row["ground_truth"],
                    "completion": completion,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    vram_path = Path(args.output_dir) / f"{args.run_label}_vram_shard_{args.shard_id}.json"
    vram_path.write_text(json.dumps(_capture_vram_profile(), indent=2), encoding="utf-8")


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    correct_vec, joint_vec, word_counts, char_counts = [], [], [], []
    strict_fmt = eng_leak = cjk_leak = trunc_count = 0
    purity_sum = purity_n = 0
    by_id: dict[str, int] = {}

    for row in rows:
        comp = str(row["completion"])
        gt = str(row["ground_truth"])
        ans = extract_answer_tag(comp)
        pred = extract_final_number(ans) if ans is not None else None
        gt_val = extract_final_number(gt)
        corr = int(pred is not None and gt_val is not None and abs(pred - gt_val) <= 1e-4)
        joint = int(is_joint_arabic_correct(comp, gt, min_arabic_purity=0.90))
        think_text, _, is_strict = extract_tags(comp)
        correct_vec.append(corr)
        joint_vec.append(joint)
        strict_fmt += int(is_strict)
        trunc_count += int(is_truncated(comp))
        stats_text = think_text
        if stats_text is None and "<think>" in comp:
            stats_text = comp.split("<think>", maxsplit=1)[1].split("</think>", maxsplit=1)[0]
        stats = count_reasoning_stats(stats_text)
        word_counts.append(float(stats["words"]))
        char_counts.append(float(stats["chars"]))
        if think_text is not None:
            purity_sum += arabic_letter_ratio(think_text)
            purity_n += 1
            if find_english_prose_words(think_text):
                eng_leak += 1
            if count_cjk_chars(think_text) > 0:
                cjk_leak += 1
        by_id[row["problem_id"]] = corr

    return {
        "n": n,
        "accuracy": sum(correct_vec) / n,
        "joint_accuracy": sum(joint_vec) / n,
        "format_compliance": strict_fmt / n,
        "arabic_purity": (purity_sum / purity_n) if purity_n else 0.0,
        "english_leakage_rate": eng_leak / n,
        "cjk_leakage_rate": cjk_leak / n,
        "truncation_rate": trunc_count / n,
        "mean_think_words": sum(word_counts) / n,
        "mean_think_chars": sum(char_counts) / n,
        "spearman": spearman_length_accuracy(word_counts, correct_vec),
        "by_id": by_id,
    }


def _merge_and_report(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    out_dir = Path(args.output_dir)
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in sorted(out_dir.glob(f"{args.run_label}_shard_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["problem_id"] not in seen:
                seen.add(rec["problem_id"])
                merged.append(rec)

    merged_path = out_dir / f"{args.run_label}.jsonl"
    with merged_path.open("w", encoding="utf-8") as fh:
        for rec in merged:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = _summarize_rows(merged)
    summary_path = out_dir / f"{args.run_label}_summary.json"
    summary_no_ids = {k: v for k, v in summary.items() if k != "by_id"}
    summary_path.write_text(json.dumps(summary_no_ids, indent=2), encoding="utf-8")

    if args.compare_jsonl and Path(args.compare_jsonl).exists():
        base_rows = [
            json.loads(line)
            for line in Path(args.compare_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        base_sum = _summarize_rows(base_rows)
        common = sorted(set(base_sum["by_id"]) & set(summary["by_id"]))
        y_a = [base_sum["by_id"][pid] for pid in common]
        y_b = [summary["by_id"][pid] for pid in common]
        cmp = {
            "n_paired": len(common),
            "bootstrap": paired_bootstrap_ci(y_a, y_b, n_bootstrap=2000, seed=42),
            "mcnemar": mcnemar_test(y_a, y_b),
        }
        (out_dir / f"{args.run_label}_vs_baseline.json").write_text(
            json.dumps(cmp, indent=2), encoding="utf-8"
        )

    if args.hf_repo:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(merged_path),
            path_in_repo=f"eval_dev/{merged_path.name}",
            repo_id=args.hf_repo,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo=f"eval_dev/{summary_path.name}",
            repo_id=args.hf_repo,
            repo_type="model",
        )
    print(json.dumps(summary_no_ids, indent=2))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate model on 300-problem Held-Out Dev Set")
    parser.add_argument("--base-model", default="unsloth/Qwen3-1.7B")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--dev-manifest", default="docs/dev_manifest.json")
    parser.add_argument("--dataset-name", default="IFM/Arabic-gsm8k_verified")
    parser.add_argument("--dataset-revision", default="7004c5c0783fb16da73e62f5a47cab1c0820fae2")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs/eval_dev")
    parser.add_argument("--compare-jsonl", default=None)
    parser.add_argument("--hf-repo", default="tahadhiab/ara-reason-grpo-checkpoints")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args(argv)
    if args.merge_only:
        _merge_and_report(args)
    else:
        _run_shard(args)


if __name__ == "__main__":
    main()
