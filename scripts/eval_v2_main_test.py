"""Evaluate v2 adapters on unseen main_test (N=1,306) and run Maj@8 test-time scaling."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from src.data_loader import format_prompt_for_qwen3, load_arabic_gsm8k
from src.evaluation.statistics import spearman_length_accuracy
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


def _load_test_rows(eval_manifest: str, dataset_name: str, revision: str) -> list[dict[str, str]]:
    splits = load_arabic_gsm8k(dataset_name=dataset_name, revision=revision, seed=42)
    manifest = json.loads(Path(eval_manifest).read_text(encoding="utf-8"))
    test_ids = manifest["problem_ids"]
    by_id = {r["problem_id"]: r for r in splits["test"]}
    return [by_id[pid] for pid in test_ids if pid in by_id]


def _load_model_and_tokenizer(base_model: str, adapter_path: str | None) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(base_model)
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
        base_model,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def _run_greedy_shard(args: argparse.Namespace) -> None:
    import torch

    rows = _load_test_rows(args.eval_manifest, args.dataset_name, args.dataset_revision)
    shard_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_id]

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

    model, tokenizer = _load_model_and_tokenizer(args.base_model, args.adapter_path)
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


def _run_maj8(args: argparse.Namespace) -> None:
    import torch

    rows = _load_test_rows(args.eval_manifest, args.dataset_name, args.dataset_revision)
    step = max(1, len(rows) // args.maj8_n)
    subset = rows[::step][: args.maj8_n]

    out_path = Path(args.output_dir) / "e05_maj8.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["problem_id"])
    remaining = [r for r in subset if r["problem_id"] not in done_ids]
    if not remaining:
        return

    model, tokenizer = _load_model_and_tokenizer(args.base_model, args.adapter_path)
    with out_path.open("a", encoding="utf-8") as fh:
        for row in remaining:
            prompt = format_prompt_for_qwen3(tokenizer, row["question"])
            inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    num_return_sequences=args.maj8_k,
                    pad_token_id=tokenizer.pad_token_id,
                )
            samples = [
                tokenizer.decode(seq[prompt_len:], skip_special_tokens=True) for seq in outputs
            ]
            gt_val = extract_final_number(row["ground_truth"])
            preds: list[float] = []
            joint_preds: list[float] = []
            any_correct = False
            any_joint = False
            for s in samples:
                ans = extract_answer_tag(s)
                pval = extract_final_number(ans) if ans is not None else None
                if pval is not None:
                    preds.append(round(pval, 4))
                    if gt_val is not None and abs(pval - gt_val) <= 1e-4:
                        any_correct = True
                if is_joint_arabic_correct(s, row["ground_truth"]):
                    any_joint = True
                    if pval is not None:
                        joint_preds.append(round(pval, 4))
            maj_correct = False
            if preds and gt_val is not None:
                top_val = Counter(preds).most_common(1)[0][0]
                maj_correct = abs(top_val - gt_val) <= 1e-4
            maj_joint = False
            if joint_preds and gt_val is not None:
                top_j = Counter(joint_preds).most_common(1)[0][0]
                maj_joint = abs(top_j - gt_val) <= 1e-4
            rec = {
                "problem_id": row["problem_id"],
                "ground_truth": row["ground_truth"],
                "pass_at_k": any_correct,
                "joint_pass_at_k": any_joint,
                "maj_at_k": maj_correct,
                "joint_maj_at_k": maj_joint,
                "samples": samples,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    all_rows = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n = len(all_rows)
    summary = {
        "n": n,
        "k": args.maj8_k,
        "pass_at_8": sum(1 for r in all_rows if r["pass_at_k"]) / n if n else 0.0,
        "joint_pass_at_8": sum(1 for r in all_rows if r["joint_pass_at_k"]) / n if n else 0.0,
        "maj_at_8": sum(1 for r in all_rows if r["maj_at_k"]) / n if n else 0.0,
        "joint_maj_at_8": sum(1 for r in all_rows if r["joint_maj_at_k"]) / n if n else 0.0,
    }
    (Path(args.output_dir) / "e05_maj8_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    correct = []
    joint = 0
    strict_fmt = 0
    arabic_purities: list[float] = []
    eng_leak = 0
    cjk_leak = 0
    trunc = 0
    words_list: list[int] = []
    chars_list: list[int] = []
    for r in records:
        comp = str(r["completion"])
        gt = str(r["ground_truth"])
        think_text, ans_text, is_strict = extract_tags(comp)
        if is_strict:
            strict_fmt += 1
        pred_val = extract_final_number(ans_text) if ans_text is not None else None
        gt_val = extract_final_number(gt)
        is_c = (
            1
            if (pred_val is not None and gt_val is not None and abs(pred_val - gt_val) <= 1e-4)
            else 0
        )
        correct.append(is_c)
        if is_joint_arabic_correct(comp, gt):
            joint += 1
        if think_text:
            arabic_purities.append(arabic_letter_ratio(think_text))
            if find_english_prose_words(think_text):
                eng_leak += 1
            if count_cjk_chars(think_text) > 0:
                cjk_leak += 1
            stats = count_reasoning_stats(think_text)
            words_list.append(stats["words"])
            chars_list.append(stats["chars"])
        else:
            words_list.append(0)
            chars_list.append(0)
        if is_truncated(comp):
            trunc += 1

    return {
        "n": n,
        "accuracy": sum(correct) / n if n else 0.0,
        "joint_accuracy": joint / n if n else 0.0,
        "format_compliance": strict_fmt / n if n else 0.0,
        "arabic_purity": sum(arabic_purities) / len(arabic_purities) if arabic_purities else 0.0,
        "english_leakage_rate": eng_leak / n if n else 0.0,
        "cjk_leakage_rate": cjk_leak / n if n else 0.0,
        "truncation_rate": trunc / n if n else 0.0,
        "mean_think_words": sum(words_list) / n if n else 0.0,
        "mean_think_chars": sum(chars_list) / n if n else 0.0,
        "spearman": spearman_length_accuracy(words_list, correct) if n else None,
    }


def _merge_shards(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    merged: dict[str, dict[str, Any]] = {}
    for p in sorted(out_dir.glob(f"{args.run_label}_shard_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                merged[rec["problem_id"]] = rec
    records = list(merged.values())
    merged_path = out_dir / f"{args.run_label}_merged.jsonl"
    merged_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    summary = _summarize_records(records)
    (out_dir / f"{args.run_label}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate v2 adapters on main_test (N=1,306)")
    parser.add_argument("--mode", choices=("greedy", "merge", "maj8"), default="greedy")
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--base-model", default="unsloth/Qwen3-1.7B")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--eval-manifest", default="docs/eval_manifest.json")
    parser.add_argument("--dataset-name", default="IFM/Arabic-gsm8k_verified")
    parser.add_argument("--dataset-revision", default="7004c5c0783fb16da73e62f5a47cab1c0820fae2")
    parser.add_argument("--output-dir", default="outputs/eval_v2_test")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--maj8-n", type=int, default=200)
    parser.add_argument("--maj8-k", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    args = parse_args()
    if args.mode == "greedy":
        _run_greedy_shard(args)
    elif args.mode == "merge":
        _merge_shards(args)
    elif args.mode == "maj8":
        _run_maj8(args)


if __name__ == "__main__":
    main()
