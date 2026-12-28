"""Phase M2: Verified mixed/long-CoT Arabic math dataset builder for Kaggle T4x2."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data_loader import (
    compute_problem_hash,
    load_arabic_gsm8k,
    verify_three_way_disjointness,
)
from src.rewards import (
    arabic_letter_ratio,
    count_cjk_chars,
    count_reasoning_stats,
    extract_final_number,
    extract_tags,
    find_english_prose_words,
    is_truncated,
    normalize_arabic_digits,
    repetition_penalty_reward,
)

logger = logging.getLogger(__name__)

QRT_ARABIC_SYSTEM_PROMPT = (
    "أنت معلم رياضيات خبير تتحدث العربية الفصحى الواضحة.\n"
    "حل المسألة التالية داخل الوسمين <think>...</think> باتباع هذه الخطوات:\n"
    "1. ابدأ بإعادة صياغة معطيات المسألة والمطلوب باختصار بعبارة مثل: لنفهم المسألة أولاً...\n"
    "2. اعرض خطوات الحل الحسابي كاملة وواضحة خطوة بخطوة باللغة العربية فقط مع استخدام الرموز "
    "والمعادلات الرياضية (مثل = و + و - و × و ÷).\n"
    "3. يُمنع استخدام أي كلمات إنجليزية أو حروف صينية أو يابانية داخل الشرح.\n"
    "4. أغلق الوسم </think> ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer>."
)

_ARITHMETIC_EQ_RE = re.compile(r"\d\s*[^=\n]{0,20}=\s*[-+]?\d")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _token_set(text: str) -> set[str]:
    return set(_WORD_RE.findall(normalize_arabic_digits(text).lower()))


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def has_arithmetic_step(think_text: str) -> bool:
    """Return True if `<think>` contains at least one explicit equation with digits."""
    normalized = normalize_arabic_digits(think_text)
    if _ARITHMETIC_EQ_RE.search(normalized) is not None:
        return True
    # Also accept equations like "2 + 3 = 5" where digits precede and follow '='
    for line in normalized.splitlines():
        if "=" in line:
            lhs, rhs = line.split("=", maxsplit=1)
            if re.search(r"\d", lhs) and re.search(r"\d", rhs):
                return True
    return False


def verify_teacher_trace(
    completion: str,
    ground_truth: str,
    min_arabic_purity: float = 0.95,
) -> tuple[bool, str]:
    """Verify a teacher completion against all M2 quality gates.

    Returns `(passed, reason)` where `reason == "ok"` when all checks pass.
    """
    if not isinstance(completion, str) or is_truncated(completion):
        return False, "truncated_or_missing_tags"

    think_text, answer_text, is_strict = extract_tags(completion)
    if not is_strict or not think_text or not answer_text:
        return False, "invalid_strict_format"

    pred_val = extract_final_number(answer_text)
    gt_val = extract_final_number(str(ground_truth))
    if pred_val is None or gt_val is None or abs(pred_val - gt_val) > 1e-4:
        return False, "incorrect_answer"

    if find_english_prose_words(think_text):
        return False, "english_prose_leakage"

    if count_cjk_chars(think_text) > 0:
        return False, "cjk_leakage"

    if arabic_letter_ratio(think_text) < min_arabic_purity:
        return False, "low_arabic_purity"

    if not has_arithmetic_step(think_text):
        return False, "missing_arithmetic_step"

    if repetition_penalty_reward([completion])[0] < 0.0:
        return False, "repetition_loop"

    return True, "ok"


def deduplicate_examples(
    examples: list[dict[str, Any]],
    jaccard_threshold: float = 0.85,
) -> tuple[list[dict[str, Any]], int]:
    """Remove exact SHA-256, normalized-text, and near-duplicate Jaccard question matches."""
    kept: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    seen_token_sets: list[set[str]] = []
    removed = 0

    for row in examples:
        q = str(row["question"])
        norm_q = _normalize_text(q)
        pid = str(row.get("problem_id") or compute_problem_hash(q))
        if pid in seen_ids or norm_q in seen_texts:
            removed += 1
            continue

        toks = _token_set(norm_q)
        if any(_jaccard_similarity(toks, prev) >= jaccard_threshold for prev in seen_token_sets):
            removed += 1
            continue

        seen_ids.add(pid)
        seen_texts.add(norm_q)
        seen_token_sets.append(toks)
        kept.append(row)

    return kept, removed


def classify_cot_bucket(words: int) -> str:
    """Bucket a `<think>` trace into Short / Medium / Long CoT."""
    if words < 60:
        return "short"
    if words < 150:
        return "medium"
    return "long"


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


def _load_train_v2(
    dataset_name: str,
    revision: str,
    dev_manifest_path: str | Path,
    eval_manifest_path: str | Path,
) -> list[dict[str, str]]:
    splits = load_arabic_gsm8k(dataset_name=dataset_name, revision=revision, seed=42)
    train_rows = splits["train"]
    test_rows = splits["test"]

    dev_ids = set(json.loads(Path(dev_manifest_path).read_text(encoding="utf-8"))["problem_ids"])
    eval_ids = set(json.loads(Path(eval_manifest_path).read_text(encoding="utf-8"))["problem_ids"])

    dev_rows = [r for r in train_rows if r["problem_id"] in dev_ids]
    train_v2_rows = [r for r in train_rows if r["problem_id"] not in dev_ids]

    test_ids = {r["problem_id"] for r in test_rows}
    if not test_ids.issubset(eval_ids):
        raise ValueError("eval_manifest.json does not cover main_test.")

    verify_three_way_disjointness(train_v2_rows, dev_rows, test_rows)
    return train_v2_rows


def _upload_shard_progress(
    hf_repo: str | None,
    shard_id: int,
    out_path: Path,
    progress_path: Path,
    done_count: int,
    total_count: int,
    start_time: float,
) -> None:
    import time

    elapsed_min = max(1e-6, (time.monotonic() - start_time) / 60.0)
    rate = done_count / elapsed_min
    remaining = max(0, total_count - done_count)
    eta_min = remaining / rate if rate > 0 else 0.0
    payload = {
        "shard_id": shard_id,
        "done": done_count,
        "total": total_count,
        "pct": round(100.0 * done_count / max(1, total_count), 2),
        "elapsed_min": round(elapsed_min, 2),
        "rate_ex_per_min": round(rate, 2),
        "eta_min": round(eta_min, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    progress_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(
        "Shard %d progress: %d/%d (%.1f%%) | %.2f ex/min | ETA %.1f min",
        shard_id,
        done_count,
        total_count,
        payload["pct"],
        rate,
        eta_min,
    )
    if not hf_repo:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(progress_path),
            path_in_repo=f"dataset_v2/{progress_path.name}",
            repo_id=hf_repo,
            repo_type="model",
        )
        if out_path.exists():
            api.upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=f"dataset_v2/{out_path.name}",
                repo_id=hf_repo,
                repo_type="model",
            )
    except Exception as exc:
        logger.warning("Shard %d HF progress upload skipped: %s", shard_id, exc)


def _generate_shard(args: argparse.Namespace) -> None:
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    train_v2 = _load_train_v2(
        args.dataset_name,
        args.dataset_revision,
        args.dev_manifest,
        args.eval_manifest,
    )
    rng = random.Random(args.seed)
    indices = list(range(len(train_v2)))
    rng.shuffle(indices)
    selected = [train_v2[i] for i in indices[: args.num_problems]]
    shard_rows = [r for i, r in enumerate(selected) if i % args.num_shards == args.shard_id]

    out_path = Path(args.output_dir) / f"raw_shard_{args.shard_id}.jsonl"
    progress_path = Path(args.output_dir) / f"progress_shard_{args.shard_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Attempt to resume from HF if local shard file is missing
    if not out_path.exists() and args.hf_repo:
        try:
            from huggingface_hub import hf_hub_download

            cached = hf_hub_download(
                repo_id=args.hf_repo,
                filename=f"dataset_v2/{out_path.name}",
                repo_type="model",
            )
            shutil.copy2(cached, out_path)
            logger.info("Resumed shard %d from HF %s", args.shard_id, out_path.name)
        except Exception:
            pass

    done_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["problem_id"])

    remaining = [r for r in shard_rows if r["problem_id"] not in done_ids]
    # Sort by question length to minimize wasted left-padding inside each batch
    remaining.sort(key=lambda r: len(r["question"]))
    logger.info(
        "Shard %d/%d: total=%d, already_done=%d, remaining=%d",
        args.shard_id,
        args.num_shards,
        len(shard_rows),
        len(done_ids),
        len(remaining),
    )

    if not remaining:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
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
        args.teacher_model,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map={"": 0},
    )
    model.eval()

    batch_size = args.batch_size
    start_time = time.monotonic()
    generated_this_run = 0
    _upload_shard_progress(
        args.hf_repo,
        args.shard_id,
        out_path,
        progress_path,
        len(done_ids),
        len(shard_rows),
        start_time,
    )
    with out_path.open("a", encoding="utf-8") as fh:
        for batch_idx, start in enumerate(range(0, len(remaining), batch_size), start=1):
            batch = remaining[start : start + batch_size]
            prompts: list[str] = []
            for row in batch:
                messages = [
                    {"role": "system", "content": QRT_ARABIC_SYSTEM_PROMPT},
                    {"role": "user", "content": row["question"]},
                ]
                try:
                    p = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                except TypeError:
                    p = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                stripped = p.rstrip()
                if stripped.endswith("<think>"):
                    p = stripped[: -len("<think>")]
                prompts.append(p)

            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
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
            generated_this_run += len(batch)

            if batch_idx == 1 or batch_idx % 5 == 0 or start + batch_size >= len(remaining):
                _upload_shard_progress(
                    args.hf_repo,
                    args.shard_id,
                    out_path,
                    progress_path,
                    len(done_ids) + generated_this_run,
                    len(shard_rows),
                    start_time,
                )

    vram_path = Path(args.output_dir) / f"vram_shard_{args.shard_id}.json"
    vram_path.write_text(json.dumps(_capture_vram_profile(), indent=2), encoding="utf-8")


def clean_teacher_completion(completion: str) -> str:
    """Extract Arabic step-by-step reasoning after Qwen3's internal `</think>` block.

    When `enable_thinking=True` is passed to Qwen3-8B, the teacher emits an English
    internal scratchpad inside `<think>...</think>` followed by the clean Arabic
    solution and `<answer>...</answer>`. This helper extracts only the Arabic
    reasoning and final answer and re-wraps them in strict `<think>...</think><answer>...</answer>`.
    """
    if not isinstance(completion, str) or "</think>" not in completion:
        return completion
    after = completion.rsplit("</think>", maxsplit=1)[1]
    if "<answer>" not in after or "</answer>" not in after:
        return completion
    ans_part = after.split("<answer>", maxsplit=1)[1].split("</answer>", maxsplit=1)[0].strip()
    ara_think = after.split("<answer>", maxsplit=1)[0].strip()
    ara_think = re.sub(r"</?think>", "", ara_think).strip()
    return f"<think>\n{ara_think}\n</think>\n<answer>{ans_part}</answer>"


def _merge_and_verify(args: argparse.Namespace) -> None:
    from datasets import Dataset

    out_dir = Path(args.output_dir)
    raw_files = sorted(out_dir.glob("raw_shard_*.jsonl"))
    if not raw_files:
        raise FileNotFoundError(f"No raw_shard_*.jsonl files found in {out_dir}")

    raw_rows: list[dict[str, Any]] = []
    for path in raw_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_rows.append(json.loads(line))

    reason_counts: Counter[str] = Counter()
    verified: list[dict[str, Any]] = []
    for row in raw_rows:
        cleaned = clean_teacher_completion(row["completion"])
        ok, reason = verify_teacher_trace(
            cleaned,
            row["ground_truth"],
            min_arabic_purity=0.95,
        )
        reason_counts[reason] += 1
        if not ok:
            continue
        think_text, answer_text, _ = extract_tags(cleaned)
        stats = count_reasoning_stats(think_text)
        verified.append(
            {
                "problem_id": row["problem_id"],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "completion": cleaned,
                "think_text": think_text,
                "answer_text": answer_text,
                "arabic_purity": round(arabic_letter_ratio(think_text), 4),
                "think_chars": stats["chars"],
                "think_words": stats["words"],
                "think_steps": stats["steps"],
                "cot_bucket": classify_cot_bucket(stats["words"]),
            }
        )

    deduped, dedup_removed = deduplicate_examples(verified, jaccard_threshold=0.85)
    bucket_counts = Counter(r["cot_bucket"] for r in deduped)

    parquet_path = out_dir / "arabic_math_cot_v2.parquet"
    Dataset.from_list(deduped).to_parquet(str(parquet_path))
    sha256_hash = hashlib.sha256(parquet_path.read_bytes()).hexdigest()

    vram_shards = {}
    for vp in sorted(out_dir.glob("vram_shard_*.json")):
        vram_shards[vp.stem] = json.loads(vp.read_text(encoding="utf-8"))

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "teacher_model": args.teacher_model,
        "dataset_name": args.dataset_name,
        "dataset_revision": args.dataset_revision,
        "raw_generated": len(raw_rows),
        "verified_before_dedup": len(verified),
        "dedup_removed": dedup_removed,
        "final_count": len(deduped),
        "acceptance_rate": round(len(deduped) / max(1, len(raw_rows)), 4),
        "filter_counts": dict(reason_counts),
        "cot_buckets": dict(bucket_counts),
        "mean_think_words": round(
            sum(r["think_words"] for r in deduped) / max(1, len(deduped)), 2
        ),
        "mean_think_chars": round(
            sum(r["think_chars"] for r in deduped) / max(1, len(deduped)), 2
        ),
        "mean_think_steps": round(
            sum(r["think_steps"] for r in deduped) / max(1, len(deduped)), 2
        ),
        "parquet_sha256": sha256_hash,
        "vram_profile": vram_shards or _capture_vram_profile(),
    }
    manifest_path = out_dir / "dataset_v2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    backup_dir = Path("/kaggle/working/kaggle_backup/dataset_v2")
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parquet_path, backup_dir / parquet_path.name)
        shutil.copy2(manifest_path, backup_dir / manifest_path.name)
    except OSError:
        pass

    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            folder_path=str(out_dir),
            path_in_repo="dataset_v2",
            repo_id=args.hf_repo,
            repo_type="model",
            allow_patterns=["arabic_math_cot_v2.parquet", "dataset_v2_manifest.json"],
        )
        logger.info("Uploaded dataset_v2/ to %s", args.hf_repo)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build verified mixed/long-CoT Arabic Dataset v2")
    parser.add_argument("--dataset-name", default="IFM/Arabic-gsm8k_verified")
    parser.add_argument("--dataset-revision", default="7004c5c0783fb16da73e62f5a47cab1c0820fae2")
    parser.add_argument("--dev-manifest", default="docs/dev_manifest.json")
    parser.add_argument("--eval-manifest", default="docs/eval_manifest.json")
    parser.add_argument("--teacher-model", default="unsloth/Qwen3-8B-unsloth-bnb-4bit")
    parser.add_argument("--num-problems", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs/dataset_v2")
    parser.add_argument("--hf-repo", default="tahadhiab/ara-reason-grpo-checkpoints")
    parser.add_argument("--merge-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    args = parse_args(argv)
    if args.merge_only:
        _merge_and_verify(args)
    else:
        _generate_shard(args)


if __name__ == "__main__":
    main()
