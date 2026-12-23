"""Dataset loading, leakage checking, and Qwen3 prompt formatting."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

from src.rewards import extract_final_number, normalize_arabic_digits

logger = logging.getLogger(__name__)

ARABIC_SYSTEM_PROMPT = (
    "أنت مساعد ذكي متخصص في حل المسائل الرياضية. "
    "فكّر خطوة بخطوة باللغة العربية الفصحى الواضحة داخل الوسمين <think>...</think>، "
    "ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer> دون أي نص إضافي بعدهما."
)

_QUESTION_CANDIDATES = ("question", "problem", "prompt", "text")
_ANSWER_CANDIDATES = ("answer", "solution", "ground_truth", "target")


def compute_problem_hash(question: str) -> str:
    """Return the first 16 hex chars of SHA-256 over whitespace-normalized text."""
    normalized = " ".join(question.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _detect_column(columns: list[str], candidates: tuple[str, ...], kind: str) -> str:
    for col in candidates:
        if col in columns:
            return col
    raise KeyError(f"Could not detect {kind} column in dataset columns: {columns}")


def _extract_ground_truth_str(raw_answer: Any) -> str:
    text = str(raw_answer).strip()
    if "####" in text:
        text = text.rsplit("####", maxsplit=1)[-1].strip()
    value = extract_final_number(text)
    if value is None:
        return normalize_arabic_digits(text)
    if value.is_integer():
        return str(int(value))
    return str(value)


def _normalize_split(split_data: Any) -> list[dict[str, str]]:
    if hasattr(split_data, "column_names"):
        columns = list(split_data.column_names)
    else:
        rows_preview = list(split_data)
        if not rows_preview:
            return []
        columns = list(rows_preview[0].keys())
        split_data = rows_preview

    q_col = _detect_column(columns, _QUESTION_CANDIDATES, "question")
    a_col = _detect_column(columns, _ANSWER_CANDIDATES, "answer")

    normalized_rows: list[dict[str, str]] = []
    for row in split_data:
        question = str(row[q_col]).strip()
        ground_truth = _extract_ground_truth_str(row[a_col])
        normalized_rows.append(
            {
                "problem_id": compute_problem_hash(question),
                "question": question,
                "ground_truth": ground_truth,
                "raw_answer": str(row[a_col]),
            }
        )
    return normalized_rows


def load_arabic_gsm8k(
    dataset_name: str,
    revision: str | None = None,
    max_train_samples: int | None = None,
    seed: int = 42,
) -> dict[str, list[dict[str, str]]]:
    """Load Arabic GSM8K splits, verify zero train/test leakage, and select 5 sample problems."""
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, revision=revision)
    train_key = next((k for k in ("train", "main_train") if k in dataset), None)
    test_key = next((k for k in ("test", "main_test") if k in dataset), None)
    if train_key is None or test_key is None:
        raise ValueError(
            f"Expected 'train'/'test' (or 'main_train'/'main_test') splits in {dataset_name}, "
            f"got {list(dataset.keys())}"
        )

    train_rows = _normalize_split(dataset[train_key])
    test_rows = _normalize_split(dataset[test_key])

    train_ids = {row["problem_id"] for row in train_rows}
    test_ids = {row["problem_id"] for row in test_rows}
    overlap = train_ids & test_ids
    if not train_ids.isdisjoint(test_ids):
        raise ValueError(
            f"Train/test leakage detected: {len(overlap)} overlapping problem_id(s)."
        )

    if max_train_samples is not None and max_train_samples < len(train_rows):
        rng = random.Random(seed)
        indices = list(range(len(train_rows)))
        rng.shuffle(indices)
        train_rows = [train_rows[i] for i in indices[:max_train_samples]]

    sample_problems = sorted(test_rows, key=lambda r: r["problem_id"])[:5]
    logger.info(
        "Loaded %s (rev=%s): %d train, %d test, %d sample problems.",
        dataset_name,
        revision,
        len(train_rows),
        len(test_rows),
        len(sample_problems),
    )
    return {
        "train": train_rows,
        "test": test_rows,
        "sample_problems": sample_problems,
    }


def format_prompt_for_qwen3(tokenizer: Any, question: str) -> str:
    """Format a math question using Qwen3 chat template with thinking mode enabled."""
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

    # Guard against templates that pre-open <think> at the end of the generation prompt,
    # which would cause the completion to omit <think> or emit a duplicate <think>.
    stripped = prompt.rstrip()
    if stripped.endswith("<think>"):
        prompt = stripped[: -len("<think>")]
    return prompt


def save_eval_manifest(
    test_rows: list[dict[str, Any]],
    output_path: str,
    dataset_name: str,
    revision: str | None,
) -> Path:
    """Save an evaluation manifest JSON with ordered problem_id hashes."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_name": dataset_name,
        "revision": revision,
        "count": len(test_rows),
        "problem_ids": [row["problem_id"] for row in test_rows],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def verify_three_way_disjointness(
    train_rows: list[dict[str, str]],
    dev_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
) -> None:
    """Verify pairwise disjointness across train_v2, dev, and test by hash and normalized text."""
    splits = {
        "train_v2": train_rows,
        "dev": dev_rows,
        "test": test_rows,
    }
    id_sets = {name: {row["problem_id"] for row in rows} for name, rows in splits.items()}
    text_sets = {
        name: {_normalize_text(row["question"]) for row in rows} for name, rows in splits.items()
    }
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            id_overlap = id_sets[a] & id_sets[b]
            if id_overlap:
                raise ValueError(
                    f"SHA-256 problem_id overlap between {a} and {b}: {len(id_overlap)} item(s)."
                )
            text_overlap = text_sets[a] & text_sets[b]
            if text_overlap:
                raise ValueError(
                    f"Normalized text overlap between {a} and {b}: {len(text_overlap)} item(s)."
                )


def split_train_dev(
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]] | None = None,
    dev_size: int = 300,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministically carve out `dev_size` rows from `train_rows` and verify disjointness."""
    if dev_size <= 0 or dev_size >= len(train_rows):
        raise ValueError(
            f"dev_size must be between 1 and {len(train_rows) - 1}, got {dev_size}."
        )
    indices = list(range(len(train_rows)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    dev_idx = set(indices[:dev_size])
    dev_rows = [train_rows[i] for i in indices[:dev_size]]
    train_v2_rows = [row for i, row in enumerate(train_rows) if i not in dev_idx]

    if test_rows is not None:
        verify_three_way_disjointness(train_v2_rows, dev_rows, test_rows)
    return train_v2_rows, dev_rows


def save_dev_manifest(
    dev_rows: list[dict[str, Any]],
    output_path: str | Path,
    dataset_name: str,
    revision: str | None,
    seed: int = 42,
    train_v2_count: int | None = None,
    test_count: int | None = None,
) -> Path:
    """Save the held-out development set manifest JSON with ordered problem_id hashes."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "dataset_name": dataset_name,
        "revision": revision,
        "seed": seed,
        "count": len(dev_rows),
        "train_v2_count": train_v2_count,
        "test_count": test_count,
        "problem_ids": [row["problem_id"] for row in dev_rows],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def archive_dataset_snapshot(
    dataset_name: str,
    revision: str | None,
    output_dir: str | Path,
    hf_repo: str | None = None,
    seed: int = 42,
) -> dict[str, Path]:
    """Save pinned train/test/5-sample Parquet splits + eval_manifest.json and upload to HF."""
    from datasets import Dataset

    splits = load_arabic_gsm8k(dataset_name=dataset_name, revision=revision, seed=seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_pq = out_path / "train.parquet"
    test_pq = out_path / "test.parquet"
    sample_pq = out_path / "sample_problems.parquet"
    manifest_json = out_path / "eval_manifest.json"

    Dataset.from_list(splits["train"]).to_parquet(str(train_pq))
    Dataset.from_list(splits["test"]).to_parquet(str(test_pq))
    Dataset.from_list(splits["sample_problems"]).to_parquet(str(sample_pq))
    save_eval_manifest(splits["test"], str(manifest_json), dataset_name, revision)

    if hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            folder_path=str(out_path),
            path_in_repo="dataset_snapshot",
            repo_id=hf_repo,
            repo_type="model",
        )
        logger.info("Archived dataset_snapshot/ to %s", hf_repo)

    return {
        "train": train_pq,
        "test": test_pq,
        "sample_problems": sample_pq,
        "eval_manifest": manifest_json,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for one-time dataset snapshot archival."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Arabic GSM8K data loader and snapshot archiver")
    parser.add_argument("--archive-snapshot", action="store_true", help="Archive pinned splits")
    parser.add_argument("--dataset-name", required=True, help="HF dataset ID")
    parser.add_argument("--revision", default=None, help="Pinned HF dataset commit SHA")
    parser.add_argument("--output-dir", default="outputs/dataset_snapshot", help="Local output dir")
    parser.add_argument("--hf-repo", default=None, help="HF model repo for dataset_snapshot/")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argv)

    if args.archive_snapshot:
        archive_dataset_snapshot(
            dataset_name=args.dataset_name,
            revision=args.revision,
            output_dir=args.output_dir,
            hf_repo=args.hf_repo,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
