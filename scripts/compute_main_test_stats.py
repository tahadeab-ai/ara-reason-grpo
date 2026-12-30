"""Compute main_test (N=1,306) paired bootstrap 95% CI and McNemar exact p-values."""

from __future__ import annotations

import json
from collections import Counter

from huggingface_hub import hf_hub_download

from src.evaluation.statistics import mcnemar_test, paired_bootstrap_ci, spearman_length_accuracy
from src.rewards import (
    correctness_reward,
    count_reasoning_stats,
    extract_answer_tag,
    extract_final_number,
    extract_tags,
    is_joint_arabic_correct,
)

CKPT_REPO = "tahadhiab/ara-reason-grpo-checkpoints"
PUB_REPO = "tahadhiab/ara-reason-qwen3-1.7b-grpo"


def _score_rows(rows: list[dict]) -> dict[str, dict[str, int]]:
    scored: dict[str, dict[str, int]] = {}
    for r in rows:
        pid = str(r["problem_id"])
        comp = str(r.get("completion", r.get("generated_text", "")))
        gt = str(r["ground_truth"])
        corr = 1 if correctness_reward([comp], [gt])[0] > 0 else 0
        joint = 1 if is_joint_arabic_correct(comp, gt) else 0
        think_text, _, _ = extract_tags(comp)
        words = count_reasoning_stats(think_text)["words"] if think_text else 0
        scored[pid] = {"correct": corr, "joint": joint, "words": words}
    return scored


def _load(repo: str, path: str) -> list[dict]:
    p = hf_hub_download(repo, path, repo_type="model")
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def main() -> None:
    files = {
        "v0.2.0": (PUB_REPO, "eval_results/eval_baseline.jsonl"),
        "v1.0.0": (PUB_REPO, "eval_results/eval_grpo.jsonl"),
        "v1.1.0": (PUB_REPO, "eval_results/eval_grpo_v1_1.jsonl"),
        "E03": (CKPT_REPO, "eval_v2_test/sft_v2_e03_merged.jsonl"),
        "E05": (CKPT_REPO, "eval_v2_test/dr_grpo_v2_e05_merged.jsonl"),
    }
    data: dict[str, dict[str, dict[str, int]]] = {}
    for label, (repo, path) in files.items():
        rows = _load(repo, path)
        data[label] = _score_rows(rows)
        n = len(data[label])
        acc = sum(v["correct"] for v in data[label].values()) / n
        jacc = sum(v["joint"] for v in data[label].values()) / n
        print(f"{label:8s}: n={n} greedy={acc:.4%} joint={jacc:.4%}")

    print("\n=== PAIRED STATS (N=1,306, 2000 bootstrap, seed=42) ===")
    for ref in ["E03", "v1.1.0", "v1.0.0", "v0.2.0"]:
        ids = sorted(set(data["E05"]) & set(data[ref]))
        for key in ["correct", "joint"]:
            y_ref = [data[ref][i][key] for i in ids]
            y_new = [data["E05"][i][key] for i in ids]
            ci = paired_bootstrap_ci(y_ref, y_new, n_bootstrap=2000, seed=42)
            mc = mcnemar_test(y_ref, y_new)
            print(
                f"E05 vs {ref:6s} [{key:7s}] (n={len(ids)}): "
                f"delta={ci['delta']*100:+.2f}pp "
                f"CI95=[{ci['ci_low']*100:+.2f}, {ci['ci_high']*100:+.2f}] "
                f"b={mc['b']}/c={mc['c']} p={mc['p_value']:.4g}"
            )

    print("\n=== SPEARMAN (think words vs correctness) ===")
    for label in ["E03", "E05"]:
        vals = list(data[label].values())
        sp = spearman_length_accuracy([v["words"] for v in vals], [v["correct"] for v in vals])
        print(f"{label}: {sp}")

    print("\n=== MAJ@8 AUDIT ===")
    maj_rows = _load(CKPT_REPO, "eval_v2_test/e05_maj8.jsonl")
    n = len(maj_rows)
    maj_c = 0
    joint_maj_c = 0
    pass_c = 0
    joint_pass_c = 0
    for r in maj_rows:
        gt_val = extract_final_number(str(r["ground_truth"]))
        preds: list[float] = []
        joint_preds: list[float] = []
        any_c = False
        any_j = False
        for s in r["samples"]:
            ans = extract_answer_tag(s)
            pv = extract_final_number(ans) if ans is not None else None
            if pv is not None:
                preds.append(round(pv, 4))
                if gt_val is not None and abs(pv - gt_val) <= 1e-4:
                    any_c = True
            if is_joint_arabic_correct(s, str(r["ground_truth"])):
                any_j = True
                if pv is not None:
                    joint_preds.append(round(pv, 4))
        if any_c:
            pass_c += 1
        if any_j:
            joint_pass_c += 1
        if preds and gt_val is not None:
            if abs(Counter(preds).most_common(1)[0][0] - gt_val) <= 1e-4:
                maj_c += 1
        if joint_preds and gt_val is not None:
            if abs(Counter(joint_preds).most_common(1)[0][0] - gt_val) <= 1e-4:
                joint_maj_c += 1
    print(
        f"Maj@8 n={n}: pass@8={pass_c/n:.2%} joint_pass@8={joint_pass_c/n:.2%} "
        f"maj@8={maj_c/n:.2%} joint_maj@8={joint_maj_c/n:.2%}"
    )


if __name__ == "__main__":
    main()
