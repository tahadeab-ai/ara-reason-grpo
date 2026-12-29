"""Compute Dev Set paired bootstrap 95% CI and McNemar exact p-values."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from src.evaluation.statistics import mcnemar_test, paired_bootstrap_ci
from src.rewards import correctness_reward, is_joint_arabic_correct

REPO = "tahadhiab/ara-reason-grpo-checkpoints"


def _score_rows(rows: list[dict]) -> dict[str, dict[str, int]]:
    scored: dict[str, dict[str, int]] = {}
    for r in rows:
        pid = str(r["problem_id"])
        comp = str(r["completion"])
        gt = str(r["ground_truth"])
        corr = 1 if correctness_reward([comp], [gt])[0] > 0 else 0
        joint = 1 if is_joint_arabic_correct(comp, gt) else 0
        scored[pid] = {"correct": corr, "joint_arabic_correct": joint}
    return scored


def main() -> None:
    out_dir = Path("outputs/eval_dev")
    out_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, dict[str, dict[str, int]]] = {}
    for name in ["baseline_dev", "sft_v2_e03", "dr_grpo_v2_e05"]:
        p = hf_hub_download(REPO, f"eval_dev/{name}.jsonl", repo_type="model")
        rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
        data[name] = _score_rows(rows)

    def compare(name_new: str, name_ref: str, key: str) -> None:
        ids = sorted(set(data[name_new]) & set(data[name_ref]))
        ref = [data[name_ref][i][key] for i in ids]
        new = [data[name_new][i][key] for i in ids]
        ci = paired_bootstrap_ci(ref, new, n_bootstrap=2000, seed=42)
        mc = mcnemar_test(ref, new)
        print(f"{name_new} vs {name_ref} [{key}] (n={len(ids)}): {ci} | {mc}")

    for key in ["correct", "joint_arabic_correct"]:
        compare("dr_grpo_v2_e05", "sft_v2_e03", key)
        compare("dr_grpo_v2_e05", "baseline_dev", key)


if __name__ == "__main__":
    main()
