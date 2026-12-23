# Retroactive v2 Metric Audit: v0.2.0 / v1.0.0 / v1.1.0

Source archive: `tahadhiab/ara-reason-qwen3-1.7b-grpo` (lightweight JSONLs only, 0 GPU hours).

## 1. Per-Version Metrics (with Math Notation Exemption)

| Version | N | Greedy Acc | **Joint Arabic-Correct** | Format Compliance | Arabic Purity | English Leakage | CJK Leakage | Truncation Rate | Mean Think Words | Mean Think Chars |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.0 | 1306 | 37.83% | **0.00%** | 19.91% | 0.96% | 19.91% | 0.00% | 55.59% | 280.9 | 1428.7 |
| v1.0.0 | 1306 | 53.06% | **0.00%** | 70.29% | 1.35% | 70.29% | 0.00% | 29.25% | 228.5 | 1147.2 |
| v1.1.0 | 1306 | 38.97% | **38.82%** | 98.85% | 99.85% | 0.92% | 0.08% | 1.15% | 45.5 | 213.9 |

## 2. Paired Statistical Comparisons (Greedy Accuracy)

| Comparison | N Paired | Delta (pp) | Bootstrap 95% CI (pp) | McNemar (b / c) | Exact p-value |
| :--- | ---: | ---: | :---: | :---: | ---: |
| v1.0.0 vs v0.2.0 | 1306 | +15.24 | [+12.71, +17.76] | 63 / 262 | 5.502e-30 |
| v1.1.0 vs v0.2.0 | 1306 | +1.15 | [-1.84, +4.21] | 198 / 213 | 0.4899 |
| v1.1.0 vs v1.0.0 | 1306 | -14.09 | [-17.08, -11.10] | 301 / 117 | 8.801e-20 |

## 3. Spearman Correlation (`<think>` Word Count vs. Correctness)

| Version | Spearman `rho` | p-value |
| :--- | ---: | ---: |
| v0.2.0 | -0.7123 | 9.982e-203 |
| v1.0.0 | -0.6020 | 1.395e-129 |
| v1.1.0 | -0.2296 | 4.35e-17 |
