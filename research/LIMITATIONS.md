# Limitations — Ara-Reason-GRPO `v2.0.0`

1. **Token-Budget Asymmetry on Historical `main_test` Runs:**  
   `v0.2.0`, `v1.0.0`, and `v1.1.0` `main_test` evaluations used `max_new_tokens=512`, while `v2.0-E03` and `v2.0-E05` used `max_new_tokens=768`. Because `v1.1.0` truncated only `1.15%` of problems (`45.5` mean think words), the `E05` vs `v1.1.0` comparison (`+19.53 pp`) is practically unaffected. On the matched `768`-token `Dev Set` (`N=300`), `E05` outperforms Baseline by `+15.00 pp` Greedy (`p = 2.522e-6`) and `+62.67 pp` Joint Arabic-Correct (`p = 5.098e-57`).

2. **Observed vs. Causal Framing:**  
   Our 5-way ablation documents an **Observed Language–Reasoning Trade-off** in small multilingual math models under our specific training recipes; we do not claim a universal causal law across all model scales, languages, or tokenizers.

3. **Single-Dataset Evaluation:**  
   All results are measured on `IFM/Arabic-gsm8k_verified` (`N = 1,306` unseen test problems). Generalization to competition math (e.g., Arabic MATH/AIME), geometry, or non-math Arabic reasoning has not yet been evaluated.

4. **Residual Code-Switching:**  
   While `E05` achieves `99.66%` Arabic letter purity inside `<think>`, `4.52%` of `main_test` outputs still contain at least one 3+ letter English prose word and `0.23%` contain CJK characters.

5. **Quantization Regression (Pending `v2.0.1`):**  
   `v2.0.0` `Q4_K_M` (`1,107,415,360` bytes) and `Q8_0` (`1,834,426,976` bytes) GGUFs are exported and verified by SHA-256, but a dedicated `FP16` vs `Q8_0` vs `Q4_K_M` accuracy regression benchmark on the Dev Set was not executed in Kernel v34 and is planned as a `v2.0.1` follow-up evaluation.
