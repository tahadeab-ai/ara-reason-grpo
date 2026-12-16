---
base_model: unsloth/Qwen3-1.7B
datasets:
  - IFM/Arabic-gsm8k_verified
license: apache-2.0
language:
  - ar
tags:
  - grpo
  - reasoning
  - arabic
  - gguf
  - qwen3
library_name: peft
model-index:
  - name: ara-reason-qwen3-1.7b-grpo
    results:
      - task:
          type: text-generation
          name: Arabic Mathematical Reasoning
        dataset:
          type: IFM/Arabic-gsm8k_verified
          name: Arabic GSM8K Verified (main_test)
          split: test
        metrics:
          - type: accuracy
            value: 38.97
            name: Accuracy (%)
---

# ara-reason-qwen3-1.7b-grpo

[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo%20Space-blue)](https://huggingface.co/spaces/tahadhiab/ara-reason-qwen3-1.7b-demo)

Arabic mathematical reasoning model fine-tuned from `unsloth/Qwen3-1.7B` using **Group Relative Policy Optimization (GRPO)** on `IFM/Arabic-gsm8k_verified` (`7,473` train / `1,306` test, 0% train/test leakage verified via SHA-256).

## Evaluation Summary (`main_test`, N = 1306)

| Metric | Baseline (`v0.2.0`) | GRPO-Only (`v1.0.0`) | SFT+Arabic-GRPO (`v1.1.0`) | Delta (`v1.1` vs `v0.2`) |
| --- | --- | --- | --- | --- |
| **Accuracy (95% CI)** | 37.83% [35.07%, 40.51%] | 53.06% [50.54%, 55.59%] | **38.97%** [36.22%, 41.65%] | **+1.15 pp** |
| **Format Compliance** | 19.91% | 70.29% | **98.85%** | **+78.94 pp** |
| **Arabic Purity (`<think>`)** | 0.19% | 0.94% | **98.61%** | **+98.42 pp** |
| **English Leakage (`<think>`)** | 19.91% | 70.29% | **0.92%** | **-18.99 pp** |
| **CJK Leakage (`<think>`)** | 0.00% | 0.00% | **0.08%** | **+0.08 pp** |
| **Mean `<think>` Length** | 231.5 chars | 637.0 chars | **199.4 chars** | **-32.1 chars** |

### Paired Comparison (`Baseline v0.2.0` vs `SFT+Arabic-GRPO v1.1.0`)

| Metric | Baseline (`Qwen3-1.7B`) | `v1.1.0` (`SFT + Arabic-GRPO`) | Delta |
| --- | --- | --- | --- |
| **Accuracy (95% Bootstrap CI)** | 37.83% ([35.07%, 40.51%]) | 38.97% ([36.22%, 41.65%]) | +1.15 pp |
| **Format Compliance (`<think>...</think><answer>...</answer>`)** | 19.91% | 98.85% | +78.94 pp |
| **Mean Arabic Consistency Score** | 0.0007 | 0.3941 | +0.3934 |
| **English Leakage Rate (`<think>` only, `[A-Za-z]{3,}`)** | 19.91% | 0.92% | -18.99 pp |
| **CJK Leakage Rate (`<think>` only)** | 0.00% | 0.08% | +0.08 pp |
| **Mean `<think>` Length (chars)** | 231.5 | 199.4 | -32.1 |

## Training & Evaluation Charts

![v1.1.0 GRPO Training Reward Curves](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/main/docs/assets/reward_curves_v1_1.png)

![3-Way Ablation](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/resolve/main/docs/assets/ablation_3way.png)

## Available Artifacts

- **Live Interactive Showcase Space**: [tahadhiab/ara-reason-qwen3-1.7b-demo](https://huggingface.co/spaces/tahadhiab/ara-reason-qwen3-1.7b-demo)
- **LoRA Adapter & Merged Weights**: `tahadhiab/ara-reason-qwen3-1.7b-grpo`
- **GGUF Quantizations**:
  - `ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` (recommended for CPU/edge/Android)
  - `ara-reason-qwen3-1.7b-grpo-Q8_0.gguf` (high-precision 8-bit quantization)
- **Ollama Modelfile**: `Modelfile`
- **Evaluation Provenance**: `eval_results/eval_baseline.jsonl`, `eval_results/eval_grpo_v1_0.jsonl`, `eval_results/eval_grpo_v1_1.jsonl`, `eval_results/eval_manifest.json`

## Why It Matters & When to Use Which Version

- **Offline Edge & Android Readiness**: `ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` runs fully offline on consumer CPUs and Android devices in **~1.11 GB RAM**.
- **1.7B Language–Reasoning Trade-off**: Use **`v1.0.0`** for maximum answer accuracy (`53.06%`, long English `<think>`), or **`v1.1.0`** for pure Modern Standard Arabic `<think>` (`98.61%` Arabic purity, `98.85%` format compliance, `0.92%` English leakage).

## Quickstart (Ollama / llama.cpp / Local Gradio)

```bash
# 1. One-line Ollama setup (using included Modelfile + Q4_K_M GGUF)
ollama create ara-reason -f Modelfile && ollama run ara-reason "اشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟"

# 2. One-line llama.cpp (Desktop or Android Termux)
llama-cli -hf tahadhiab/ara-reason-qwen3-1.7b-grpo:Q4_K_M -p "<|im_start|>system\nأنت مساعد ذكي متخصص في حل المسائل الرياضية. فكّر خطوة بخطوة باللغة العربية الفصحى الواضحة داخل الوسمين <think>...</think>، ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer> دون أي نص إضافي بعدهما.<|im_end|>\n<|im_start|>user\nاشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟<|im_end|>\n<|im_start|>assistant\n"

# 3. Local Gradio UI & Test Suite Reproduction
pip install -r space/requirements.txt && python space/app.py
pytest -v
```

### Native Android App Integration (`SilentExec`)

`ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` (`1.11 GB`) integrates directly into **[SilentExec](https://github.com/tahadeab-ai/silent-exec)**'s on-device `llama.cpp` catalog with collapsible Arabic `<think>` cards via `ThinkStreamParser` for **100% offline Android inference**.

## Qualitative Examples (8 Improvements + 2 Failure Cases)

### Improvement 1 (`a768b3f52367bc60`)
- **Question**: بطات جانيت تضع 16 بيضة في اليوم. فهي تأكل ثلاث منها على الفطور كل صباح وتخبز الكعك لأصدقائها كل يوم بأربع منها. إنها تبيع ما تبقى منها في سوق المزارعين كل يوم مقابل دولارين لكل بيضة بطازجة. كم تجني من الدولار كل يوم في سوق المزارعين؟
- **Ground Truth**: `18` | **Baseline Answer**: `9.0` | **GRPO Answer**: `18.0`
- **GRPO Completion**:
```text
<think>
يأكل جانيت 3 بيضات في اليوم، لذا تبقى 16-3= 13 بيضة في اليوم.
تخبز جانيت 4 بيضات في اليوم، لذا تبقى 13-4= 9 بيضة في اليوم.
تبيع جانيت 9 بيضات في اليوم، لذا تكسب 9*2= 18 دولارًا في اليوم.
</think>
<answer>18</answer>
```

### Improvement 2 (`a7372a6515bcc03e`)
- **Question**: تملك تولوز ضعف عدد الأغنام التي تملكها تشارلستون. وتشارلستون تملك أربعة أضعاف عدد الأغنام التي تملكها سياتل. كم عدد الأغنام التي تمتلكها تولوز وتشارلستون وسياتل معًا إذا كانت سياتل تملك 20 خروفًا؟
- **Ground Truth**: `260` | **Baseline Answer**: `None` | **GRPO Answer**: `260.0`
- **GRPO Completion**:
```text
<think>
تشارلستون تملك 4 × 20 = 80 خروفًا.
تولوز تملك 2 × 80 = 160 خروفًا.
معًا، تمتلك تولوز وتشارلستون وسياتل 80 + 160 + 20 = 260 خروفًا.
</think>
<answer>260</answer>
```

### Improvement 3 (`e8fba158d57c2f31`)
- **Question**: كان لدى برنامج جديد 60 عملية تنزيل في الشهر الأول. وكان عدد عمليات التنزيل في الشهر الثاني ثلاثة أضعاف التنزيلات في الشهر الأول، لكنه انخفض بنسبة 30٪ في الشهر الثالث. ما هو إجمالي عدد التنزيلات التي حصل عليها البرنامج خلال الأشهر الثلاثة؟
- **Ground Truth**: `366` | **Baseline Answer**: `None` | **GRPO Answer**: `366.0`
- **GRPO Completion**:
```text
<think>
في الشهر الثاني، كان هناك 60 * 3 = 180 عملية تنزيل.
في الشهر الثالث، انخفض عدد التنزيلات بنسبة 30٪، مما يعني أن عدد التنزيلات في الشهر الثالث هو 180 * 0.7 = 126 عملية تنزيل.
لذلك، فإن إجمالي عدد التنزيلات التي حصل عليها البرنامج خلال الأشهر الثلاثة هو 60 + 180 + 126 = 366 عملية تنزيل.
</think>
<answer>366</answer>
```

### Improvement 4 (`370aff5f4e472334`)
- **Question**: طلبت ماري وجبة دجاج واحدة تكلف 12 دولارًا، و5 عبوات حليب تكلف 3 دولارات لكل منها، و4 تفاحات تكلف 1.50 دولارًا لكل منها، وبعض علب البيتزا. دفعت ماري ما مجموعه 50 دولارًا. كم علبة بيتزا طلبت ماري إذا كانت كل علبة تكلف 8.50 دولارًا؟
- **Ground Truth**: `2` | **Baseline Answer**: `None` | **GRPO Answer**: `2.0`
- **GRPO Completion**:
```text
<think>
الجمعة تبلغ 12 + 5*3 + 4*1.50 = 12 + 15 + 6 = 33 دولارًا
لذا فإن علبة البيتزا تبلغ 50 - 33 = 17 دولارًا
وبالتالي، طلبت ماري 17/8.50 = 2 علبًا من البيتزا
</think>
<answer>2</answer>
```

### Improvement 5 (`5f482d9505f408e8`)
- **Question**: يحاول جونتر حساب عدد حلوى الهلام في برطمان. يسأل أصدقاءه عن عدد الحبات التي يعتقدون أنها في البرطمان. يقول أحدهم 80. يقول آخر 20 أكثر من نصف العدد الذي قاله الأول. ويقول ثالث أنها تزيد بنسبة 25% عن العدد الذي قاله الأول. ما هو متوسط تخمينهم؟
- **Ground Truth**: `80` | **Baseline Answer**: `None` | **GRPO Answer**: `80.0`
- **GRPO Completion**:
```text
<think>
يقول أول صديق 80 حبة.
يقول آخر صديق 20 + 80/2 = 20 + 40 = 60 حبة.
يقول ثالث صديق 80 * 1.25 = 100 حبة.
لذا، فإن متوسط تخمينهم هو (80 + 60 + 100)/3 = 240/3 = 80 حبة.
</think>
<answer>80</answer>
```

### Improvement 6 (`d4d318eb3f19f82a`)
- **Question**: اشترى جون من ربطات العنق الحمراء ضعف ما اشتراه من ربطات العنق الزرقاء. تكلف ربطات العنق الحمراء 50% أكثر من ربطات العنق الزرقاء. أنفق 200 دولار على ربطات العنق الزرقاء التي تكلف 40 دولارًا لكل منها. كم أنفق على ربطات العنق؟
- **Ground Truth**: `800` | **Baseline Answer**: `None` | **GRPO Answer**: `800.0`
- **GRPO Completion**:
```text
<think>
اشترى جون 200/40 = 5 ربطات زرقاء.
اشترى جون 5 * 2 = 10 ربطات حمراء.
اشترى جون 10 * 1.5 = 15 ربطة حمراء.
اشترى جون 200 + 15 * 40 = 200 + 600 = 800 دولارًا على ربطات العنق.
</think>
<answer>800</answer>
```

### Improvement 7 (`c2aa5cfba0248ff3`)
- **Question**: يمكن لجسر خشبي أن يتحمل ما لا يزيد عن 5000 رطل. ستمر شاحنة تسليم محملة بصناديق متطابقة، يبلغ وزن كل منها 15 رطلاً، فوق الجسر. يبلغ الوزن الإجمالي للسائق والشاحنة الفارغة 3755 رطلاً. ما هو الحد الأقصى لعدد الصناديق التي يمكن تحميلها على الشاحنة دون تجاوز حد الوزن المسموح به للجسر؟
- **Ground Truth**: `83` | **Baseline Answer**: `None` | **GRPO Answer**: `83.0`
- **GRPO Completion**:
```text
<think>
يبلغ وزن الشاحنة والسائق 3755 رطلاً، لذا يبلغ وزن الصناديق المتبقية 5000 رطل - 3755 رطلاً = 1245 رطلاً.
يبلغ وزن كل صندوق 15 رطلاً، لذا يبلغ عدد الصناديق 1245 رطلاً ÷ 15 رطلاً = 83 صندوق.
</think>
<answer>83</answer>
```

### Improvement 8 (`e1d70cf7b47cc144`)
- **Question**: اشترت جانيت بروش لابنتها. دفعت 500 دولار مقابل المواد لصنعها ثم 800 دولار أخرى لصانع المجوهرات لتصميمها. بعد ذلك، دفعت 10% من إجمالي السعر للتأمين عليها. كم دفعت في المجمل؟
- **Ground Truth**: `1430` | **Baseline Answer**: `None` | **GRPO Answer**: `1430.0`
- **GRPO Completion**:
```text
<think>
أولاً، اجمع مبلغ المواد والصيغة: 500 دولار + 800 دولار = 1300 دولار.
ثم اجمع 10% من 1300 دولار للتأمين: 1300 دولار × 0.10 = 130 دولار.
وبالتالي، دفعت جانيت 1300 دولار + 130 دولار = 1430 دولار في المجمل.
</think>
<answer>1430</answer>
```

### Failure Case 1 (`486d8ff82ef6901b`)
- **Question**: في فصل رقص يضم 20 طالبًا، التحق 20٪ برقص معاصر، و25٪ من الباقين التحقوا برقص الجاز، وبقية الطلاب التحقوا برقص الهيب هوب. ما هي النسبة المئوية للطلاب المسجلين في رقص الهيب هوب؟
- **Ground Truth**: `60` | **Baseline Answer**: `60.0` | **GRPO Answer**: `65.0`
- **GRPO Completion**:
```text
<think>
يبلغ عدد الطلاب المسجلين في رقص الجاز 25/100 * 20 = 5 طلاب.
يبلغ عدد الطلاب المسجلين في رقص الهيب هوب 20 - 2 - 5 = 13 طالبًا.
لذلك، فإن النسبة المئوية للطلاب المسجلين في رقص الهيب هوب هي 13/20 * 100 = 65%.
</think>
<answer>65</answer>
```

### Failure Case 2 (`729efd87bf77d3e1`)
- **Question**: تغادر قطاران سان رافائيل في نفس الوقت. ويبدآن السفر غربًا، حيث يسافر كل منهما مسافة 80 ميلاً. وفي اليوم التالي، يسافران شمالاً لمسافة 150 ميلاً. فما هي المسافة التي قطعها كل قطار خلال اليومين؟
- **Ground Truth**: `230` | **Baseline Answer**: `230.0` | **GRPO Answer**: `460.0`
- **GRPO Completion**:
```text
<think>
في اليوم الأول، سافر قطاران مسافة 80 ميلاً.
وبالتالي، سافر قطاران مسافة 80*2= 160 ميلاً في اليوم الأول.
في اليوم الثاني، سافر قطاران مسافة 150 ميلاً.
وبالتالي، سافر قطاران مسافة 150*2= 300 ميلاً في اليوم الثاني.
وبالتالي، سافر قطاران مسافة 160+300= 460 ميلاً في اليومين.
</think>
<answer>460</answer>
```


## Training Configuration (`v1.1.0`)

- **Stage 1 (Arabic CoT SFT Cold-Start)**: 400 clean Arabic examples (`>= 60%` Arabic letters, strictly disjoint from `eval_manifest.json`), 2 epochs, `lora_rank=16`, `lr=2e-4`, `optim=paged_adamw_8bit`.
- **Stage 2 (Language-Gated GRPO)**: 800 steps, `arabic_gated_correctness=true` (`2.0` if Arabic ratio `>= 0.70`, else `0.8`), `arabic_consistency_reward` weight `1.0`, `num_generations=6`, `max_completion_length=640`, `lr=5e-6`, `max_grad_norm=0.5`.
- **Hardware**: Kaggle `NVIDIA Tesla T4` (16 GB VRAM), `fp16=true`, `bf16=false`, `use_vllm=false`.
- **License**: Apache License 2.0 (see `LICENSE` and `NOTICE`).
- **Repository**: [tahadeab-ai/ara-reason-grpo](https://github.com/tahadeab-ai/ara-reason-grpo)
