---
base_model: unsloth/Qwen3-1.7B
datasets:
  - IFM/Arabic-gsm8k_verified
license: mit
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
            value: 53.06
            name: Accuracy (%)
---

# ara-reason-qwen3-1.7b-grpo

Arabic mathematical reasoning model fine-tuned from `unsloth/Qwen3-1.7B` using **Group Relative Policy Optimization (GRPO)** on `IFM/Arabic-gsm8k_verified` (`7,473` train / `1,306` test, 0% train/test leakage verified via SHA-256).

## Evaluation Summary (`main_test`, N = 1306)

| Metric | Baseline (`Qwen3-1.7B`) | GRPO (`step 1000`) | Delta |
| --- | --- | --- | --- |
| **Accuracy (95% Bootstrap CI)** | 37.83% ([35.07%, 40.51%]) | 53.06% ([50.54%, 55.59%]) | +15.24 pp |
| **Format Compliance (`<think>...</think><answer>...</answer>`)** | 19.91% | 70.29% | +50.38 pp |
| **Mean Arabic Consistency Score** | 0.0007 | 0.0037 | +0.0030 |
| **English Leakage Rate (`[A-Za-z]{3,}`)** | 100.00% | 100.00% | +0.00 pp |
| **CJK Leakage Rate** | 0.23% | 0.08% | -0.15 pp |
| **Mean `<think>` Length (chars)** | 231.5 | 637.0 | +405.5 |

## Training & Evaluation Charts

![GRPO Training Reward Curves](docs/assets/reward_curves.png)

![Baseline vs GRPO Evaluation](docs/assets/baseline_vs_grpo.png)

## Available Artifacts

- **LoRA Adapter & Merged Weights**: `tahadhiab/ara-reason-qwen3-1.7b-grpo`
- **GGUF Quantizations**:
  - `ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf` (~1.0 GB, recommended for CPU/edge)
  - `ara-reason-qwen3-1.7b-grpo-Q8_0.gguf` (high-precision 8-bit quantization)
- **Evaluation Provenance**: `eval_results/eval_baseline.jsonl`, `eval_results/eval_grpo.jsonl`, `docs/eval_manifest.json`

## Quickstart (llama.cpp / Ollama / Transformers)

```bash
# Run with llama.cpp
llama-cli -hf tahadhiab/ara-reason-qwen3-1.7b-grpo:Q4_K_M \
  -p "<|im_start|>system\nأنت مساعد ذكي متخصص في حل المسائل الرياضية. فكّر خطوة بخطوة باللغة العربية الفصحى الواضحة داخل الوسمين <think>...</think>، ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer> دون أي نص إضافي بعدهما.<|im_end|>\n<|im_start|>user\nاشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد. كم دفع؟<|im_end|>\n<|im_start|>assistant\n"
```

## Qualitative Examples (8 Improvements + 2 Failure Cases)

### Improvement 1 (`6a6570dc8a142877`)
- **Question**: لقد كانت جو تصنع أقنعة الوجه. يمكنها صنع 4 أقنعة صغيرة باستخدام ياردتين من القماش و 3 أقنعة كبيرة باستخدام 2.25 ياردة من القماش. كمية القماش التي ستحتاجها لصنع 20 قناعًا صغيرًا و 8 أقنعة كبيرة لفصلها الدراسي؟
- **Ground Truth**: `16` | **Baseline Answer**: `None` | **GRPO Answer**: `16.0`
- **GRPO Completion**:
```text
<think>
Okay, let's see. The problem is about calculating the amount of fabric needed to make 20 small face masks and 8 large ones. The given information is that each small mask uses 2 yards of fabric and each large one uses 2.25 yards. Wait, no, actually, the problem says that 4 small masks take 2 yards of fabric and 3 large ones take 2.25 yards. Wait, let me check again.

Original problem: "لقد كانت جو تصنع أقنعة الوجه. يمكنها صنع 4 أقنعة صغيرة باستخدام ياردتين من القماش و 3 أقنعة كبيرة باستخد
```

### Improvement 2 (`bd16d78f2a3b1893`)
- **Question**: يبدأ بيل من الطابق الثالث. ويركب المصعد إلى الطابق الذي يساوي 4 أضعاف الطابق الذي بدأ منه بالإضافة إلى 6 طوابق. في أي طابق يوجد بيل الآن؟
- **Ground Truth**: `18` | **Baseline Answer**: `None` | **GRPO Answer**: `18.0`
- **GRPO Completion**:
```text
<think>
Okay, let's see. So the problem is about Bill starting on the third floor and riding the elevator to a floor that's 4 times the floor he started from plus 6 floors. I need to find out which floor Bill is on now.

First, let's break it down. Bill starts on the third floor. The elevator takes him to a floor that's calculated by multiplying the starting floor by 4 and then adding 6. So the formula would be 4 times the starting floor plus 6. 

Starting floor is 3. So 4 times 3 is 12, and the
```

### Improvement 3 (`e182c038a884e411`)
- **Question**: يملك جو عدد سيارات يساوي ضعف ما يملكه روبرت. قام جو ببيع 20% من سياراته وأعطى والدته عددًا من السيارات يساوي ضعف عدد ما باعه. إذا كان لدى روبرت 20 سيارة، فكم عدد السيارات التي تبقت لدى جو بعد البيع والهدايا لوالدته؟
- **Ground Truth**: `16` | **Baseline Answer**: `None` | **GRPO Answer**: `16.0`
- **GRPO Completion**:
```text
<think>
Okay, let's see. So the problem is about João and Robert having cars. Let me try to break it down step by step.

First, it says João has a number of cars that is twice what Robert has. And Robert has 20 cars. So, João has 2 times 20, which is 40 cars. Got that.

Then, João sells 20% of his cars. So, 20% of 40 is 0.2 times 40, which is 8 cars. So he sells 8 cars.

After selling, he gives his mother a number of cars equal to twice the number he sold. So, he gave her 2 times 8, which is 16 
```

### Improvement 4 (`9e406914ba7122f2`)
- **Question**: هناك 6 فتيات في الحديقة. إذا كان عدد الأولاد في الحديقة ضعف ذلك، فكم عدد الأطفال الموجودين في الحديقة؟
- **Ground Truth**: `18` | **Baseline Answer**: `None` | **GRPO Answer**: `18.0`
- **GRPO Completion**:
```text
<think>
Okay, let's see. The problem says there are 6 girls in the garden. Then it mentions that the number of boys is half of that. Wait, the original question is in Arabic, but the user translated it into Arabic. Let me check again.

Original question: "هناك 6 فتيات في الحديقة. إذا كان عدد الأولاد في الحديقة ضعف ذلك، فكم عدد الأطفال الموجودين في الحديقة؟" Translating that: "There are 6 girls in the garden. If the number of boys in the garden is twice that, how many children are in the garden?"
```

### Improvement 5 (`e339ba2cd29b5839`)
- **Question**: يلعب صديقان لعبة التقاط العصي. لاحظا أثناء اللعب وجود 9 عصي حمراء، و5 عصي زرقاء أكثر من الحمراء. أيضًا، عدد العصي الصفراء أقل بـ 3 من العصي الزرقاء. فكم عدد العصي التي لديهم؟
- **Ground Truth**: `34` | **Baseline Answer**: `None` | **GRPO Answer**: `34.0`
- **GRPO Completion**:
```text
<think>
Okay, let's see. So the problem is about two friends playing a game of catching sticks. They have some red sticks and green sticks. Let me break it down step by step.

First, it says there are 9 red sticks. Then, the number of green sticks is 5 more than the red ones. Wait, so green sticks are 5 more than red? So if red is 9, then green is 9 + 5 = 14? Let me check that again. The problem says "5 عصي زرقاء أكثر من الحمراء" which translates to "5 green sticks more than the red ones." So ye
```

### Improvement 6 (`75f1f2fc12d8b6cb`)
- **Question**: السجادة أعرض من الكرسي بخمس أقدام. الأريكة أطول من ضعف عرض السجادة بقدمين. إذا كان عرض الكرسي 3 أقدام. فما هو طول الأريكة بالقدم؟
- **Ground Truth**: `18` | **Baseline Answer**: `None` | **GRPO Answer**: `18.0`
- **GRPO Completion**:
```text
<think>
Okay, let's see. The problem is about the carpet being wider than the chair by five feet. The chair is taller than twice the width of the carpet by two feet. The chair's width is 3 feet. We need to find the length of the chair in feet.

First, the carpet is wider than the chair by 5 feet. So if the chair is 3 feet wide, the carpet is 3 + 5 = 8 feet wide. That part makes sense.

Next, the chair is taller than twice the width of the carpet by two feet. Wait, the wording says "أطول من ضعف ع
```

### Improvement 7 (`b75be1b07db53e38`)
- **Question**: في رحلة إلى مسابقة البحث عن الكنوز على مستوى المقاطعة، كان على 90 شخصًا أن ينقسموا إلى مجموعات لتبدأ المنافسة. ولكسر الحضور إلى مجموعات أصغر مع قادة مختلفين، تم تشكيل مجموعات مكونة من 9 أشخاص. إذا كان 3/5 من عدد المجموعات قد أحضر كل عضو منها قوقعتين بحريتين، فكم عدد القواقع البحرية التي أحضروها؟
- **Ground Truth**: `108` | **Baseline Answer**: `None` | **GRPO Answer**: `108.0`
- **GRPO Completion**:
```text
<think>
Okay, let's try to solve this problem step by step. So, the problem is about a group of 90 people who were divided into teams of 9 people each. Then, they formed smaller groups with different leaders. The question is asking how many sea pearls they brought. 

First, I need to figure out how many teams there were. Since there are 90 people and each team has 9 members, the number of teams is 90 divided by 9. Let me calculate that: 90 ÷ 9 = 10. So there are 10 teams.

Next, the problem says
```

### Improvement 8 (`e9d0118c2ba04a34`)
- **Question**: يمتلك أوسكار 24 مصاصة حلوى ويأكل اثنتين في طريقه إلى المدرسة. ويقدم 14 منهم إلى أصدقائه. ويشتري ضعفي عدد المصاصات التي قدمها لأصدقائه في طريق عودته إلى المنزل. يأكل 3 مصاصات أخرى في تلك الليلة و2 مصاصة أخرى في الصباح. كم عدد المصاصات التي لدى أوسكار؟
- **Ground Truth**: `31` | **Baseline Answer**: `None` | **GRPO Answer**: `31.0`
- **GRPO Completion**:
```text
<think>
Okay, let's see. So the problem is about Oscar who has 24 candies. He eats 2 in the way to school. Then 14 are given to his friends. Then he buys twice the number given to friends, which is 2 times 14, so 28. Then he eats 3 more in the evening and 2 in the morning. So total candies eaten are 3+2=5. So the question is how many candies does Oscar have left?

Wait, let me check again. Original amount: 24. He eats 2, so 24-2=22. Then gives 14 to friends, so 22-14=8. Then buys twice the numbe
```

### Failure Case 1 (`729efd87bf77d3e1`)
- **Question**: تغادر قطاران سان رافائيل في نفس الوقت. ويبدآن السفر غربًا، حيث يسافر كل منهما مسافة 80 ميلاً. وفي اليوم التالي، يسافران شمالاً لمسافة 150 ميلاً. فما هي المسافة التي قطعها كل قطار خلال اليومين؟
- **Ground Truth**: `230` | **Baseline Answer**: `230.0` | **GRPO Answer**: `None`
- **GRPO Completion**:
```text
<think>
Okay, let's see. So there's this problem about two trains leaving San Rafael at the same time, going west and east, respectively. Then the next day, they both go north for 150 miles. The question is asking for the distance each train traveled in the two days.

Wait, the problem says they start traveling west and east, but then the next day they go north. Wait, maybe I need to visualize this. Let me think. If they start at the same time, going west and east, then the next day they go nort
```

### Failure Case 2 (`e174a0bd076f8d73`)
- **Question**: ينصهر شمعة بمقدار 2 سنتيمتر في كل ساعة من وقت اشتعالها. كم سينقص طول الشمعة بعد اشتعالها من الساعة 1 ظهراً حتى الساعة 5 مساءً؟
- **Ground Truth**: `8` | **Baseline Answer**: `8.0` | **GRPO Answer**: `12.0`
- **GRPO Completion**:
```text
<think>
Okay, let's see. The problem is about a candle that melts 2 centimeters every hour. We need to find out how much less the candle's length will be after 6 hours, from 1 PM to 5 PM. Wait, from 1 PM to 5 PM is 6 hours. So, the candle melts 2 cm each hour. That would be 2 cm/hour * 6 hours = 12 cm. So the remaining length would be the original length minus 12 cm. But wait, the original length isn't given. Hmm, but maybe the question is just asking how much less it has melted, not the origina
```


## Training Configuration

- **Method**: 4-bit QLoRA GRPO (`lora_rank=16`, `lora_alpha=16`, `optim=paged_adamw_8bit`, `learning_rate=5e-6`, `max_grad_norm=0.5`, `num_generations=6`, `max_completion_length=640`, `max_steps=1000`)
- **Hardware**: Kaggle `NVIDIA Tesla T4` (16 GB VRAM), `fp16=true`, `bf16=false`, `use_vllm=false`
- **Repository**: [tahadeab-ai/ara-reason-grpo](https://github.com/tahadeab-ai/ara-reason-grpo)
