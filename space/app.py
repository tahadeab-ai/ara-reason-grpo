"""Gradio ZeroGPU demo for tahadhiab/ara-reason-qwen3-1.7b-grpo (v2.0.0)."""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from typing import Any

MODEL_REPO_ID = "tahadhiab/ara-reason-qwen3-1.7b-grpo"
GGUF_FILENAME = "Qwen3-1.7B.Q4_K_M.gguf"
GGUF_Q4_URL = (
    "https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/"
    "resolve/v2.0.0/Qwen3-1.7B.Q4_K_M.gguf"
)
GGUF_Q8_URL = (
    "https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/"
    "resolve/v2.0.0/Qwen3-1.7B.Q8_0.gguf"
)

ARABIC_SYSTEM_PROMPT = (
    "أنت مساعد ذكي متخصص في حل المسائل الرياضية. "
    "فكّر خطوة بخطوة باللغة العربية الفصحى الواضحة داخل الوسمين <think>...</think>، "
    "ثم اكتب الإجابة الرقمية النهائية فقط داخل الوسمين <answer>...</answer> دون أي نص إضافي بعدهما."
)

EXAMPLES = [
    [
        "اشترى أحمد 3 دفاتر بسعر 4 ريالات للدفتر الواحد، "
        "وقلمين بسعر 5 ريالات للقلم. كم دفع إجمالاً؟"
    ],
    [
        "في مكتبة مدرسية ١٢٠ كتاباً، استعار الطلاب ٤٥ كتاباً يوم الأحد "
        "ثم أضافت المدرسة ٣٠ كتاباً جديداً. كم كتاباً في المكتبة الآن؟"
    ],
    [
        "تقطع سيارة مسافة 240 كيلومتراً في 3 ساعات. "
        "إذا سارت بنفس السرعة، فكم كيلومتراً تقطع في 5 ساعات؟"
    ],
    [
        "لدى سارة ٤٨ تفاحة، وزّعتها بالتساوي على ٦ صناديق، "
        "ثم أكلت تفاحتين من أحد الصناديق. كم تفاحة بقيت في ذلك الصندوق؟"
    ],
]

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

_MODEL_CACHE: dict[str, Any] = {}

try:
    import spaces as _spaces

    _gpu_decorator = _spaces.GPU(duration=30)
except ImportError:

    def _gpu_decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn


def build_qwen3_prompt(question: str) -> str:
    """Build Qwen3 ChatML prompt with the exact Arabic reasoning system prompt."""
    return (
        f"<|im_start|>system\n{ARABIC_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def compute_arabic_purity_pct(text: str) -> float:
    """Compute percentage of alphabetic characters in `text` that are Arabic."""
    if not text:
        return 0.0
    cleaned = _DIACRITICS_RE.sub("", text)
    letters = [ch for ch in cleaned if ch.isalpha()]
    if not letters:
        return 0.0
    arabic_letters = sum(1 for ch in letters if "\u0600" <= ch <= "\u06FF")
    return (arabic_letters / len(letters)) * 100.0


def parse_reasoning_output(raw_output: str) -> dict[str, Any]:
    """Extract `<think>` and `<answer>` blocks and compute Arabic Purity %."""
    text = raw_output.strip()
    think_match = _THINK_RE.search(text)
    answer_match = _ANSWER_RE.search(text)

    think_text = think_match.group(1).strip() if think_match else ""
    answer_text = answer_match.group(1).strip() if answer_match else ""

    if not think_text and not answer_text:
        think_text = text

    purity = compute_arabic_purity_pct(think_text)
    return {
        "think_text": think_text,
        "answer_text": answer_text,
        "arabic_purity_pct": purity,
        "raw_text": text,
    }


def format_rtl_think_html(think_text: str) -> str:
    """Render Arabic `<think>` reasoning steps in an RTL container."""
    safe = html.escape(think_text or "لم يتم إنتاج خطوات تفكير.").replace("\n", "<br>")
    return (
        '<div dir="rtl" style="text-align:right; font-family: system-ui, sans-serif; '
        'line-height: 1.9; padding: 14px; background: #f8fafc; border-radius: 10px; '
        'border: 1px solid #cbd5e1; color: #0f172a; font-size: 1.02rem;">'
        f"{safe}</div>"
    )


def format_rtl_answer_html(answer_text: str) -> str:
    """Render the final `<answer>` prominently in an RTL card."""
    safe = html.escape(answer_text or "غير متوفرة")
    return (
        '<div dir="rtl" style="text-align:right; padding: 14px 18px; '
        'background: #ecfdf5; border: 2px solid #10b981; border-radius: 10px; '
        'font-size: 1.35rem; font-weight: 700; color: #065f46;">'
        f"الإجابة النهائية: {safe}</div>"
    )


def _get_model_and_tokenizer() -> tuple[Any, Any]:
    """Lazy-load merged Qwen3-1.7B weights in bfloat16 (called inside @spaces.GPU)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if "model" not in _MODEL_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_REPO_ID,
            torch_dtype=torch.bfloat16,
        )
        model.to("cuda")
        model.eval()
        _MODEL_CACHE["tokenizer"] = tokenizer
        _MODEL_CACHE["model"] = model
    else:
        model = _MODEL_CACHE["model"]
        if next(model.parameters()).device.type != "cuda":
            model.to("cuda")
    return _MODEL_CACHE["tokenizer"], _MODEL_CACHE["model"]


@_gpu_decorator
def solve_arabic_math(
    question: str,
    max_tokens: int = 768,
    temperature: float = 0.2,
) -> tuple[str, str, str]:
    """Run ZeroGPU inference and return (answer_html, think_html, stats_md)."""
    import torch

    if not question or not question.strip():
        return (
            format_rtl_answer_html("الرجاء إدخال مسألة رياضية."),
            format_rtl_think_html(""),
            "**Arabic Purity (`<think>`):** 0.0% | **Completion Tokens:** 0",
        )

    tokenizer, model = _get_model_and_tokenizer()
    prompt = build_qwen3_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    input_len = inputs["input_ids"].shape[1]

    do_sample = float(temperature) > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_tokens),
        "do_sample": do_sample,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = 0.9

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    new_tokens = output_ids[0][input_len:]
    completion_tokens = int(new_tokens.shape[0])
    raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    parsed = parse_reasoning_output(raw_text)

    stats_md = (
        f"**Arabic Purity (`<think>`):** {parsed['arabic_purity_pct']:.1f}% | "
        f"**Completion Tokens:** {completion_tokens}"
    )
    return (
        format_rtl_answer_html(parsed["answer_text"]),
        format_rtl_think_html(parsed["think_text"]),
        stats_md,
    )


def build_demo() -> Any:
    """Construct the bilingual Arabic/English Gradio Blocks interface."""
    import gradio as gr

    with gr.Blocks(
        title="Ara-Reason Qwen3-1.7B Dr. GRPO v2.0.0 (Arabic Math)",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            "# 🧮 Ara-Reason Qwen3-1.7B (`v2.0.0`) — Arabic Mathematical Reasoning\n"
            "Live **ZeroGPU** demo running merged `bfloat16` weights of "
            "[`tahadhiab/ara-reason-qwen3-1.7b-grpo`]"
            "(https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo) "
            "(`Qwen3ForCausalLM`, verified Arabic CoT SFT `E03` + **Dr. GRPO `E05`**).\n\n"
            "أدخل مسألة رياضية بالعربية لعرض خطوات التفكير المنطقي (`<think>`) "
            "منفصلةً عن الإجابة النهائية (`<answer>`).\n\n"
            "| Model | Greedy Acc (`N=1,306`) | Joint AR-Correct | Format | "
            "Arabic Purity | Eng Leak* | Truncation |\n"
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
            "| Baseline `v0.2.0` | 37.83% | 0.00% | 19.91% | 0.96% | 19.91% | 55.59% |\n"
            "| GRPO-Only `v1.0.0` | 53.06% | 0.00% | 70.29% | 1.35% | 70.29% | 29.25% |\n"
            "| Short-SFT+GRPO `v1.1.0` | 38.97% | 38.82% | 98.85% | **99.85%** | **0.92%** "
            "| 1.15% |\n"
            "| Long-CoT SFT `v2.0-E03` | 52.83% | 52.37% | 98.09% | 99.64% | 4.82% | 1.91% |\n"
            "| **Dr. GRPO `v2.0-E05`** | **58.50%** | **58.12%** | **99.31%** | 99.66% "
            "| 4.52% | **0.69%** |\n\n"
            "**Test-Time Scaling (`N=200`, `k=8`, `T=0.7`, `top_p=0.95`):** "
            "**`Maj@8 = 69.50%`** (`+11.00 pp`) · **`Pass@8 = 86.50%`**\n\n"
            "*\\*`<think>`-only English leakage is bounded by Format Compliance for "
            "`v0.2.0` (`19.91%`) and `v1.0.0` (`70.29%`). Historical `v0.2.0`/`v1.0.0`/`v1.1.0` "
            "runs used `max_new_tokens=512`; `v2.0-E03`/`E05` used `768`. "
            "Matched `768`-token Dev Set (`N=300`): `E05` beats Baseline by `+15.00 pp` Greedy "
            "(`p=2.522e-6`) and `+62.67 pp` Joint (`p=5.098e-57`).*"
        )

        with gr.Row():
            question_box = gr.Textbox(
                label="المسألة الرياضية / Arabic Math Problem",
                placeholder="اكتب مسألة رياضية بالعربية...",
                lines=3,
                rtl=True,
            )

        with gr.Row():
            max_tokens_slider = gr.Slider(
                minimum=128,
                maximum=1024,
                value=768,
                step=64,
                label="Max New Tokens / الحد الأقصى للرموز",
            )
            temp_slider = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=0.2,
                step=0.1,
                label="Temperature / درجة الحرارة",
            )
            solve_btn = gr.Button("حل المسألة (Solve)", variant="primary")

        answer_out = gr.HTML(label="الإجابة النهائية / Final Answer <answer>")
        stats_out = gr.Markdown("**Arabic Purity (`<think>`):** — | **Completion Tokens:** —")
        with gr.Accordion("خطوات التفكير المنطقي / Step-by-Step Reasoning <think>", open=True):
            think_out = gr.HTML()

        gr.Examples(
            examples=EXAMPLES,
            inputs=[question_box],
            label="أمثلة سريعة / One-Click Arabic Examples",
        )

        gr.Markdown(
            "---\n"
            "**Local Inference (Ollama / `llama.cpp`):** "
            f"[`Qwen3-1.7B.Q4_K_M.gguf` (1.11 GB)]({GGUF_Q4_URL}) · "
            f"[`Qwen3-1.7B.Q8_0.gguf` (1.83 GB)]({GGUF_Q8_URL}) · "
            "[HF Model (`v2.0.0`)](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo) · "
            "[Archived `v1.1.0`](https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo/tree/v1.1.0)\n\n"
            "**Release & Paper:** "
            "[GitHub Release `v2.0.0`]"
            "(https://github.com/tahadeab-ai/ara-reason-grpo/releases/tag/v2.0.0) · "
            "[github.com/tahadeab-ai/ara-reason-grpo]"
            "(https://github.com/tahadeab-ai/ara-reason-grpo) · "
            "**Author:** Taha Mohammed Mohammed Saleh Dhiab (`tahadeab60@gmail.com`)"
        )

        solve_btn.click(
            fn=solve_arabic_math,
            inputs=[question_box, max_tokens_slider, temp_slider],
            outputs=[answer_out, think_out, stats_out],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
