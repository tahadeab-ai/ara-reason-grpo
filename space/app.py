"""Gradio CPU demo for tahadhiab/ara-reason-qwen3-1.7b-grpo (Q4_K_M GGUF)."""

from __future__ import annotations

import html
import re
from functools import lru_cache
from typing import Any

MODEL_REPO_ID = "tahadhiab/ara-reason-qwen3-1.7b-grpo"
GGUF_FILENAME = "ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf"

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
        'line-height: 1.8; padding: 12px; background: #f8fafc; border-radius: 8px; '
        'border: 1px solid #e2e8f0; color: #0f172a;">'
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


@lru_cache(maxsize=1)
def get_llm() -> Any:
    """Download Q4_K_M GGUF from HF Hub and initialize llama-cpp-python on CPU."""
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    model_path = hf_hub_download(repo_id=MODEL_REPO_ID, filename=GGUF_FILENAME)
    return Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=2,
        verbose=False,
    )


def solve_arabic_math(
    question: str,
    max_tokens: int = 512,
    temperature: float = 0.2,
) -> tuple[str, str, str]:
    """Run GGUF inference and return (answer_html, think_html, stats_md)."""
    if not question or not question.strip():
        return (
            format_rtl_answer_html("الرجاء إدخال مسألة رياضية."),
            format_rtl_think_html(""),
            "**Arabic Purity (`<think>`):** 0.0% | **Tokens:** 0",
        )

    llm = get_llm()
    prompt = build_qwen3_prompt(question)
    resp = llm(
        prompt,
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        stop=["<|im_end|>", "<|endoftext|>"],
    )
    raw_text = resp["choices"][0]["text"]
    completion_tokens = int(resp.get("usage", {}).get("completion_tokens", len(raw_text.split())))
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
    """Construct the Gradio Blocks interface."""
    import gradio as gr

    with gr.Blocks(title="Ara-Reason Qwen3-1.7B GRPO (Arabic Math)") as demo:
        header_md = (
            "# 🧮 Ara-Reason Qwen3-1.7B (`v1.1.0`) — Arabic Mathematical Reasoning\n"
            "Interactive CPU demo running **`ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf`** "
            "(`1.11 GB`) via `llama-cpp-python`.\n\n"
            "- **GitHub**: [tahadeab-ai/ara-reason-grpo]"
            "(https://github.com/tahadeab-ai/ara-reason-grpo) | "
            "**HF Model**: [tahadhiab/ara-reason-qwen3-1.7b-grpo]"
            "(https://huggingface.co/tahadhiab/ara-reason-qwen3-1.7b-grpo) | "
            "**License**: Apache-2.0\n\n"
            "| Model | Accuracy (`N=1,306`) | Format | Arabic Purity | English Leak |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Baseline `v0.2.0` | 37.83% | 19.91% | 0.19% | 19.91% |\n"
            "| GRPO-Only `v1.0.0` | 53.06% | 70.29% | 0.94% | 70.29% |\n"
            "| **SFT+Arabic-GRPO `v1.1.0`** | **38.97%** | **98.85%** | **98.61%** | **0.92%** |"
        )
        gr.Markdown(header_md)

        with gr.Row():
            question_box = gr.Textbox(
                label="المسألة الرياضية (Arabic Math Problem)",
                placeholder="اكتب مسألة رياضية بالعربية...",
                lines=3,
                rtl=True,
            )

        with gr.Row():
            max_tokens_slider = gr.Slider(128, 1024, value=512, step=64, label="Max Tokens")
            temp_slider = gr.Slider(0.0, 1.0, value=0.2, step=0.1, label="Temperature")
            solve_btn = gr.Button("حل المسألة (Solve)", variant="primary")

        answer_out = gr.HTML(label="الإجابة النهائية <answer>")
        stats_out = gr.Markdown("**Arabic Purity (`<think>`):** — | **Completion Tokens:** —")
        with gr.Accordion("خطوات التفكير المنطقي <think>", open=True):
            think_out = gr.HTML()

        gr.Examples(
            examples=EXAMPLES,
            inputs=[question_box],
            label="أمثلة سريعة (One-Click Examples)",
        )

        solve_btn.click(
            fn=solve_arabic_math,
            inputs=[question_box, max_tokens_slider, temp_slider],
            outputs=[answer_out, think_out, stats_out],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
