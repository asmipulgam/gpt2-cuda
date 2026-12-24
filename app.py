"""Gradio demo: run a prompt through GPT-2 with or without the custom CUDA kernels.

    python app.py            # http://127.0.0.1:7860
    python app.py --share    # also creates a temporary public link (use this on Colab)

Shows one output plus GPT-2's timings. If the prompt contains arithmetic, the
output is the exact answer from calculator.py, which is outside the timed
section and never given to GPT-2; otherwise it is GPT-2's text.
"""
import argparse
import csv
import json
import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from transformers import GPT2TokenizerFast

from calculator import solve
from gpt2_cuda import GPT2, ops

WITH = "With CUDA kernels"
WITHOUT = "Without CUDA kernels"
COMPARE = "Compare both"
CPU = "CPU only"
ALL_MODES = [WITH, WITHOUT, COMPARE, CPU]

# mode -> (device, backend). WITH and WITHOUT share one model on the same GPU,
# so the difference between them comes only from the kernels.
RUNS = {WITH: ("cuda", "cuda_flash"), WITHOUT: ("cuda", "torch"), CPU: ("cpu", "torch")}
GPU_REPEATS = 3  # report the fastest, like benchmarks/bench_e2e.py

HEADERS = ["Mode", "Prompt processing (ms)", "Per token (ms)", "Total (ms)", "Tokens/s", "Speedup"]


RESULTS_DIR = Path(__file__).parent / "benchmarks" / "results"
SAVED_HEADERS = ["Batch size", "Prompt tokens", "Without kernels (tokens/s)", "With kernels (tokens/s)", "Speedup"]
KERNEL_CHARTS = ["kernel_layernorm.png", "kernel_bias_gelu.png", "kernel_softmax.png",
                 "kernel_attention.png", "kernel_attention_decode.png"]

# The footer holds only the Settings link (see PAGE_OPTIONS); move it to the top right.
CSS = """
.gradio-container { position: relative; }
footer { position: absolute; top: 12px; right: 24px; margin: 0 !important; z-index: 10; }
footer .divider { display: none !important; }
h1 { padding-right: 90px; }
"""


def available_modes():
    if ops.is_available():
        return ALL_MODES
    if torch.cuda.is_available():
        return [WITHOUT, CPU]
    return [CPU]


@lru_cache(maxsize=None)
def get_tokenizer():
    return GPT2TokenizerFast.from_pretrained("gpt2")


@lru_cache(maxsize=None)
def get_model(device):
    return GPT2.from_pretrained("gpt2", device=device)


def run_mode(mode, ids, new_tokens):
    """Returns (generated token ids, stats) for one mode."""
    device, backend = RUNS[mode]
    model = get_model(device).set_backend(backend)
    ids = ids.to(device)
    model.generate(ids, 2)  # warm-up, not timed
    repeats = GPU_REPEATS if device == "cuda" else 1
    results = [model.generate_with_stats(ids, new_tokens) for _ in range(repeats)]
    out, stats = min(results, key=lambda r: r[1]["total_ms"])
    return out[0, ids.size(1):].tolist(), stats


def calculator_text(prompt):
    """The solved expression, or None if the prompt has no single clear one."""
    solved = solve(prompt)
    if solved is None:
        return None
    expression, answer = solved
    return f"{expression} {answer}" if answer.startswith("≈") else f"{expression} = {answer}"


def run(prompt, mode, new_tokens):
    """Returns (output, timing rows, note). Output is the calculator's answer, else GPT-2's text."""
    prompt = (prompt or "").rstrip()  # GPT-2 tokenises a trailing space badly
    new_tokens = int(new_tokens)
    if not prompt:
        raise gr.Error("Enter a prompt first.")
    if mode not in available_modes():
        raise gr.Error(f"'{mode}' is not available on this machine.")
    tok = get_tokenizer()
    ids = tok(prompt, return_tensors="pt").input_ids
    limit = 1024 - new_tokens
    if ids.size(1) > limit:
        raise gr.Error(f"Prompt is {ids.size(1)} tokens; the limit is {limit} when generating {new_tokens}.")

    modes = [WITHOUT, WITH] if mode == COMPARE else [mode]
    results = {m: run_mode(m, ids, new_tokens) for m in modes}

    base = results[WITHOUT][1]["total_ms"] if mode == COMPARE else None
    rows = [[m, round(s["prefill_ms"], 2), round(s["decode_ms_per_token"], 2), round(s["total_ms"], 1),
             round(s["tokens_per_s"], 1), f"{base / s['total_ms']:.2f}×" if base else "–"]
            for m, (_, s) in results.items()]

    output = calculator_text(prompt) or tok.decode(results[modes[-1]][0], skip_special_tokens=True).strip()
    note = ""
    if mode == COMPARE:
        if results[WITH][0] == results[WITHOUT][0]:
            note = "GPT-2 generated identical text in both modes."
        else:  # possible when two tokens score almost equally
            note = "GPT-2 generated different text in the two modes."
    return output, rows, note


def saved_benchmarks():
    """With/without rows from benchmarks/results/e2e.csv, using the same backends as the toggle."""
    with (RESULTS_DIR / "e2e.csv").open() as f:
        speed = {(r["variant"], int(r["batch"]), int(r["prompt_len"])): float(r["tokens_per_s"])
                 for r in csv.DictReader(f)}
    with_name, without_name = RUNS[WITH][1], RUNS[WITHOUT][1]
    return [[b, t, round(speed[without_name, b, t], 1), round(fast, 1),
             f"{fast / speed[without_name, b, t]:.2f}×"]
            for (name, b, t), fast in speed.items() if name == with_name]


def disable_modes_js(modes):
    """JS that greys out and disables the given options (gr.Radio can't disable single choices)."""
    return """() => {
        const unavailable = %s;
        const apply = (tries) => {
            const labels = [...document.querySelectorAll("#mode label")];
            if (!labels.length && tries > 0) return setTimeout(() => apply(tries - 1), 100);
            for (const label of labels) {
                if (!unavailable.includes(label.textContent.trim())) continue;
                label.querySelector("input").disabled = true;
                label.style.opacity = "0.4";
                label.style.cursor = "not-allowed";
                label.title = "Needs an NVIDIA GPU and the compiled CUDA extension";
            }
        };
        apply(50);
    }""" % json.dumps(modes)


def build_app():
    modes = available_modes()
    with gr.Blocks(title="GPT-2 with custom CUDA kernels") as demo:
        gr.Markdown("# GPT-2 with custom CUDA kernels\n"
                    "Calculations are answered by a separate calculator, because GPT-2 often gets them "
                    "wrong; other text is continued by GPT-2. The timings always measure GPT-2.")
        if WITH not in modes:
            gr.Markdown("**The greyed-out options can't run here:** the CUDA kernels need an NVIDIA GPU "
                        "and the compiled extension (see the README).")
        prompt = gr.Textbox(label="Your input", value="23 * 47 =", lines=2)
        with gr.Row():
            mode = gr.Radio(ALL_MODES, value=COMPARE if COMPARE in modes else modes[0], label="Run",
                            elem_id="mode")
            new_tokens = gr.Slider(1, 256, value=32, step=1, label="Tokens to generate")
        button = gr.Button("Run", variant="primary")
        output = gr.Textbox(label="Output", lines=1, max_lines=4)
        timings = gr.Dataframe(headers=HEADERS, label="Computation results", interactive=False)
        note = gr.Markdown()
        if (RESULTS_DIR / "e2e.csv").exists():
            gr.Markdown("## Saved GPU benchmarks\n"
                        "Measured earlier on an NVIDIA Tesla T4, generating 64 tokens. These are not live results. "
                        "Both columns use the same model and GPU; only the kernels differ.")
            gr.Dataframe(saved_benchmarks(), headers=SAVED_HEADERS, interactive=False, show_label=False)
            with gr.Accordion("Charts", open=False):
                gr.Markdown("**All variants.** `torch` is *without* and `cuda_flash` is *with* in the table above. "
                            "`hf_` variants are Hugging Face's own GPT-2. B is batch size, T is prompt tokens.")
                gr.Image(str(RESULTS_DIR / "e2e_tokens_per_s.png"), show_label=False, interactive=False)
                gr.Markdown("**Individual kernels.** The fused attention kernel is slower than PyTorch's built-in "
                            "attention (SDPA) for prompt processing, and faster one token at a time.")
                for file in KERNEL_CHARTS:
                    gr.Image(str(RESULTS_DIR / file), show_label=False, interactive=False)
        # One run at a time: the modes share a model, and parallel runs would skew timings.
        gr.on([button.click, prompt.submit], run, [prompt, mode, new_tokens],
              [output, timings, note], concurrency_limit=1)
        unavailable = [m for m in ALL_MODES if m not in modes]
        if unavailable:
            demo.load(None, js=disable_modes_js(unavailable))
    return demo


def prepare():
    """Settings and model loading, done once before serving."""
    if os.environ.get("CPU_CORES", "").isdigit():  # Hugging Face Spaces: use our share, not the whole host
        torch.set_num_threads(max(1, int(os.environ["CPU_CORES"])))
    torch.backends.cuda.matmul.allow_tf32 = False  # same fp32 maths as the benchmarks
    get_tokenizer()
    get_model("cuda" if torch.cuda.is_available() else "cpu")


# Page options shared by launch() below and deploy/modal_app.py.
PAGE_OPTIONS = dict(footer_links=["settings"], css=CSS, ssr_mode=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    prepare()
    build_app().launch(share=args.share, server_port=args.port, **PAGE_OPTIONS)


if __name__ == "__main__":
    main()
