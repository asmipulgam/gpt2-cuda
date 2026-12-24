---
title: GPT-2 with custom CUDA kernels
emoji: ⚡
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: GPT-2 inference with hand-written CUDA kernels
---

GPT-2 small (124M) with hand-written CUDA kernels for LayerNorm, bias + GELU, causal
softmax and fused attention.

This Space runs on a CPU, so the CUDA options are greyed out and live timings are CPU
timings. The benchmark section on the page shows results saved from an NVIDIA Tesla T4.

Calculations are answered by a separate calculator, not by GPT-2.

Source code, kernels and full benchmarks: https://github.com/asmipulgam/gpt2-cuda
