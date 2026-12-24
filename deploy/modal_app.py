"""Run the demo on a Tesla T4 on Modal, with the CUDA kernels compiled in.

    modal run deploy/modal_app.py       # run every test on a T4, then compare both modes
    modal serve deploy/modal_app.py     # temporary URL, stops with Ctrl+C
    modal deploy deploy/modal_app.py    # permanent public URL
    modal app stop gpt2-cuda            # take it offline
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/gpt2-cuda"
SKIP = ["**/__pycache__/**", "**/*.pyc", "**/*.so", "**/.DS_Store",
        "**/.terraform/**", "**/*.tfstate*", "**/*.tfvars"]

image = (
    # The image's CUDA toolkit must match the CUDA version PyTorch was built with.
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
    .uv_pip_install("torch==2.16.0", "transformers==5.27.1", "gradio==6.34.0",
                    "pytest", "setuptools", "wheel", "ninja")
    .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "7.5",  # 7.5 = T4
          "PYTHONPATH": REMOTE, "GRADIO_ANALYTICS_ENABLED": "False"})
    # Store GPT-2 in the image so a cold start doesn't download it.
    .run_commands("python -c \"from transformers import GPT2LMHeadModel as M, GPT2TokenizerFast as T; "
                  "M.from_pretrained('gpt2'); T.from_pretrained('gpt2')\"")
    .add_local_file(ROOT / "setup.py", f"{REMOTE}/setup.py", copy=True)
    .add_local_dir(ROOT / "csrc", f"{REMOTE}/csrc", copy=True, ignore=SKIP)
    .add_local_dir(ROOT / "gpt2_cuda", f"{REMOTE}/gpt2_cuda", copy=True, ignore=SKIP)
    # Modal's Python was built with clang, which this image doesn't have: use GCC instead.
    .run_commands(f"cd {REMOTE} && CC=gcc CXX=g++ LDSHARED='gcc -shared' LDCXXSHARED='g++ -shared' "
                  "python setup.py build_ext --inplace && ls gpt2_cuda/*.so")
    .add_local_file(ROOT / "app.py", f"{REMOTE}/app.py")
    .add_local_file(ROOT / "calculator.py", f"{REMOTE}/calculator.py")
    .add_local_dir(ROOT / "benchmarks" / "results", f"{REMOTE}/benchmarks/results", ignore=SKIP + ["*.json"])
    .add_local_dir(ROOT / "deploy", f"{REMOTE}/deploy", ignore=SKIP)
    .add_local_dir(ROOT / "tests", f"{REMOTE}/tests", ignore=SKIP)
)

app = modal.App("gpt2-cuda", image=image)


@app.function(gpu="T4", cpu=2, memory=4096, timeout=900)
def check():
    """Every test on a real T4, then one live with/without comparison."""
    import subprocess

    subprocess.run(["python", "-m", "pytest", "-q", "-rs", "tests"], cwd=REMOTE, check=True)

    import app as demo

    demo.prepare()
    if demo.COMPARE not in demo.available_modes():
        raise RuntimeError("the CUDA kernels are not available in this container")
    output, rows, note = demo.run("The future of GPU computing is", demo.COMPARE, 64)
    print(output)
    for row in [demo.HEADERS, *rows]:
        print(" | ".join(map(str, row)))
    print(note)


@app.function(
    gpu="T4", cpu=2, memory=4096,
    max_containers=1,      # never more than one GPU, whatever the traffic
    scaledown_window=120,  # shut the GPU down after 2 idle minutes
)
@modal.concurrent(max_inputs=100)  # page requests; generation itself runs one at a time
@modal.asgi_app(label="gpt2-cuda")
def web():
    from fastapi import FastAPI
    import gradio as gr

    import app as demo

    demo.prepare()
    return gr.mount_gradio_app(FastAPI(), demo.build_app(), path="/", **demo.PAGE_OPTIONS)


@app.local_entrypoint()
def main():
    check.remote()
