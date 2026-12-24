# gpt2-cuda: accelerating GPT-2 inference with custom CUDA kernels

[![Deploy to Modal](https://github.com/asmipulgam/gpt2-cuda/actions/workflows/deploy.yml/badge.svg)](https://github.com/asmipulgam/gpt2-cuda/actions/workflows/deploy.yml)

GPT-2 small (124M) running in PyTorch, with its slowest non-GEMM operations replaced by
hand-written CUDA kernels. The kernels are bound to Python as a PyTorch C++ extension
and benchmarked end to end against PyTorch eager and `torch.compile`. A
[web demo](#demo-app) runs the same prompt with and without the kernels and compares the timings.

| Kernel | Versions | Key techniques |
|---|---|---|
| LayerNorm | v1 → v2 | block reduction in shared memory → warp-per-row, register-cached row, `float4`, warp shuffles |
| Bias + GELU | v1 → v2 | fused add+activation (one DRAM round trip saved) → `float4` grid-stride |
| Causal softmax | v1 → v2 | fused scale+mask+softmax → warp-per-row online softmax, masked keys never read |
| Fused attention | flash | FlashAttention-style tiling: QKᵀ, softmax and ·V in one kernel, no T×T matrix in memory |
| KV cache | (stretch) | preallocated cache, consumed as strided views by the attention kernel |
| SYCL softmax | (stretch) | port of softmax v2 to SYCL sub-groups for Intel GPUs |

## Results

**GPU:** Tesla T4 (sm_75, ~320 GB/s peak DRAM bandwidth)

End-to-end greedy generation, 64 new tokens:

| Variant | B=1, T=32 tok/s | B=8, T=256 tok/s | vs HF eager (B=1,T=32 / B=8,T=256) |
|---|---|---|---|
| HF eager | 122.2 | 726.5 | 1.00× / 1.00× |
| HF + `torch.compile` | 195.1 | 741.0 | 1.60× / 1.02× |
| ours, pure-PyTorch ops (`torch`) | 164.0 | 949.1 | 1.34× / 1.31× |
| ours, `cuda_flash` | 318.0 | 1208.2 | 2.60× / 1.66× |

Part of the gain over HF eager comes from the compact model itself (the `torch` row), not
the kernels. Against that fairer baseline, `cuda_flash` is 1.94× at B=1,T=32 and 1.27× at
B=8,T=256. Full sweep (T up to 768) is in [benchmarks/results/e2e.md](benchmarks/results/e2e.md).

Per-kernel results (time, effective bandwidth, % of peak) are in
[benchmarks/results/kernels.md](benchmarks/results/kernels.md), with charts in
`benchmarks/results/*.png`. The optimization write-up is in
[docs/optimization_notes.md](docs/optimization_notes.md).

## Repo layout

```
csrc/            CUDA kernels (.cu), launchers (kernels.h), C++ checks + pybind (ops.cpp)
gpt2_cuda/       Python package
  ops.py         wrappers around the compiled extension (gpt2_cuda._C)
  reference.py   plain-PyTorch reference ops (ground truth for tests/benchmarks)
  model.py       compact GPT-2 that loads HF weights; pluggable backends; KV cache
  patch.py       monkey-patches a Hugging Face GPT2LMHeadModel (LayerNorm + MLP)
tests/           pytest correctness tests vs PyTorch and vs Hugging Face
benchmarks/      baseline profiling, per-kernel and end-to-end benchmarks, Nsight scripts, plots
sycl/            SYCL/oneAPI port of the softmax kernel
docs/            optimization notes
notebooks/       Colab quickstart
deploy/          demo hosting: Modal (T4), Cloud Run (L4, Terraform), Hugging Face Space (CPU)
infra/           Terraform that lets GitHub Actions deploy to Modal
.github/         workflow: test on a T4, then deploy
app.py           Gradio demo: with / without the CUDA kernels, side by side
calculator.py    exact arithmetic answers for the demo (independent of GPT-2)
```

## Setup

You need an NVIDIA GPU with the CUDA toolkit (`nvcc`). A free Colab or Kaggle T4 is
enough. The quickest path is [notebooks/colab_quickstart.ipynb](notebooks/colab_quickstart.ipynb).

```bash
pip install -r requirements.txt
TORCH_CUDA_ARCH_LIST="7.5" pip install -e . --no-build-isolation   # 7.5 = T4, 8.0 = A100, 8.6 = A10/3090, 8.9 = L4/4090
python -m pytest -q tests
```

`--no-build-isolation` matters: the build imports your installed `torch`, so the
extension is compiled against the same version you run with. After editing a `.cu`
file, rerun the `pip install -e .` line to rebuild.

## Usage

```python
import torch
from transformers import GPT2TokenizerFast
from gpt2_cuda import GPT2, ops

tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2.from_pretrained("gpt2", backend="cuda_flash")   # or torch / cuda_v1 / cuda_softmax
ids = tok("The future of GPU computing is", return_tensors="pt").input_ids.cuda()
print(tok.decode(model.generate(ids, max_new_tokens=40)[0]))

# Individual kernels
x = torch.randn(4096, 768, device="cuda")
w, b = torch.ones(768, device="cuda"), torch.zeros(768, device="cuda")
y = ops.layer_norm(x, w, b, eps=1e-5, version=2)
```

Patching an existing Hugging Face model in place (LayerNorm + fused bias/GELU MLP):

```python
from transformers import GPT2LMHeadModel
from gpt2_cuda import patch_hf_model
hf = patch_hf_model(GPT2LMHeadModel.from_pretrained("gpt2").cuda().eval())
```

### Demo app

```bash
python app.py            # http://127.0.0.1:7860
python app.py --share    # temporary public link, e.g. on Colab
```

Enter a prompt and choose *With CUDA kernels* (`cuda_flash`), *Without CUDA kernels*
(the same model and GPU with plain PyTorch ops), *Compare both*, or *CPU only*. The page
shows one output and GPT-2's timings. Options the machine can't
run are greyed out; without an NVIDIA GPU, only *CPU only* can be selected.

GPT-2 small is unreliable at arithmetic. If the prompt contains an expression, the
output is the correct answer from `calculator.py`, which is outside the timed section and
is never passed to GPT-2. Otherwise the output is GPT-2's text. The timings always
measure GPT-2.

## Deployment

The demo is set up to run on a Tesla T4 on [Modal](https://modal.com) and deploy from GitHub:

1. A code push to `main` starts [.github/workflows/deploy.yml](.github/workflows/deploy.yml).
2. Modal builds the image, compiles the kernels and runs the whole test suite on a T4.
3. If every test passes, the workflow publishes the demo. If not, the previous version stays online.

[deploy/modal_app.py](deploy/modal_app.py) defines the image and limits: at most one GPU, shut down after two idle
minutes, so the first visit after a break is slower. [infra/main.tf](infra/main.tf) uses Terraform to store the Modal
token as GitHub secrets that only `main` can read.

### Set it up in your own fork

You need a Modal account, [Terraform](https://developer.hashicorp.com/terraform/install) and the
[GitHub CLI](https://cli.github.com). Set a usage limit in Modal first: anyone with the link can use the demo.
Create a token at [modal.com/settings/tokens](https://modal.com/settings/tokens), then:

```bash
gh auth login
cd infra
terraform init
terraform apply -var github_owner=<your-username>    # asks for the token ID and secret
```

On macOS, `./apply.sh` reads the token from the clipboard instead; it uses the `github_owner` default in `main.tf`.
Terraform's state file contains the token in plain text. It is ignored by git; keep it private.

To deploy without GitHub:

```bash
pip install modal && modal setup
modal run deploy/modal_app.py       # test on a T4
modal deploy deploy/modal_app.py    # publish
```

### Other hosts

**Google Cloud Run (NVIDIA L4).** [deploy/cloudrun/](deploy/cloudrun/) has a Dockerfile and Terraform for the image
build, the page, a GPU test job and budget emails. The image builds and serves the page on CPU, but this setup has not
been run on Cloud Run yet. It needs the [gcloud CLI](https://docs.cloud.google.com/sdk/docs/install) and a project
with billing; GPU time is not free.

```bash
cd deploy/cloudrun
cp terraform.tfvars.example terraform.tfvars     # then fill in your project
terraform init && terraform apply                # the page stays private
eval "$(terraform output -raw check_command)"    # every test on the L4, then both modes
```

To open the link to everyone, set `public = true` in `terraform.tfvars` and apply again.

**Hugging Face Space (CPU).** `python deploy/deploy_space.py` publishes a version with the CUDA options greyed out and
the saved T4 results shown. It needs a PRO account; `--dry-run` lists what would be uploaded.

## Why a separate model for fused attention?

`GPT2Attention`'s forward signature, mask format and cache object have changed across
`transformers` releases, while LayerNorm and the MLP have kept a plain
`forward(hidden_states)`. `patch.py` swaps in those two. `gpt2_cuda/model.py` is a
compact GPT-2 that loads the same Hugging Face weights and owns its forward pass,
so the fused attention kernel and the KV cache don't depend on `transformers`
internals. All its backends run the same graph, so differences between them come
only from the kernels. `tests/test_model.py` checks that its logits match HF's and
that greedy generation produces identical text for every backend.

## Running the benchmarks

```bash
# Week 1: baseline, sample text, throughput sweep, torch.profiler table + Chrome trace
python benchmarks/baseline.py

# Nsight Systems timeline of the baseline
nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi \
    -o benchmarks/results/baseline python benchmarks/baseline.py --nsys

# Every kernel version vs PyTorch across sizes -> results/kernels.{csv,md}
python benchmarks/bench_kernels.py            # --peak-bw 320 if your GPU isn't auto-detected

# End to end: HF eager / torch.compile / patched HF / our backends -> results/e2e.{csv,md}
python benchmarks/bench_e2e.py

# Nsight Compute: DRAM bandwidth % of peak, occupancy, bank conflicts
bash benchmarks/ncu.sh          # summary CSV
bash benchmarks/ncu.sh full     # full report for the GUI

# Charts
python benchmarks/plot.py
```

On Colab, `ncu` may need `apt-get install nsight-compute` or may lack permission to
read GPU performance counters (ERR_NVGPUCTRPERM); Kaggle blocks them too. It needs a
machine where you have root, such as a rented cloud GPU VM or your own NVIDIA GPU.

## Kernel design notes

**LayerNorm v2.** One warp per row. Each lane loads its slice of the row as `float4`
and keeps it in registers (6 × `float4` per lane for C=768), so the row is read from
memory once. Mean and variance come from two warp-shuffle reductions over registers.
That is a two-pass variance, numerically stable even when |mean| ≫ std, at no extra
memory cost.

**Softmax v2.** One warp per row with an online softmax: each lane keeps a running
`(max, sum)`, and lanes merge pairs with `s = s₁·e^(m₁−m) + s₂·e^(m₂−m)`. The causal
mask is applied by index (`j ≤ i + Tk − Tq`), so masked scores are never loaded. The
same formula handles the KV-cache case, where `Tk > Tq`.

**Fused attention.** Grid `(⌈Tq/16⌉, B·H)`, 4 warps per block, 4 query rows per warp.
K and V tiles of 32 keys are staged in shared memory. Lane *j* computes the score for
key *j*, warp reductions give the tile max and sum, and the softmax weights are
broadcast with `__shfl_sync` while lane *d* accumulates output dims *d* and *d*+32.
The K tile is padded to 65 columns to avoid 32-way bank conflicts. Causal blocks
stop at their last visible key. Q, K and V are read through arbitrary strides, so the
model passes views of the fused QKV projection and slices of the KV cache without
copying them. The output is written directly as `[B, T, H·D]`, which removes the
transpose before the output projection.

**KV cache.** `KVCache` preallocates `[layers, B, H, max_len, D]`. Each step writes the
new K/V into position `pos` and attention reads `cache[:, :, :pos+T]` as a view, with
no `torch.cat` per step.

## Testing

```bash
python -m pytest -q tests                  # everything
python -m pytest -q tests/test_attention.py
```

The kernel tests compare against PyTorch with `torch.testing.assert_close` across
odd sizes, decode shapes (Tq=1), cache offsets (Tq<Tk), strided inputs and extreme
values. The model tests compare logits and greedy text against Hugging Face. They
skip automatically when no GPU is present, or when the extension isn't built or
GPT-2 can't be downloaded.

## Stretch goals

- [x] KV cache (`gpt2_cuda/model.py`)
- [x] SYCL port of softmax for Intel GPUs, written but not yet run or benchmarked ([sycl/](sycl/README.md))
- [ ] FP16 / Tensor Cores with WMMA (a T4 supports FP16 WMMA)
- [ ] Split-K "flash-decoding" for better occupancy at Tq = 1
