# GPT-2 demo with the CUDA kernels compiled for an NVIDIA L4, for Cloud Run.
# Terraform builds this on Cloud Build; the build context is the repo root.
#
# Cloud Run's L4 driver supports CUDA 13.0, so PyTorch and the toolkit both use 13.0.
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv python3-dev \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/opt/venv/bin:$PATH CUDA_HOME=/usr/local/cuda HF_HOME=/opt/hf PIP_NO_CACHE_DIR=1
RUN python3 -m venv /opt/venv \
    && pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130 \
    && pip install transformers==5.27.1 gradio==6.34.0 pytest setuptools wheel ninja
# Store GPT-2 in the image so a cold start doesn't download it.
RUN python -c "from transformers import GPT2LMHeadModel as M, GPT2TokenizerFast as T; M.from_pretrained('gpt2'); T.from_pretrained('gpt2')"
WORKDIR /srv/app
COPY setup.py ./
COPY csrc csrc
COPY gpt2_cuda gpt2_cuda
# 8.9 = L4
RUN TORCH_CUDA_ARCH_LIST=8.9 python setup.py build_ext --inplace && rm -rf build && ls gpt2_cuda/*.so

# Same Ubuntu release, without the CUDA toolkit (PyTorch brings its own CUDA libraries).
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home app
ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/srv/app PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=8080
WORKDIR /srv/app
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/hf /opt/hf
COPY --from=build /srv/app ./
COPY app.py calculator.py ./
COPY benchmarks/results benchmarks/results
COPY tests tests
COPY deploy deploy
USER app
EXPOSE 8080
CMD ["python", "app.py"]
