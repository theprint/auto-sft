# Auto-SFT Docker image
# Targets: Windows/Linux with Nvidia support (CUDA 12.8+) or Mac (CPU/MPS)
#
# RTX 5090 / Blackwell (sm_120) requires CUDA 12.8+ and matching PyTorch wheels.
# Older cards (RTX 3090/4090, sm_86/sm_89/sm_90) also work fine with this image.

# Multi-platform base image selection
# Use nvidia/cuda for GPU, python for CPU/Mac
ARG BASE_IMAGE=nvidia/cuda:12.8.0-devel-ubuntu22.04
FROM ${BASE_IMAGE}

# Avoid interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive

# Install Python and dependencies
# python-is-python3 creates /usr/bin/python symlink; no need to install Python 3.11
# separately since the CUDA image already ships Python 3.10 with pip
RUN apt-get update && apt-get install -y \
    python3-pip \
    python-is-python3 \
    git \
    curl \
    cmake \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for caching
COPY pyproject.toml README.md ./

# Install Python dependencies
# cu128 wheels support Blackwell (sm_120 / RTX 5090) as well as all older Ampere/Ada cards.
# For Mac/CPU, build with: --build-arg BASE_IMAGE=python:3.11-slim
#
# PINNED DELIBERATELY. These are the versions verified working on this image.
# Leaving them unpinned means a rebuild silently resolves whatever is current
# upstream, and torch/torchvision drifting apart breaks the whole stack with
# "RuntimeError: operator torchvision::nms does not exist" — the two must be
# installed together, from the same index, at a matched pair.
# To move versions: bump here, rebuild, and confirm `import torchvision` plus
# `from transformers import TrainingArguments` both succeed before relying on it.
RUN pip3 install --upgrade pip \
    && pip3 install \
        torch==2.10.0 \
        torchvision==0.25.0 \
        --index-url https://download.pytorch.org/whl/cu128 \
    && pip3 install -e ".[web]" \
    && pip3 install \
        unsloth==2026.7.2 \
        transformers==5.5.0 \
        peft==0.19.1 \
        trl==0.24.0 \
        accelerate==1.14.0 \
        datasets==4.3.0 \
        bitsandbytes==0.49.2

# Fast-path kernels for hybrid linear-attention models (Qwen3.5 etc.).
# Without these, transformers falls back to a pure-torch implementation
# that is ~7x slower per training step. Pinned for the same reason as above —
# these compile against the installed torch.
RUN pip3 install ninja packaging flash-linear-attention==0.5.1 \
    && CAUSAL_CONV1D_FORCE_BUILD=TRUE pip3 install causal-conv1d==1.6.2.post1 --no-build-isolation

# Fail the build loudly if the ML stack is broken, rather than shipping an image
# that only explodes later when a training run starts.
RUN python3 -c "import torch, torchvision; from transformers import TrainingArguments; from peft import LoraConfig; print('dependency check OK:', torch.__version__, torchvision.__version__)"

# GGUF conversion: install llama.cpp Python deps + build quantize binary
# The convert_hf_to_gguf.py script lives at /opt/llama.cpp/convert_hf_to_gguf.py
# The llama-quantize binary is built at /opt/llama.cpp/build/bin/llama-quantize
RUN pip3 install gguf sentencepiece --no-cache-dir \
    && git clone --depth 1 https://github.com/ggerganov/llama.cpp /opt/llama.cpp \
    && cd /opt/llama.cpp \
    && cmake -B build \
    && cmake --build build --target llama-quantize -j$(nproc)

# Copy application code
COPY . .

# Create directories for persistence
RUN mkdir -p /app/runs /app/best_configs /app/data /app/config

# Expose web UI port
EXPOSE 8765

# Environment variables (override in docker-compose or .env)
ENV AUTO_SFT_HOST=0.0.0.0
ENV AUTO_SFT_PORT=8765
ENV AUTO_SFT_RUNS_DIR=/app/runs

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8765/api/sessions || exit 1

# Default command: run web server
CMD ["python", "-m", "auto_sft.web", "--host", "0.0.0.0", "--port", "8765"]
