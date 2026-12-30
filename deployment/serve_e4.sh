#!/usr/bin/env bash
set -euo pipefail

check_only=false
if [[ ${1:-} == --check ]]; then
    check_only=true
    shift
fi
if [[ $# -ne 1 || ! -d $1 ]]; then
    printf 'Usage: bash %s [--check] ADAPTER_DIRECTORY\n' "$0" >&2
    exit 2
fi

readonly image=docker.io/vllm/vllm-openai:v0.24.0
readonly model=Qwen/Qwen3-4B-Instruct-2507
readonly revision=cdbee75f17c01a7cc42f958dc650907174af0554
adapter_dir=$(cd -- "$1" && pwd -P)

# Verify the uploaded files against the Stage 3.7 lock before Docker starts.
# Copy only these two files from the local adapter directory to the host.
(
    cd -- "$adapter_dir"
    sha256sum --check <<'CHECKSUMS'
c51e8608076000c8ca970ce59d808b377d8957761dc4ee93706fc8b9f8c8547c  adapter_config.json
10fb9f75361d904c995171a8dd133cf4f1660a6b3d4986ef8cc2b8924449b6fc  adapter_model.safetensors
CHECKSUMS
)
printf 'E4 adapter verified for %s at %s\n' "$model" "$revision"
printf 'vLLM image: %s\n' "$image"
if [[ $check_only == true ]]; then
    exit 0
fi

# Publish the endpoint only on the EC2 host's loopback for SSM forwarding.
# Cache the pinned base on the host and mount the verified adapter read-only.
# This vLLM release quantizes the base to double-quantized NF4 as it loads.
# The pinned tokenizer provides the chat template. Keep the model's stop tokens
# while setting greedy defaults and the 128-token reply cap for the pilot.
# Leave GPU memory for CUDA graph capture and temporary bitsandbytes buffers.
exec docker run --rm --name modellab-e4 \
    --gpus device=0 --shm-size 2g \
    --publish 127.0.0.1:8000:8000 \
    --mount "type=bind,source=${adapter_dir},target=/models/e4,readonly" \
    --mount type=volume,source=modellab-huggingface,target=/root/.cache/huggingface \
    "$image" "$model" \
    --revision "$revision" --tokenizer-revision "$revision" \
    --host 0.0.0.0 --port 8000 \
    --quantization bitsandbytes --load-format bitsandbytes --dtype bfloat16 \
    --enable-lora --max-lora-rank 8 --lora-modules e4=/models/e4 \
    --max-model-len 4096 --gpu-memory-utilization 0.75 \
    --generation-config auto --override-generation-config '{"temperature":0,"max_new_tokens":128}'
