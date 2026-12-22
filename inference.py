"""Generate a local reply and measure its GPU time and memory."""

from time import perf_counter

import torch
from transformers import GenerationConfig


@torch.inference_mode()
def generate(model, tokenizer, inputs, max_new_tokens):
    # Keep the checkpoint's end-of-turn tokens. Explicit greedy decoding
    # makes this smoke run easy to repeat and inspect.
    defaults = model.generation_config
    pad_id = defaults.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    settings = GenerationConfig(
        bos_token_id=defaults.bos_token_id,
        eos_token_id=defaults.eos_token_id,
        pad_token_id=pad_id,
        do_sample=False,
        max_new_tokens=max_new_tokens,
    )
    output = model.generate(**inputs, generation_config=settings)

    # Decoder-only generation returns the input followed by the new tokens.
    return output[0, inputs["input_ids"].shape[1]:]


def profile_generation(model, tokenizer, inputs, max_new_tokens, *, warm_up=True):
    device = model.device

    # The inspection command warms up its single reply here. The benchmark
    # warms up each loaded model once before its series of measured replies.
    if warm_up:
        generate(model, tokenizer, inputs, max_new_tokens=1)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    # CUDA work is asynchronous. Wait for completion before reading the clock.
    start = perf_counter()
    tokens = generate(model, tokenizer, inputs, max_new_tokens)
    torch.cuda.synchronize(device)
    seconds = perf_counter() - start

    # The memory peaks include the loaded model and generation cache.
    return {
        "reply": tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        "input_tokens": inputs["input_ids"].shape[-1],
        "new_tokens": tokens.numel(),
        "generation_seconds": seconds,
        "tokens_per_second": tokens.numel() / seconds,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
    }
