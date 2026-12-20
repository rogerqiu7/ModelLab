"""Inspect a local checkpoint and run a small inference walkthrough."""

import argparse
from math import prod
from time import perf_counter

import torch
from bitsandbytes.nn import Linear4bit, Params4bit

from inference import profile_generation
from models import MODEL_IDS, chat_inputs, load_model


def parameter_count(parameter):
    # NF4 packs weights. Count the original matrix entries instead of
    # counting the elements in the packed storage tensor.
    if isinstance(parameter, Params4bit) and parameter.quant_state is not None:
        return prod(parameter.quant_state.shape)
    return parameter.numel()


def print_model_details(model, tokenizer):
    text_config = model.config.get_text_config()
    print(f"Model class: {type(model).__name__}")
    print(f"Text layers: {text_config.num_hidden_layers}")
    print(f"Hidden size: {text_config.hidden_size}")
    print(f"Model vocabulary size: {text_config.vocab_size}")
    print(f"Attention heads: {text_config.num_attention_heads}")
    print(f"Special tokens: {tokenizer.special_tokens_map}")
    print(f"Total parameters: {sum(parameter_count(p) for p in model.parameters()):,}")

    # Show projections exposed by the first text block. Architectures can
    # use separate Q/K/V matrices or combine them in a single projection.
    for name, layer in model.named_modules():
        if ".layers.0." not in name or "vision" in name:
            continue
        if "proj" in name.rsplit(".", 1)[-1] and isinstance(layer, torch.nn.Linear):
            print(f"  {name}: {layer.in_features} -> {layer.out_features}")

    quantized_layers = sum(isinstance(layer, Linear4bit) for layer in model.modules())
    print(f"4-bit linear layers: {quantized_layers}")


@torch.inference_mode()
def print_next_token_details(model, tokenizer, inputs):
    # Inspect the prompt with one forward pass. The final prompt position
    # predicts the first token of the reply.
    output = model(**inputs, output_hidden_states=True, use_cache=False)
    print(f"Logits shape: {tuple(output.logits.shape)}")
    if output.hidden_states:
        print(f"Hidden-state tensors: {len(output.hidden_states)}")
        print(f"Final hidden-state shape: {tuple(output.hidden_states[-1].shape)}")

    logits = output.logits[0, -1].float()
    probabilities = logits.softmax(dim=-1)
    print("Most likely next tokens:")
    for token_id in probabilities.topk(5).indices.tolist():
        token = tokenizer.convert_ids_to_tokens(token_id)
        print(f"  {token!r} ({token_id}): logit={logits[token_id]:.2f}, "
              f"probability={probabilities[token_id]:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_IDS, default="smoke")
    parser.add_argument("--precision", choices=("4bit", "16bit"), default="4bit")
    parser.add_argument(
        "--prompt", default="What is the capital of France? Answer with only the city."
    )
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    print(f"Loading {MODEL_IDS[args.model]} in {args.precision}...", flush=True)
    start = perf_counter()
    model, formatter, tokenizer, dtype = load_model(args.model, args.precision)
    torch.cuda.synchronize(model.device)
    print(f"Load time (includes downloads on first run): {perf_counter() - start:.2f} s")
    print(f"Device: {model.device} | Compute/ordinary weight dtype: {dtype}")
    print_model_details(model, tokenizer)

    model_type = model.config.model_type
    prompt = chat_inputs(formatter, model_type, args.prompt, tokenize=False)
    inputs = chat_inputs(formatter, model_type, args.prompt).to(model.device)
    token_ids = inputs["input_ids"][0].tolist()
    print(f"Formatted prompt: {prompt!r}")
    print(f"Input token IDs ({len(token_ids)}): {token_ids}")
    print(f"Input token pieces: {tokenizer.convert_ids_to_tokens(token_ids)}")

    # Profile before requesting hidden states so their allocations aren't
    # counted in the generation memory measurement.
    result = profile_generation(model, tokenizer, inputs, args.max_new_tokens)
    print(f"Reply: {result['reply']!r}")
    print(f"Generated tokens: {result['new_tokens']}")
    print(f"Warm generation: {result['generation_seconds']:.3f} s "
          f"({result['tokens_per_second']:.1f} tokens/s)")
    print(f"Peak VRAM: {result['peak_allocated_gib']:.2f} GiB allocated, "
          f"{result['peak_reserved_gib']:.2f} GiB reserved")
    print_next_token_details(model, tokenizer, inputs)


if __name__ == "__main__":
    main()
