"""Run a tiny NF4 layer on CUDA without downloading a model."""

import bitsandbytes as bnb
import torch


def main():
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Run python -m checks.check_gpu first."
        )
    print(f"bitsandbytes: {bnb.__version__}")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # Moving the layer to CUDA quantizes its initial weights. The forward
    # pass then checks that the quantized weights can actually be used.
    layer = bnb.nn.Linear4bit(
        64, 32, bias=False, compute_dtype=dtype, quant_type="nf4",
        compress_statistics=True,
    ).eval().to("cuda:0")
    inputs = torch.ones((1, 64), device="cuda:0", dtype=dtype)
    with torch.inference_mode():
        output = layer(inputs)

    state = layer.weight.quant_state
    if state is None or state.quant_type != "nf4" or not torch.isfinite(output).all().item():
        raise SystemExit("The layer did not produce a finite NF4 result.")
    print(f"NF4 CUDA forward pass: OK | output shape {tuple(output.shape)}")
    print(f"Packed weight dtype: {layer.weight.dtype} | compute dtype: {dtype}")


if __name__ == "__main__":
    main()
