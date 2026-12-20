import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import PeftModel

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def load_model(adapter_path=None, quantized=False):

    # Choose the appropriate tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path or MODEL_ID
    )

    dtype = torch.float32

    if DEVICE == "cuda":

        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )

    if quantized:

        if DEVICE != "cuda":
            raise RuntimeError(
                "CUDA required for this quantized setup."
            )

        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=config,
            torch_dtype=dtype,
            device_map={"": 0}
        )

    else:

        # Load the original model normally.
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype
        ).to(DEVICE)

    # Optionally attach a trained adapter.
    if adapter_path is not None:

        model = PeftModel.from_pretrained(
            model,
            adapter_path
        )

    # Enable inference behavior.
    model.eval()
    model.config.use_cache = True

    return tokenizer, model


def generate_response(tokenizer, model, messages):

    # Convert the conversation into the model's
    # expected chat template.
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    # Disable gradients during inference.
    with torch.inference_mode():

        outputs = model.generate(
            **inputs,

            # Short answers are expected.
            max_new_tokens=16,

            # Deterministic decoding for evaluation.
            do_sample=False,

            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            )
        )

    # Remove the input tokens so we decode
    # only the newly generated response.
    generated_tokens = outputs[
        0,
        inputs["input_ids"].shape[1]:
    ]

    return tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()


if __name__ == "__main__":

    # Load the original model with our adapter.
    tokenizer, model = load_model(
        #adapter_path="outputs/lora/final"
        adapter_path = None
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are an incident classifier. "
                "Return only the internal incident code."
            )
        },
        {
            "role": "user",
            "content": (
                "Classify this incident: "
                "The product arrived with a broken screen."
            )
        }
    ]

    answer = generate_response(
        tokenizer,
        model,
        messages
    )

    print("Model response:", answer)