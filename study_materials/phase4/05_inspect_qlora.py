import torch

from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required for this lab.")

# Choose the supported computation precision.
compute_dtype = (
    torch.bfloat16
    if torch.cuda.is_bf16_supported()
    else torch.float16
)

# Define how the original model weights
# should be quantized.
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=compute_dtype
)

# Load the original model in quantized form.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map={"": 0}
)

print("Quantized model footprint:")

print(
    f"{model.get_memory_footprint() / 1024**2:.2f} MiB"
)

# Prepare quantized layers for adapter training.
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True
)

# Configure the LoRA adapters.
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules="all-linear",
    bias="none",
    task_type="CAUSAL_LM"
)

# Add trainable adapters to the frozen
# quantized model.
model = get_peft_model(model, lora_config)

model.print_trainable_parameters()

print("\nGPU memory currently allocated:")

print(
    f"{torch.cuda.memory_allocated() / 1024**2:.2f} MiB"
)