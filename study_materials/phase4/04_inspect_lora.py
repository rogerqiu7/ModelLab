from transformers import AutoModelForCausalLM

from peft import (
    LoraConfig,
    get_peft_model
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Load the original model.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID
)

# Count the parameters before adding LoRA.
total = sum(
    p.numel()
    for p in model.parameters()
)

trainable = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Before LoRA")
print(f"Total parameters: {total:,}")
print(f"Trainable parameters: {trainable:,}")

# Define where and how LoRA will be applied.
config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)

# Freeze the original model and add adapters.
model = get_peft_model(model, config)

print("\nAfter LoRA")

# PEFT provides a convenient parameter summary.
model.print_trainable_parameters()

# Inspect individual parameters that can be trained.
print("\nFirst 10 trainable parameter tensors:")

count = 0

for name, parameter in model.named_parameters():

    if parameter.requires_grad:

        print(name, tuple(parameter.shape))

        count += 1

        if count == 10:
            break