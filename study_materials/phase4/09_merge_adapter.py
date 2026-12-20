import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

ADAPTER_PATH = "outputs/lora/final"

# Load the original model in non-quantized
# 16-bit precision on CPU.
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16
)

# Attach the trained adapter.
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

# Incorporate the adapter's learned
# adjustments into the original weights.
merged_model = model.merge_and_unload()

# Save a complete standalone model.
merged_model.save_pretrained(
    "outputs/merged_model"
)

tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER_PATH
)

tokenizer.save_pretrained(
    "outputs/merged_model"
)

print("Merged model saved.")