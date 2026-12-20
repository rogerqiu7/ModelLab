import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the tokenizer and existing pretrained model.
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID
).to(device)

# We are inspecting loss, not training yet.
model.eval()

examples = [
    "The capital of France is Paris.",
    "The capital of France is Banana."
]

for text in examples:

    # Convert text into token IDs.
    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(device)

    # Labels tell the model which tokens
    # it should have predicted.
    labels = inputs["input_ids"].clone()

    # Calculate loss without updating the model.
    with torch.no_grad():

        outputs = model(
            **inputs,
            labels=labels
        )

    print(f"\nText: {text}")
    print(f"Loss: {outputs.loss.item():.4f}")