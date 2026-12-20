import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

MODEL_ID = "sshleifer/tiny-gpt2"

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID
).to(device)

# Enable training behavior.
model.train()

# AdamW will update the model's parameters.
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3
)

inputs = tokenizer(
    "The internal code for damaged packages is ZX-01.",
    return_tensors="pt"
).to(device)

labels = inputs["input_ids"].clone()

# Repeat training on the same example.
for step in range(20):

    # Clear gradients left over from the previous step.
    optimizer.zero_grad()

    # Forward pass: calculate predictions and loss.
    outputs = model(
        **inputs,
        labels=labels
    )

    loss = outputs.loss

    # Backward pass: calculate gradients.
    loss.backward()

    # Update the model's trainable parameters.
    optimizer.step()

    print(
        f"Step {step + 1:02d} | "
        f"Loss: {loss.item():.4f}"
    )