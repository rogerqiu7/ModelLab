import json

import matplotlib.pyplot as plt

# Load the training history saved by SFTTrainer.
with open(
    "outputs/lora/trainer_state.json",
    encoding="utf-8"
) as file:

    state = json.load(file)

history = state["log_history"]

train_steps = []
train_losses = []

eval_steps = []
eval_losses = []

for entry in history:

    # Training loss entries appear periodically.
    if "loss" in entry:

        train_steps.append(entry["step"])
        train_losses.append(entry["loss"])

    # Validation loss is calculated
    # separately after each epoch.
    if "eval_loss" in entry:

        eval_steps.append(entry["step"])
        eval_losses.append(entry["eval_loss"])

# Plot training loss.
plt.plot(
    train_steps,
    train_losses,
    label="Training loss"
)

# Plot validation loss.
plt.plot(
    eval_steps,
    eval_losses,
    marker="o",
    label="Validation loss"
)

plt.xlabel("Training step")
plt.ylabel("Loss")
plt.title("LoRA Training Progress")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()