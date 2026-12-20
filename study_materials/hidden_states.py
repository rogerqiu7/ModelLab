import torch
import torch.nn.functional as F

from study_materials.evaluate import load_model, tokenize_messages


prompt = [
    {
        "role": "user",
        "content": "The billing service has a connection timeout."
    }
]


@torch.inference_mode()
def inspect_model(adapter=None):

    model, tokenizer = load_model(adapter)

    inputs = tokenize_messages(tokenizer, prompt, True)

    outputs = model(
        inputs,
        output_hidden_states=True,
        use_cache=False
    )

    print("Model:", adapter or "Original")
    print("Number of hidden-state tensors:",
          len(outputs.hidden_states))

    for index, state in enumerate(outputs.hidden_states):
        print(f"Layer {index}: {state.shape}")

    # Store the last input token's representation at every layer.
    # Move it back to the CPU so we can unload the model.
    vectors = [
        state[0, -1, :].float().cpu()
        for state in outputs.hidden_states
    ]

    return vectors


# Inspect the original model.
original = inspect_model()

# Inspect the model after preference optimization.
optimized = inspect_model("runs/dpo_b0.1_seed42")


for index, (before, after) in enumerate(zip(original, optimized)):

    similarity = F.cosine_similarity(
        before.unsqueeze(0),
        after.unsqueeze(0)
    ).item()

    print(f"Layer {index}: similarity = {similarity:.6f}")