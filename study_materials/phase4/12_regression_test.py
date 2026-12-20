import gc
import importlib

import torch

inference = importlib.import_module("08_inference")

load_model = inference.load_model
generate_response = inference.generate_response

# Questions unrelated to shipping classification.
questions = [
    "What is the capital of France?",
    "What is 12 multiplied by 3?",
    "What planet is known as the Red Planet?",
    "What is the opposite of hot?",
    "Translate hello into Spanish.",
    "What is 100 minus 25?"
]

# Compare the same original model
# with and without an active adapter.
for name, adapter in [
    ("Original", None),
    ("Fine-tuned", "outputs/lora/final")
]:

    tokenizer, model = load_model(
        adapter_path=adapter
    )

    print(f"\n--- {name} model ---")

    for question in questions:

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. "
                    "Answer concisely."
                )
            },
            {
                "role": "user",
                "content": question
            }
        ]

        answer = generate_response(
            tokenizer,
            model,
            messages
        )

        print(f"\nQuestion: {question}")
        print(f"Answer: {answer}")

    del model
    del tokenizer

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()