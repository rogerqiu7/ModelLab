# from datasets import load_dataset


# # Download the GSM8K dataset.
# # "main" is the dataset configuration.
# # "test" selects the official test split.
# dataset = load_dataset(
#     "openai/gsm8k",
#     "main",
#     split="test"
# )

# print("Number of samples:", len(dataset))

# # Inspect the first sample.
# print("\nQuestion:")
# print(dataset[0]["question"])

# print("\nAnswer:")
# print(dataset[0]["answer"])


import json
import re

from decimal import Decimal
from pathlib import Path

from datasets import load_dataset
#from inference import LocalLLM
from inference2 import LocalLLM


def extract_final_answer(text):

    # Our prompt instructs the model to provide its final
    # answer using the GSM8K-style #### marker.
    #
    # Require a number after that marker.
    pattern = r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)"

    matches = re.findall(pattern, text)

    if not matches:
        return None

    # Remove number-grouping commas.
    number = matches[-1].replace(",", "")

    try:
        return Decimal(number)
    except Exception:
        return None


def run_gsm8k(llm, dataset):

    results = []

    for index, sample in enumerate(dataset):

        expected = extract_final_answer(sample["answer"])

        # Ask for reasoning followed by a standardized
        # numerical answer that Python can extract.
        prompt = (
            "Solve the following math problem. "
            "Show your reasoning, then write the final answer "
            "using the format #### NUMBER.\n\n"
            f"{sample['question']}"
        )

        result = llm.generate(
            prompt,
            max_new_tokens=256,
            temperature=0.0
        )

        prediction = extract_final_answer(
            result["response"]
        )

        # A missing answer marker counts as a failure
        # under this particular evaluation protocol.
        correct = (
            prediction is not None
            and expected is not None
            and prediction == expected
        )

        results.append({
            **result,
            "id": f"gsm8k_{index}",
            "question": sample["question"],
            "reference_answer": sample["answer"],
            "expected": str(expected),
            "prediction": str(prediction),
            "format_valid": prediction is not None,
            "correct": correct
        })

        print(
            f"Question {index + 1}/{len(dataset)} | "
            f"Expected: {expected} | "
            f"Predicted: {prediction} | "
            f"Correct: {correct}"
        )

    return results


if __name__ == "__main__":

    # Shuffle reproducibly, then select a small subset.
    # Start with 20 questions while developing.
    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split="test"
    ).shuffle(seed=42).select(range(20))

    #llm = LocalLLM("Qwen/Qwen2.5-1.5B-Instruct")
    llm = LocalLLM("unsloth/Ministral-3-3B-Instruct-2512-bnb-4bit")

    results = run_gsm8k(llm, dataset)

    accuracy = (
        sum(row["correct"] for row in results)
        / len(results)
    )

    format_accuracy = (
        sum(row["format_valid"] for row in results)
        / len(results)
    )

    print(f"\nMath accuracy: {accuracy:.2%}")
    print(f"Answer format accuracy: {format_accuracy:.2%}")

    Path("results").mkdir(exist_ok=True)

    with open(
        #"results/gsm8k_qwen_1.5b.json",
        "results/gsm8k_ministral_3b.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=2)