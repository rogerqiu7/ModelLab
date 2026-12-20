import json
from pathlib import Path
from study_materials.phase3.metrics import score_sample
from study_materials.phase3.inference import LocalLLM


def load_dataset(path):

    # Read each JSONL line as an independent Python dictionary.
    with open(path, encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def evaluate_model(
    llm,
    dataset,
    temperature=0.0,
    seed=42,
    max_new_tokens=64
):

    results = []

    for sample in dataset:

        # Send the benchmark question to the model.
        result = llm.generate(
            sample["prompt"],
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed
        )

        prediction = result["response"].strip()
        expected = sample["expected"].strip()

        # Select the appropriate metric for this test case.
        correct = bool(score_sample(prediction, sample))

        # Combine the test case, model output and score.
        record = {
            **result,
            "id": sample["id"],
            "category": sample["category"],
            "expected": expected,
            "correct": correct
        }

        results.append(record)

        print(
            f"{sample['id']} | "
            f"Expected: {expected} | "
            f"Predicted: {prediction} | "
            f"Correct: {correct}"
        )

    return results


def save_results(results, path):

    # Automatically create the results directory if needed.
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":

    dataset = load_dataset("data/benchmark.jsonl")

    llm = LocalLLM("Qwen/Qwen2.5-1.5B-Instruct")

    results = evaluate_model(llm, dataset)

    # Python treats True as 1 and False as 0.
    # We can sum correct predictions directly.
    correct_count = sum(row["correct"] for row in results)

    accuracy = correct_count / len(results)

    print(f"\nAccuracy: {accuracy:.2%}")

    save_results(
        results,
        "results/qwen_1.5b_baseline.json"
    )