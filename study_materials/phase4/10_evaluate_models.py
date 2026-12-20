import gc
import json
import re
import time
import importlib

import torch

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Import the inference module created earlier.
# importlib allows us to use its numeric filename.
inference = importlib.import_module("08_inference")

load_model = inference.load_model

generate_response = inference.generate_response

VALID_CODES = [
    "ZX-01",
    "ZX-02",
    "ZX-03",
    "ZX-04"
]


def load_test_data():

    with open(
        "data/test.jsonl",
        encoding="utf-8"
    ) as file:

        return [
            json.loads(line)
            for line in file
        ]


def evaluate(name, adapter_path=None, quantized=False):

    print(f"\nEvaluating: {name}")

    tokenizer, model = load_model(
        adapter_path=adapter_path,
        quantized=quantized
    )

    expected = []
    predictions = []
    latencies = []
    records = []

    for example in load_test_data():

        # Extract the correct answer.
        answer = example["completion"][0]["content"]

        # Synchronize CUDA for accurate timing.
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        # Generate the model's answer.
        prediction = generate_response(
            tokenizer,
            model,
            example["prompt"]
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        latency = time.perf_counter() - start

        # Require the exact classification format.
        valid_format = bool(
            re.fullmatch(
                r"ZX-0[1-4]",
                prediction.strip()
            )
        )

        # Invalid answers must count as failures.
        label = (
            prediction.strip()
            if valid_format
            else "INVALID"
        )

        expected.append(answer)
        predictions.append(label)
        latencies.append(latency)

        records.append({
            "prompt": example["prompt"],
            "expected": answer,
            "raw_prediction": prediction,
            "correct": label == answer,
            "valid_format": valid_format,
            "latency_seconds": latency
        })

        print(
            f"Expected: {answer} | "
            f"Predicted: {prediction}"
        )

    # Calculate the same classification metrics
    # we learned during Phase 3.
    results = {
        "model": name,

        "accuracy": accuracy_score(
            expected,
            predictions
        ),

        "precision": precision_score(
            expected,
            predictions,
            labels=VALID_CODES,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            expected,
            predictions,
            labels=VALID_CODES,
            average="macro",
            zero_division=0
        ),

        "f1": f1_score(
            expected,
            predictions,
            labels=VALID_CODES,
            average="macro",
            zero_division=0
        ),

        "format_compliance": sum(
            p in VALID_CODES
            for p in predictions
        ) / len(predictions),

        "average_latency": (
            sum(latencies) / len(latencies)
        ),

        "confusion_matrix": confusion_matrix(
            expected,
            predictions,
            labels=VALID_CODES + ["INVALID"]
        ).tolist(),

        "records": records
    }

    print("\nAccuracy:", results["accuracy"])
    print("Macro F1:", results["f1"])
    print("Format compliance:", results["format_compliance"])

    # Release GPU memory before loading
    # the next model configuration.
    del model
    del tokenizer

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


if __name__ == "__main__":

    results = []

    results.append(
        evaluate("original_16bit")
    )

    results.append(
        evaluate(
            "original_4bit",
            quantized=True
        )
    )

    results.append(
        evaluate(
            "lora",
            adapter_path="outputs/lora/final"
        )
    )

    results.append(
        evaluate(
            "qlora",
            adapter_path="outputs/qlora/final",
            quantized=True
        )
    )

    # Save detailed results for further analysis.
    Path("results").mkdir(exist_ok=True)

    with open(
        "results/evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=2
        )

    print("\nEvaluation results saved.")