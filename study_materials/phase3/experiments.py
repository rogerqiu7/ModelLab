import gc
import json
import platform

from pathlib import Path
from importlib.metadata import version

import torch

from study_materials.phase3.inference import LocalLLM
from study_materials.phase3.evaluate import load_dataset, evaluate_model


def run_experiments():

    dataset = load_dataset("data/benchmark.jsonl")

    # Start with two small models that comfortably fit
    # within the available GPU memory.
    model_ids = [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct"
    ]

    temperatures = [0.0, 0.5, 1.0]
    seeds = [42, 43, 44]

    experiment_summaries = []

    for model_id in model_ids:

        # Load each model only once.
        # Do not reload the model for every configuration.
        llm = LocalLLM(model_id)

        for temperature in temperatures:

            # Greedy decoding does not intentionally sample,
            # so one run is sufficient for this small pilot.
            active_seeds = [42] if temperature == 0 else seeds

            for seed in active_seeds:

                model_name = model_id.split("/")[-1]

                experiment_id = (
                    f"{model_name}"
                    f"_temp{temperature}"
                    f"_seed{seed}"
                )

                print(f"\nRunning {experiment_id}")

                results = evaluate_model(
                    llm,
                    dataset,
                    temperature=temperature,
                    seed=seed,
                    max_new_tokens=64
                )

                accuracy = (
                    sum(row["correct"] for row in results)
                    / len(results)
                )

                total_tokens = sum(
                    row["output_tokens"]
                    for row in results
                )

                total_latency = sum(
                    row["latency_seconds"]
                    for row in results
                )

                summary = {
                    "experiment_id": experiment_id,
                    "model": model_id,
                    "model_revision": getattr(
                        llm.model.config,
                        "_commit_hash",
                        None
                    ),
                    "temperature": temperature,
                    "seed": seed,
                    "max_new_tokens": 64,
                    "dataset": "data/benchmark.jsonl",
                    "num_samples": len(dataset),
                    "accuracy": accuracy,
                    "mean_latency": total_latency / len(results),
                    "tokens_per_second": (
                        total_tokens / max(total_latency, 1e-9)
                    ),
                    "torch_version": str(torch.__version__),
                    "transformers_version": version("transformers"),
                    "python_version": platform.python_version(),
                    "precision": str(llm.dtype),
                    "device": llm.device,
                    "gpu": (
                        torch.cuda.get_device_name(0)
                        if llm.device == "cuda"
                        else None
                    )
                }

                experiment_summaries.append(summary)

                # Store both aggregate metrics and individual
                # predictions for detailed error analysis.
                path = Path("results/experiments") / experiment_id
                path.mkdir(parents=True, exist_ok=True)

                with open(
                    path / "results.json",
                    "w",
                    encoding="utf-8"
                ) as file:
                    json.dump(results, file, indent=2)

                with open(
                    path / "summary.json",
                    "w",
                    encoding="utf-8"
                ) as file:
                    json.dump(summary, file, indent=2)

        # Release model references before loading another model.
        # This is particularly important on an 8 GB GPU.
        del llm
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(
        "results/experiment_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(experiment_summaries, file, indent=2)

    print("\nAll experiments completed.")


if __name__ == "__main__":

    run_experiments()