import json
import time

from pathlib import Path

import numpy as np
import torch

from study_materials.phase3.inference import LocalLLM


def synchronize(device):

    # Wait for all pending GPU work before measuring time.
    if device == "cuda":
        torch.cuda.synchronize()


def benchmark_performance(llm, prompts, repeats=3):

    # The first model request may be unusually slow because
    # of CUDA initialization and internal setup.
    # Perform a warm-up before collecting measurements.
    llm.generate("Say hello.", max_new_tokens=16)

    synchronize(llm.device)

    if llm.device == "cuda":

        # Reset peak memory measurements after model loading
        # and warm-up, while keeping the loaded model in memory.
        torch.cuda.reset_peak_memory_stats()

    records = []

    for prompt in prompts:

        for trial in range(repeats):

            synchronize(llm.device)

            # Measure the complete generate() wrapper,
            # including tokenization and decoding.
            start = time.perf_counter()

            result = llm.generate(
                prompt,
                max_new_tokens=128,
                temperature=0.0
            )

            synchronize(llm.device)

            end_to_end = time.perf_counter() - start

            records.append({
                **result,
                "trial": trial,
                "end_to_end_seconds": end_to_end
            })

    latencies = [
        row["end_to_end_seconds"]
        for row in records
    ]

    total_generated_tokens = sum(
        row["output_tokens"]
        for row in records
    )

    total_generation_seconds = sum(
        row["latency_seconds"]
        for row in records
    )

    summary = {
        "model": llm.model_id,
        "requests": len(records),
        "mean_latency_seconds": float(np.mean(latencies)),
        "p50_latency_seconds": float(np.percentile(latencies, 50)),
        "p95_latency_seconds": float(np.percentile(latencies, 95)),
        "p99_latency_seconds": float(np.percentile(latencies, 99)),

        # Aggregate generation throughput across our requests.
        "tokens_per_second": (
            total_generated_tokens / total_generation_seconds
        )
    }

    if llm.device == "cuda":

        summary["peak_allocated_vram_gib"] = (
            torch.cuda.max_memory_allocated() / 1024 ** 3
        )

        summary["peak_reserved_vram_gib"] = (
            torch.cuda.max_memory_reserved() / 1024 ** 3
        )

    return {
        "summary": summary,
        "records": records
    }


if __name__ == "__main__":

    llm = LocalLLM("Qwen/Qwen2.5-1.5B-Instruct")

    prompts = [
        "Explain how a neural network works.",
        "Describe three benefits of exercise.",
        "Explain the difference between a list and a tuple in Python.",
        "Explain why the sky appears blue."
    ]

    results = benchmark_performance(
        llm,
        prompts,
        repeats=3
    )

    print(json.dumps(results["summary"], indent=2))

    Path("results").mkdir(exist_ok=True)

    with open(
        "results/performance_qwen_1.5b.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=2)