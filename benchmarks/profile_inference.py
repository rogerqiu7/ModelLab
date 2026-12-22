"""Measure repeated short replies from the local checkpoints on one GPU."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from uuid import uuid4

import torch

from inference import generate, profile_generation
from models import BENCHMARK_MODELS, MODEL_IDS, chat_inputs, load_model


PROMPT_PATH = Path(__file__).with_name("performance_prompts.json")
RESULT_DIR = PROMPT_PATH.parents[1] / "results" / "inference"
PRECISION = "4bit"
REPEATS = 3
OUTPUT_LIMIT = 64


def profile_model(model_name, prompts):
    print(f"Loading {MODEL_IDS[model_name]} in {PRECISION}...", flush=True)
    start = perf_counter()
    model, formatter, tokenizer, dtype = load_model(model_name, PRECISION)
    torch.cuda.synchronize(model.device)
    load_seconds = perf_counter() - start

    # Each model gets the same user text through its own chat template.
    # Prepare inputs before timing so the measurements cover generation.
    trials = []
    for prompt_index, prompt in enumerate(prompts):
        inputs = chat_inputs(formatter, model.config.model_type, prompt["prompt"])
        inputs = inputs.to(model.device)
        if prompt_index == 0:
            # Do one unmeasured reply to initialize the generation path.
            generate(model, tokenizer, inputs, OUTPUT_LIMIT)

        for trial in range(1, REPEATS + 1):
            result = profile_generation(model, tokenizer, inputs, OUTPUT_LIMIT, warm_up=False)
            trials.append({"prompt_id": prompt["id"], "trial": trial, **result})

    # Keep the raw trials so we can see which prompt or reply drove the median.
    summary = {
        "measured_replies": len(trials),
        "median_generation_seconds": median(row["generation_seconds"] for row in trials),
        "median_tokens_per_second": median(row["tokens_per_second"] for row in trials),
        "peak_allocated_gib": max(row["peak_allocated_gib"] for row in trials),
        "peak_reserved_gib": max(row["peak_reserved_gib"] for row in trials),
    }
    print(
        f"{model_name}: {len(trials)} replies | median {summary['median_generation_seconds']:.3f} s"
        f" | {summary['median_tokens_per_second']:.1f} tokens/s"
        f" | peak VRAM {summary['peak_allocated_gib']:.2f} GiB allocated,"
        f" {summary['peak_reserved_gib']:.2f} GiB reserved",
        flush=True,
    )
    return {
        "model": model_name,
        "model_id": MODEL_IDS[model_name],
        "model_revision": getattr(model.config, "_commit_hash", None),
        "compute_dtype": str(dtype),
        "load_seconds": load_seconds,
        "summary": summary,
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*BENCHMARK_MODELS, "all"), required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run python -m checks.check_gpu first.")

    prompts = json.loads(PROMPT_PATH.read_text(encoding="utf-8"))
    model_names = BENCHMARK_MODELS if args.model == "all" else (args.model,)
    started_at = datetime.now(timezone.utc)
    run_id = f"{started_at:%Y%m%dT%H%M%S}-{args.model}-{uuid4().hex[:8]}"
    results = []
    errors = {}
    for model_name in model_names:
        try:
            results.append(profile_model(model_name, prompts))
        except (OSError, RuntimeError, ValueError) as error:
            # A gated or incompatible checkpoint should not hide other results.
            errors[model_name] = str(error)
            print(f"{model_name} failed: {error}", file=sys.stderr, flush=True)

        # The model and input tensors are out of scope. Release unused cached
        # blocks so the next checkpoint starts with its own reserved memory.
        torch.cuda.empty_cache()

    record = {
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        "status": "failed" if errors else "complete",
        "device": torch.cuda.get_device_name(0),
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": version("transformers"),
            "bitsandbytes": version("bitsandbytes"),
        },
        "settings": {
            "precision": PRECISION,
            "repeats_per_prompt": REPEATS,
            "warmup_replies_per_model": 1,
            "max_new_tokens": OUTPUT_LIMIT,
            "decoding": "greedy",
            "use_kernels": False,
        },
        "prompts": prompts,
        "models": results,
        "errors": errors,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULT_DIR / f"{run_id}.json"
    result_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {result_path.relative_to(PROMPT_PATH.parents[1])}")
    if errors:
        raise SystemExit(f"Profiling failed for: {', '.join(errors)}")


if __name__ == "__main__":
    main()
