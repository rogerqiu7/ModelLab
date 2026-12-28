"""Run one ModelLab candidate on a dataset and save replies and scores."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from api_inference import APIInferenceError, API_MODELS, generate_api_reply
from evaluation.judge import JUDGE_MODEL, RUBRIC_VERSION, review_reply
from evaluation.metrics import summarize, score_reply
from evaluation.prompts import PROMPT_VERSION, build_prompt, load_policies
from models import BENCHMARK_MODELS, MODEL_IDS


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "evaluation"
RETAILER = ROOT / "data" / "retailer"
RESULTS = ROOT / "results" / "evaluation"


def prepare_local(model_name, max_new_tokens, *, revision=None, adapter=None):
    import torch

    from inference import generate, profile_generation
    from models import chat_inputs, load_model

    model, formatter, tokenizer, dtype = load_model(model_name, "4bit", revision=revision)
    if adapter is not None:
        from peft import PeftModel

        # Keep the same base model and tokenizer. The saved adapter only
        # changes how the base model responds to the shared prompt.
        model = PeftModel.from_pretrained(model, adapter).eval()
    model_id = MODEL_IDS[model_name]
    metadata = {"model_id": model_id, "precision": "4bit", "compute_dtype": str(dtype),
                "device": torch.cuda.get_device_name(model.device),
                "model_revision": revision or getattr(model.config, "_commit_hash", None)}
    if adapter is not None:
        metadata["adapter"] = str(adapter)
    warmed = False

    def reply(prompt):
        nonlocal warmed
        if not warmed:
            # Warm up once outside the measured replies.
            inputs = chat_inputs(formatter, model.config.model_type, prompt).to(model.device)
            generate(model, tokenizer, inputs, 1)
            torch.cuda.synchronize(model.device)
            warmed = True

        start = perf_counter()
        inputs = chat_inputs(formatter, model.config.model_type, prompt).to(model.device)
        result = profile_generation(model, tokenizer, inputs, max_new_tokens, warm_up=False)
        elapsed = perf_counter() - start
        return {**result, "elapsed_seconds": elapsed, "returned_model": model_id}

    return reply, metadata


def select_cases(text, limit):
    counts = Counter()
    for line in text.splitlines():
        case = json.loads(line)
        group = case.get("task") or case["category"]
        if limit is None or counts[group] < limit:
            counts[group] += 1
            yield case, group


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*BENCHMARK_MODELS, *API_MODELS), required=True)
    parser.add_argument("--dataset", choices=[Path(name).stem for name in manifest["datasets"]],
                        required=True)
    parser.add_argument("--examples-per-task", type=int, help="limit each task or general category")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--allow-api", action="store_true", help="allow paid API requests")
    parser.add_argument("--judge", action="store_true", help="review open-ended replies using Terra")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or (args.examples_per_task is not None and args.examples_per_task < 1):
        parser.error("token and example limits must be positive")
    if (args.model in API_MODELS or args.judge) and not args.allow_api:
        parser.error("hosted inference and judging require --allow-api")

    try:
        summary, _, _ = run_evaluation(
            args.model, args.dataset, max_new_tokens=args.max_new_tokens,
            examples_per_task=args.examples_per_task, judge=args.judge,
        )
    except ValueError as error:
        parser.error(str(error))
    if summary["errors"]:
        raise SystemExit("Evaluation encountered errors. See summary.json for details.")


def load_evaluation_data(dataset, examples_per_task=None):
    """Check the benchmark files and load the inputs used to build prompts."""
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    name = f"{dataset}.jsonl"
    content = (DATA / name).read_text(encoding="utf-8")
    entry = manifest["datasets"][name]
    digest = sha256(content.encode("utf-8")).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"{name} differs from the evaluation manifest")

    # Keep policy text and the reply rules tied to the same dataset version.
    for name, expected in manifest["retailer_files"].items():
        text = (RETAILER / name).read_text(encoding="utf-8")
        if sha256(text.encode("utf-8")).hexdigest() != expected:
            raise ValueError(f"{name} differs from the evaluation manifest")
    cases = list(select_cases(content, examples_per_task))
    labels = json.loads((RETAILER / "ticket_labels.json").read_text(encoding="utf-8"))["labels"]
    policies = load_policies(RETAILER / "policies.md")
    return cases, labels, policies, manifest["version"], digest


def run_evaluation(model_name, dataset, *, max_new_tokens=128, examples_per_task=None,
                   judge=False, revision=None, adapter=None, output=RESULTS, checkpoint=None):
    """Run a single evaluation and return its saved report and case records."""
    cases, labels, policies, dataset_version, digest = load_evaluation_data(dataset, examples_per_task)
    if model_name in API_MODELS:
        generate_reply = partial(generate_api_reply, model_name, max_new_tokens=max_new_tokens)
        config = API_MODELS[model_name]
        model = {"model_id": config["model_id"], "provider": config["provider"]}
    else:
        generate_reply, model = prepare_local(
            model_name, max_new_tokens, revision=revision, adapter=adapter
        )

    stamp = datetime.now(timezone.utc)
    label = checkpoint or model_name
    run_id = f"{stamp:%Y%m%dT%H%M%S}-{label.lower()}-{dataset}-{uuid4().hex[:8]}"
    folder = output / run_id
    folder.mkdir(parents=True)
    rows, failures = evaluate(cases, generate_reply, labels, policies, judge, folder)
    metrics = summarize(rows)
    summary = {"run_id": run_id, "started_at": stamp.isoformat(), "model": model,
               "dataset": dataset, "dataset_version": dataset_version,
               "dataset_sha256": digest, "prompt_version": PROMPT_VERSION,
               "max_new_tokens": max_new_tokens, "examples_per_task": examples_per_task,
               "planned_cases": len(cases), "recorded_cases": len(rows),
               "judge": {"model_id": JUDGE_MODEL, "rubric_version": RUBRIC_VERSION} if judge else None,
               "errors": failures, "metrics": metrics}
    if checkpoint:
        summary["checkpoint"] = checkpoint
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    for group, result in metrics.items():
        print(f"{group}: {result['cases']} cases, accuracy {result['accuracy']}, "
              f"{result['pending_review']} pending review")
    print(f"Saved {len(rows)} case records to {folder}")
    return summary, rows, folder


def evaluate(cases, generate_reply, labels, policies, use_judge, folder):
    rows, failures = [], []
    with (folder / "cases.jsonl").open("x", encoding="utf-8") as output:
        for case, group in cases:
            prompt = build_prompt(case, labels, policies)
            row = {"id": case["id"], "group": group, "prompt": prompt, "expected": case["expected"]}
            try:
                result = generate_reply(prompt)
                row["inference"] = result
                if not isinstance(result["reply"], str):
                    raise RuntimeError("Model returned no text reply.")
            except (APIInferenceError, RuntimeError) as error:
                row["error"] = str(error)
                failures.append({"id": case["id"], "error": str(error)})
            else:
                row["score"] = score_reply(case, result["reply"], labels)
                if row["score"].get("review_required"):
                    row["review"] = {"status": "pending"}
                    if use_judge:
                        try:
                            row["review"] = review_reply(prompt, result["reply"], case["expected"],
                                                         RESULTS / "judge_cache")
                        except APIInferenceError as error:
                            row["review"]["error"] = str(error)
                            failures.append({"id": case["id"], "error": str(error)})
                            use_judge = False
            # Flush each case so completed replies remain available if a run stops.
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            rows.append(row)
            if "error" in row:
                break
    return rows, failures


if __name__ == "__main__":
    main()
