"""Evaluate the four new Stage 3 checkpoints on the shared development sets."""

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
from uuid import uuid4

from evaluation.compare_e2 import SCORECARD, SUITES, check_suite, load_adapter_export, scorecard
from evaluation.judge import JUDGE_MODEL, RUBRIC_VERSION
from evaluation.prompts import PROMPT_VERSION, build_prompt
from evaluation.run import RESULTS, ROOT, load_evaluation_data, run_evaluation
from models import MODEL_IDS


BASELINE = RESULTS / "20261227T181115-e0-e2-f47e79c4"
LUNA_RUNS = {
    "general_dev": "20261224T171904-luna-general_dev-491e4340",
    "sahara_dev": "20261224T172715-luna-sahara_dev-06627e76",
}
NEW_CHECKPOINTS = (
    ("E2-QV", "E2 variant — QLoRA fine-tuning, query and value layers only", "e2_qv_run", None),
    ("E4", "E4 — E2 followed by DPO, beta 0.1", "e4_run", 0.1),
    ("E4-beta-0.05", "E4 variant — E2 followed by DPO, beta 0.05", "beta_005_run", 0.05),
    ("E4-beta-0.5", "E4 variant — E2 followed by DPO, beta 0.5", "beta_05_run", 0.5),
)
MODEL_LABELS = {
    "E0": "Qwen3 4B + prompt context (E0, 4-bit, before Sahara fine-tuning)",
    "Luna": "GPT-6 Luna",
    "E2": "E2 — QLoRA fine-tuning, all linear layers",
    **{checkpoint: label for checkpoint, label, _, _ in NEW_CHECKPOINTS},
}
JUDGE = {"model_id": JUDGE_MODEL, "rubric_version": RUBRIC_VERSION}
MAX_NEW_TOKENS = 128


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_reference(path):
    # Store repository-relative paths so the reports can move with the repo.
    absolute = path.resolve()
    return (absolute.relative_to(ROOT) if absolute.is_relative_to(ROOT) else absolute).as_posix()


def benchmark_inputs():
    expected = {}
    for dataset in SUITES:
        cases, labels, policies, version, digest = load_evaluation_data(dataset)
        settings = {
            "dataset": dataset, "dataset_version": version, "dataset_sha256": digest,
            "prompt_version": PROMPT_VERSION, "max_new_tokens": MAX_NEW_TOKENS,
            "examples_per_task": None, "judge": JUDGE if dataset == "sahara_dev" else None,
        }
        # Compare the rendered prompts and answer keys, as well as hashes.
        # Check these before generating any answers or paying for reviews.
        inputs = [(case["id"], group, build_prompt(case, labels, policies), case["expected"])
                  for case, group in cases]
        expected[dataset] = settings, inputs
    return expected


def check_inputs(summary, rows, folder, expected):
    settings, inputs = expected
    if any(summary.get(key) != value for key, value in settings.items()):
        raise ValueError(f"Benchmark settings did not match for {folder}.")
    check_suite(summary, rows, folder)
    if [(row["id"], row["group"], row["prompt"], row["expected"]) for row in rows] != inputs:
        raise ValueError(f"Case IDs, prompts, or answer keys did not match for {folder}.")


def local_settings(model):
    return {key: model.get(key) for key in
            ("model_id", "model_revision", "precision", "compute_dtype", "device")}


def load_baselines(folder, expected):
    baseline = read_json(folder / "comparison.json")
    if baseline["judge"] != JUDGE or baseline["model_id"] != MODEL_IDS["qwen3"]:
        raise ValueError("The saved comparison uses a different base model or judge.")
    folders = {
        "E0": {dataset: folder / name for dataset, name in baseline["runs"]["E0"].items()},
        "Luna": {dataset: RESULTS / name for dataset, name in LUNA_RUNS.items()},
        "E2": {dataset: folder / name for dataset, name in baseline["runs"]["E2"].items()},
    }
    scores = {}
    matched_local = None
    for checkpoint, suites in folders.items():
        cases = {}
        for dataset in SUITES:
            run = suites[dataset]
            summary = read_json(run / "summary.json")
            rows = [json.loads(line) for line in (run / "cases.jsonl").read_text(
                encoding="utf-8").splitlines()]
            check_inputs(summary, rows, run, expected[dataset])
            model = summary["model"]
            if checkpoint == "Luna":
                if model["model_id"] != "gpt-6-luna":
                    raise ValueError(f"Expected saved Luna replies in {run}.")
            else:
                settings = local_settings(model)
                if (settings["model_id"] != MODEL_IDS["qwen3"]
                        or settings["model_revision"] != baseline["model_revision"]
                        or settings["precision"] != "4bit"
                        or (matched_local is not None and settings != matched_local)
                        or bool(model.get("adapter")) != (checkpoint == "E2")):
                    raise ValueError(f"Saved local checkpoint settings did not match for {run}.")
                matched_local = settings
            cases[dataset] = rows
        scores[checkpoint] = scorecard(cases["general_dev"], cases["sahara_dev"])
        if checkpoint != "Luna" and scores[checkpoint] != baseline["scores"][checkpoint]:
            raise ValueError(f"Saved {checkpoint} case scores disagree with its comparison.")
    return baseline, folders, scores, matched_local


def load_checkpoints(args, baseline):
    checkpoints = {}
    for checkpoint, _, argument, beta in NEW_CHECKPOINTS:
        folder = getattr(args, argument)
        summary = read_json(folder / "summary.json")
        precision = summary.get("precision") if beta is not None else summary.get(
            "settings", {}).get("precision")
        if (summary.get("status") != "ok" or summary.get("stage") != "complete"
                or summary.get("model_id") != MODEL_IDS["qwen3"] or precision != "4bit"
                or not summary.get("reload", {}).get("adapter_weights_match")):
            raise ValueError(f"Expected a completed 4-bit Qwen3 run with a verified reload in {folder}.")
        adapter, revision, digest = load_adapter_export(folder, summary)
        if revision != baseline["model_revision"]:
            raise ValueError(f"{checkpoint} uses a different base revision from E0 and E2.")
        if beta is None:
            config = read_json(adapter / "adapter_config.json")
            if (summary.get("experiment") != "E2-QV"
                    or set(config.get("target_modules", ())) != {"q_proj", "v_proj"}):
                raise ValueError(f"Expected the query/value-only adapter in {folder}.")
        else:
            experiment = "E4" if beta == 0.1 else f"E4 beta {beta:g}"
            reference = summary.get("reference", {})
            if (summary.get("experiment") != experiment or summary.get("beta") != beta
                    or reference.get("adapter_sha256") != baseline["e2_adapter_sha256"]
                    or not reference.get("source_unchanged")):
                raise ValueError(f"Expected {experiment} trained from the original E2 in {folder}.")
        checkpoints[checkpoint] = {"training_run": run_reference(folder),
                                   "adapter": run_reference(adapter), "sha256": digest}
    return checkpoints


def write_comparison(folder, report):
    columns = [f"{name} /{maximum}" for name, _, maximum in SCORECARD]
    lines = ["# Stage 3 development comparison", "", "| Model | " + " | ".join(columns) + " |",
             "| --- | " + " | ".join(["---:"] * len(columns)) + " |"]
    for checkpoint, label in MODEL_LABELS.items():
        row = report["scores"][checkpoint]
        values = [f"{row[key]:.2f}" if key.endswith("_review") else str(row[key])
                  for _, key, _ in SCORECARD]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare(args):
    import torch

    expected = benchmark_inputs()
    baseline, runs, scores, matched_local = load_baselines(args.baseline, expected)
    checkpoints = load_checkpoints(args, baseline)
    if not torch.cuda.is_available():
        raise ValueError("The development comparison requires CUDA.")
    compute_dtype = "torch.bfloat16" if torch.cuda.is_bf16_supported() else "torch.float16"
    if (torch.cuda.get_device_name(0) != matched_local["device"]
            or compute_dtype != matched_local["compute_dtype"]):
        raise ValueError("The local GPU or compute dtype differs from the saved E0 and E2 runs.")

    stamp = datetime.now(timezone.utc)
    folder = RESULTS / f"{stamp:%Y%m%dT%H%M%S}-stage3-dev-{uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    print(f"Recording Stage 3 development comparison in {folder}", flush=True)
    for checkpoint, export in checkpoints.items():
        cases = {}
        runs[checkpoint] = {}
        for dataset, count in SUITES.items():
            # Use the same local loader and settings as Stage 2.5.
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Evaluating {checkpoint} on {dataset} ({count} cases)...", flush=True)
            summary, rows, run = run_evaluation(
                "qwen3", dataset, max_new_tokens=MAX_NEW_TOKENS,
                revision=baseline["model_revision"], adapter=ROOT / export["adapter"],
                output=folder, checkpoint=checkpoint, judge=dataset == "sahara_dev",
            )
            check_inputs(summary, rows, run, expected[dataset])
            if local_settings(summary["model"]) != matched_local:
                raise ValueError(f"{checkpoint} did not match the local E0 and E2 settings.")
            cases[dataset] = rows
            runs[checkpoint][dataset] = run
        scores[checkpoint] = scorecard(cases["general_dev"], cases["sahara_dev"])

    report = {
        "baseline_comparison": run_reference(args.baseline / "comparison.json"),
        "model_id": MODEL_IDS["qwen3"], "model_revision": baseline["model_revision"],
        "e2_adapter_sha256": baseline["e2_adapter_sha256"],
        "judge": JUDGE, "checkpoints": checkpoints,
        "runs": {checkpoint: {suite: run_reference(path) for suite, path in suites.items()}
                 for checkpoint, suites in runs.items()},
        "scores": scores,
    }
    write_comparison(folder, report)
    print(f"Stage 3 development comparison complete. Scorecard: {folder / 'comparison.md'}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE,
                        help="saved Stage 2.5 E0/E2 comparison folder")
    parser.add_argument("--e2-qv-run", type=Path, required=True)
    parser.add_argument("--e4-run", type=Path, required=True, help="standard E4, beta 0.1")
    parser.add_argument("--beta-0.05-run", dest="beta_005_run", type=Path, required=True,
                        help="E4 variant, beta 0.05")
    parser.add_argument("--beta-0.5-run", dest="beta_05_run", type=Path, required=True,
                        help="E4 variant, beta 0.5")
    parser.add_argument("--allow-api", action="store_true", help="allow up to 96 paid Terra reviews")
    args = parser.parse_args()
    if not args.allow_api:
        parser.error("the full comparison requires --allow-api for Terra judging")
    try:
        compare(args)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
