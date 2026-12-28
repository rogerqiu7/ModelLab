"""Compare the original Qwen3 and its E2 adapter on both development sets."""

import argparse
from datetime import datetime, timezone
import gc
from hashlib import file_digest
import json
from pathlib import Path
import re
from statistics import mean
from uuid import uuid4

from evaluation.judge import JUDGE_MODEL, RUBRIC_VERSION
from evaluation.run import RESULTS, run_evaluation
from models import MODEL_IDS


SUITES = {"general_dev": 25, "sahara_dev": 50}
SCORECARD = (
    ("General", "general", 25),
    ("Sahara ticket labels", "ticket_classification", 13),
    ("Sahara extraction", "information_extraction", 13),
    ("Sahara policy decisions", "policy_qa", 12),
    ("Terra policy correctness", "policy_review", 5),
    ("Terra support correctness", "support_review", 5),
)


def load_e2_export(training_run):
    summary = json.loads((training_run / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("experiment") != "E2" or summary.get("status") != "ok"
            or summary.get("model_id") != MODEL_IDS["qwen3"]
            or summary.get("settings", {}).get("precision") != "4bit"
            or not summary.get("reload", {}).get("adapter_weights_match")):
        raise ValueError("Select a completed 4-bit Qwen3 E2 training run with a verified reload.")
    return load_adapter_export(training_run, summary)


def load_adapter_export(training_run, summary):
    """Match the exported weights to a pinned Qwen3 base and fingerprint them."""
    adapter = training_run / "adapter"
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    revision = summary.get("model_revision")
    if (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)
            or config.get("revision") != revision
            or config.get("base_model_name_or_path") != MODEL_IDS["qwen3"]):
        raise ValueError("The adapter must identify the same pinned Qwen3 revision as its training run.")
    with (adapter / "adapter_model.safetensors").open("rb") as weights:
        digest = file_digest(weights, "sha256").hexdigest()
    return adapter, revision, digest


def check_suite(summary, rows, folder):
    dataset = summary["dataset"]
    if (summary["errors"] or len(rows) != SUITES[dataset]
            or any("score" not in row for row in rows)):
        raise ValueError(f"Incomplete {dataset} evaluation. See {folder / 'summary.json'}.")
    if dataset == "sahara_dev":
        reviews = [row.get("review", {}) for row in rows if row["score"].get("review_required")]
        if len(reviews) != 24 or any(
            review.get("status") != "scored"
            or review.get("inference", {}).get("returned_model") != JUDGE_MODEL
            for review in reviews
        ):
            raise ValueError(f"Expected 24 complete {JUDGE_MODEL} reviews. See {folder / 'cases.jsonl'}.")


def scorecard(general, sahara):
    # Preserve exact case counts for automatic scoring. Terra's two columns
    # average the correctness ratings for their respective sets of replies.
    result = {"general": sum(row["score"]["correct"] for row in general)}
    for task in ("ticket_classification", "information_extraction", "policy_qa"):
        result[task] = sum(row["score"]["correct"] for row in sahara if row["group"] == task)
    for key, task in (("policy_review", "policy_qa"), ("support_review", "support_reply")):
        result[key] = mean(
            row["review"]["scores"]["correctness"] for row in sahara if row["group"] == task
        )
    return result


def compare(training_run, adapter, revision, digest):
    import torch

    stamp = datetime.now(timezone.utc)
    folder = RESULTS / f"{stamp:%Y%m%dT%H%M%S}-e0-e2-{uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    print(f"Recording E0 vs. E2 in {folder}", flush=True)
    runs, scores = {}, {}
    baseline_inputs = {}
    for checkpoint, weights in (("E0", None), ("E2", adapter)):
        datasets = {}
        runs[checkpoint] = {}
        for dataset in SUITES:
            # Release the previous model and its cached allocations before
            # opening another checkpoint on the laptop GPU.
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Evaluating {checkpoint} on {dataset} ({SUITES[dataset]} cases)...", flush=True)
            summary, rows, run_folder = run_evaluation(
                "qwen3", dataset, revision=revision, adapter=weights, output=folder,
                checkpoint=checkpoint, judge=dataset == "sahara_dev",
            )
            check_suite(summary, rows, run_folder)
            # Compare the actual case IDs and prompt text written to the run
            # records, as well as the laptop and decoding settings.
            inputs = [(row["id"], row["prompt"]) for row in rows]
            settings = (summary["dataset_sha256"], summary["prompt_version"], summary["max_new_tokens"],
                        summary["model"]["model_revision"], summary["model"]["precision"],
                        summary["model"]["compute_dtype"], summary["model"]["device"], summary["judge"])
            if checkpoint == "E0":
                baseline_inputs[dataset] = (inputs, settings)
            elif baseline_inputs[dataset] != (inputs, settings):
                raise ValueError(f"E0 and E2 used different inputs or settings for {dataset}.")
            datasets[dataset] = rows
            runs[checkpoint][dataset] = run_folder.name
        scores[checkpoint] = scorecard(datasets["general_dev"], datasets["sahara_dev"])

    delta = {key: scores["E2"][key] - scores["E0"][key] for _, key, _ in SCORECARD}
    report = {
        "e2_training_run": str(training_run),
        "e2_adapter_sha256": digest,
        "model_id": MODEL_IDS["qwen3"],
        "model_revision": revision,
        "judge": {"model_id": JUDGE_MODEL, "rubric_version": RUBRIC_VERSION},
        "runs": runs,
        "scores": scores,
        "e2_minus_e0": delta,
    }
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# E0 versus E2", "", "| Measure | E0 | E2 | Change (E2 − E0) |",
             "| --- | ---: | ---: | ---: |"]
    for name, key, maximum in SCORECARD:
        before, after = scores["E0"][key], scores["E2"][key]
        lines.append(f"| {name} | {before:.2f}/{maximum} | {after:.2f}/{maximum} | {delta[key]:+.2f} |")
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"E0 vs. E2 complete. Scorecard: {folder / 'comparison.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True,
                        help="folder for a completed E2 training run containing its summary and adapter")
    parser.add_argument("--allow-api", action="store_true", help="allow up to 48 paid Terra reviews")
    args = parser.parse_args()
    if not args.allow_api:
        parser.error("the full comparison requires --allow-api for Terra judging")
    try:
        adapter, revision, digest = load_e2_export(args.training_run)
        compare(args.training_run, adapter, revision, digest)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
