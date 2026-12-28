"""Compare the locked E4 checkpoint with Luna on the frozen final questions."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from uuid import uuid4

from dotenv import dotenv_values

from api_inference import API_MODELS, ENV_PATH
from evaluation.compare_e2 import SCORECARD, load_adapter_export, scorecard
from evaluation.compare_stage3 import read_json, run_reference
from evaluation.judge import JUDGE_MODEL, RUBRIC_VERSION
from evaluation.prompts import PROMPT_VERSION
from evaluation.run import DATA, RESULTS, RETAILER, ROOT, run_evaluation


PROTOCOL_REVISION = "caf44d130ae19ca3ffd83465e8796e71569dc421"
PROTOCOL_FILES = (
    "api_inference.py", "models.py", "inference.py", "evaluation/run.py",
    "evaluation/prompts.py", "evaluation/metrics.py", "evaluation/judge.py",
    "evaluation/compare_e2.py",
)
PROTOCOL_SHA256 = "5f4e2b8bade7eddffd0f4695c16c492419d24002bb57820f0fa267d88ad6e627"
MANIFEST_SHA256 = "c750bcd9d6224aecbf598310d2f77270326d44b16da6f5a418bd046162285044"
E4_RUN = ROOT / "results/training/20261227T222838-qwen3-dpo-e4-9aa209c2"
E4_WEIGHTS_SHA256 = "10fb9f75361d904c995171a8dd133cf4f1660a6b3d4986ef8cc2b8924449b6fc"
E4_CONFIG_SHA256 = "c51e8608076000c8ca970ce59d808b377d8957761dc4ee93706fc8b9f8c8547c"
QWEN_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
LUNA_MODEL = "gpt-6-luna"
JUDGE = {"model_id": "gpt-6.1-terra", "rubric_version": "1.0"}
MAX_NEW_TOKENS = 128
SUITES = {"general_final": 50, "sahara_final": 100}
LABELS = {"E4": "E4, beta 0.1", "Luna": "GPT-6 Luna"}


def text_digest(path):
    return sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def verify_protocol():
    # Fingerprint the locked evaluator files with LF line endings so the
    # check also works in a Windows checkout. The new runner only coordinates them.
    digest = sha256()
    for path in PROTOCOL_FILES:
        content = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.encode("utf-8") + b"\0" + content + b"\0")
    if digest.hexdigest() != PROTOCOL_SHA256:
        raise ValueError(f"The evaluator differs from the Stage 3.6 lock at {PROTOCOL_REVISION}.")
    manifest_path = DATA / "manifest.json"
    if text_digest(manifest_path) != MANIFEST_SHA256:
        raise ValueError("The evaluation manifest differs from the Stage 3.6 lock.")
    manifest = read_json(manifest_path)
    # Verify the files without displaying or scoring any held-out questions.
    for dataset, count in SUITES.items():
        name = f"{dataset}.jsonl"
        entry = manifest["datasets"][name]
        if (entry["status"] != "frozen" or entry["count"] != count
                or text_digest(DATA / name) != entry["sha256"]):
            raise ValueError(f"{name} differs from the frozen evaluation manifest.")
    for name, expected in manifest["retailer_files"].items():
        if text_digest(RETAILER / name) != expected:
            raise ValueError(f"{name} differs from the frozen evaluation manifest.")

    training = read_json(E4_RUN / "summary.json")
    adapter, revision, weights_digest = load_adapter_export(E4_RUN, training)
    config_digest = sha256((adapter / "adapter_config.json").read_bytes()).hexdigest()
    if (training.get("status") != "ok" or training.get("experiment") != "E4"
            or training.get("beta") != 0.1 or revision != QWEN_REVISION
            or weights_digest != E4_WEIGHTS_SHA256 or config_digest != E4_CONFIG_SHA256):
        raise ValueError("The saved E4 checkpoint differs from the Stage 3.6 lock.")
    if (PROMPT_VERSION != "1.0" or API_MODELS["luna"]["model_id"] != LUNA_MODEL
            or {"model_id": JUDGE_MODEL, "rubric_version": RUBRIC_VERSION} != JUDGE):
        raise ValueError("The prompt version, Luna model, or Terra rubric differs from the lock.")
    return adapter, manifest


def check_final_suite(checkpoint, dataset, summary, rows, folder, manifest):
    name = f"{dataset}.jsonl"
    entry = manifest["datasets"][name]
    judge = dataset == "sahara_final"
    expected_settings = {
        "dataset": dataset, "dataset_version": manifest["version"], "dataset_sha256": entry["sha256"],
        "prompt_version": PROMPT_VERSION, "max_new_tokens": MAX_NEW_TOKENS,
        "examples_per_task": None, "judge": JUDGE if judge else None,
    }
    if (summary["errors"] or len(rows) != SUITES[dataset]
            or len({row["id"] for row in rows}) != len(rows)
            or Counter(row["group"] for row in rows) != entry["counts"]
            or any("score" not in row for row in rows)):
        raise ValueError(f"Incomplete {checkpoint} evaluation. See {folder / 'summary.json'}.")
    if any(summary.get(key) != value for key, value in expected_settings.items()):
        raise ValueError(f"{checkpoint} did not use the locked settings. See {folder / 'summary.json'}.")

    reviews = [row.get("review", {}) for row in rows if row["score"].get("review_required")]
    if len(reviews) != (50 if judge else 0) or any(
        review.get("status") != "scored"
        or review.get("inference", {}).get("requested_model") != JUDGE["model_id"]
        or not review.get("inference", {}).get("returned_model")
        for review in reviews
    ):
        raise ValueError(f"Incomplete Terra scoring for {checkpoint}. See {folder / 'cases.jsonl'}.")

    if checkpoint == "E4":
        model = summary["model"]
        if (model.get("model_revision") != QWEN_REVISION or model.get("precision") != "4bit"
                or model.get("compute_dtype") != "torch.bfloat16"):
            raise ValueError("E4 did not use the locked base revision and precision.")
    elif any(
        row["inference"].get("requested_model") != LUNA_MODEL
        or not row["inference"].get("returned_model")
        or row["inference"].get("request_settings") != {
            "max_completion_tokens": MAX_NEW_TOKENS, "reasoning_effort": "none",
        }
        for row in rows
    ):
        raise ValueError("Luna did not use the locked API model and generation settings.")


def write_scorecard(folder, report):
    # Use the development scorecard's metrics with final-set denominators.
    maxima = {"general": 50, "ticket_classification": 25, "information_extraction": 25,
              "policy_qa": 25, "policy_review": 5, "support_review": 5}
    columns = [f"{name} /{maxima[key]}" for name, key, _ in SCORECARD]
    lines = ["# Stage 3.7 frozen final evaluation", "",
             "| Model | " + " | ".join(columns) + " |",
             "| --- | " + " | ".join(["---:"] * len(columns)) + " |"]
    for checkpoint, label in LABELS.items():
        row = report["scores"][checkpoint]
        values = [f"{row[key]:.2f}" if key.endswith("_review") else str(row[key])
                  for _, key, _ in SCORECARD]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare():
    import torch

    adapter, manifest = verify_protocol()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("E4 needs a CUDA GPU with BF16 support for the locked evaluation.")
    if not (dotenv_values(ENV_PATH, interpolate=False).get("OPENAI_API_KEY") or "").strip():
        raise ValueError("Set OPENAI_API_KEY in the repository .env file for Luna and Terra.")

    stamp = datetime.now(timezone.utc)
    folder = RESULTS / f"{stamp:%Y%m%dT%H%M%S}-stage3-final-{uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    print(f"Recording Stage 3.7 frozen final evaluation in {folder}", flush=True)
    inputs, runs, scores = {}, {}, {}
    returned_luna, returned_judge = set(), set()
    for checkpoint, model in (("E4", "qwen3"), ("Luna", "luna")):
        cases = {}
        runs[checkpoint] = {}
        for dataset, count in SUITES.items():
            # Release the previous suite's allocations before loading the next model.
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Evaluating {checkpoint} on {dataset} ({count} cases)...", flush=True)
            summary, rows, run = run_evaluation(
                model, dataset, max_new_tokens=MAX_NEW_TOKENS, output=folder,
                checkpoint=checkpoint, judge=dataset == "sahara_final",
                revision=QWEN_REVISION if checkpoint == "E4" else None,
                adapter=adapter if checkpoint == "E4" else None,
            )
            check_final_suite(checkpoint, dataset, summary, rows, run, manifest)
            # Confirm the comparison used identical questions, facts and answer keys.
            records = [(row["id"], row["group"], row["prompt"], row["expected"]) for row in rows]
            if checkpoint == "E4":
                inputs[dataset] = records
            else:
                if records != inputs[dataset]:
                    raise ValueError(f"Luna and E4 did not use identical {dataset} prompts.")
                returned_luna.update(row["inference"]["returned_model"] for row in rows)
            returned_judge.update(row["review"]["inference"]["returned_model"]
                                  for row in rows if row["score"].get("review_required"))
            runs[checkpoint][dataset] = run_reference(run)
            cases[dataset] = rows
        scores[checkpoint] = scorecard(cases["general_final"], cases["sahara_final"])

    report = {
        "protocol_revision": PROTOCOL_REVISION, "manifest_sha256": MANIFEST_SHA256,
        "e4": {"training_run": run_reference(E4_RUN), "base_revision": QWEN_REVISION,
               "adapter_sha256": E4_WEIGHTS_SHA256, "adapter_config_sha256": E4_CONFIG_SHA256},
        "luna": {"model_id": LUNA_MODEL, "returned_models": sorted(returned_luna)},
        "judge": {**JUDGE, "returned_models": sorted(returned_judge)},
        "runs": runs, "scores": scores,
    }
    write_scorecard(folder, report)
    print(f"Stage 3.7 final comparison complete. Scorecard: {folder / 'comparison.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-api", action="store_true",
                        help="allow 150 Luna replies and up to 100 Terra reviews")
    args = parser.parse_args()
    if not args.allow_api:
        parser.error("the final comparison requires --allow-api for Luna and Terra")
    try:
        compare()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
