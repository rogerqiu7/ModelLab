"""Score saved E0 final replies with the locked Terra rubric and write a scorecard."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

from evaluation.compare_e2 import scorecard
from evaluation.compare_final import JUDGE, MAX_NEW_TOKENS, QWEN_REVISION
from evaluation.compare_stage3 import read_json, run_reference
from evaluation.judge import JUDGE_MODEL, RUBRIC_VERSION, review_reply
from evaluation.run import RESULTS, ROOT


FINAL_COMPARISON = RESULTS / "20261228T145738-stage3-final-4efd9a02" / "comparison.json"


def read_cases(folder):
    return [json.loads(line) for line in (folder / "cases.jsonl").read_text(encoding="utf-8").splitlines()]


def load_matching_run(folder, reference, dataset, count):
    summary = read_json(folder / "summary.json")
    rows = read_cases(folder)
    original = read_cases(ROOT / reference["runs"]["E4"][dataset])
    fields = ("id", "group", "prompt", "expected")
    original_summary = read_json(ROOT / reference["runs"]["E4"][dataset] / "summary.json")
    # Match the frozen prompt inputs, model revision, and answer budget before
    # using any paid reviews. The original Qwen3 must have no trained adapter.
    model = summary["model"]
    if (summary.get("checkpoint") != "E0" or summary["dataset"] != dataset or summary["errors"]
            or len(rows) != count or summary["max_new_tokens"] != MAX_NEW_TOKENS
            or summary["dataset_sha256"] != original_summary["dataset_sha256"]
            or summary["prompt_version"] != original_summary["prompt_version"]
            or model.get("model_revision") != QWEN_REVISION or model.get("precision") != "4bit"
            or model.get("compute_dtype") != "torch.bfloat16" or "adapter" in model
            or [tuple(row[k] for k in fields) for row in rows] != [tuple(row[k] for k in fields) for row in original]):
        raise ValueError(f"Saved E0 replies do not match the frozen evaluation: {folder}")
    return rows


def review_case(row, *, cache):
    return review_reply(row["prompt"], row["inference"]["reply"], row["expected"], cache)


def review_final_baseline(general_folder, retail_folder):
    reference = read_json(FINAL_COMPARISON)
    general = load_matching_run(general_folder, reference, "general_final", 50)
    retail = load_matching_run(retail_folder, reference, "sahara_final", 100)
    if {"model_id": JUDGE_MODEL, "rubric_version": RUBRIC_VERSION} != JUDGE:
        raise ValueError("The active judge and rubric differ from the locked evaluation.")
    to_review = [row for row in retail if row["score"].get("review_required")]
    if len(to_review) != 50:
        raise ValueError("Expected 50 policy explanations and written replies to review.")

    output = RESULTS / general_folder.name.replace("-e0-general_final-", "-e0-frozen-comparison-")
    if (output / "comparison.json").exists():
        print(f"Scorecard already exists in {output}")
        return
    # review_reply checks the exact cache first. The transport makes at most
    # one API attempt per cache miss, so this run schedules at most 50 calls.
    print("Reviewing 50 E0 replies with Terra, reusing exact cached reviews", flush=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        reviews = executor.map(partial(review_case, cache=RESULTS / "judge_cache"), to_review)
        for index, (row, review) in enumerate(zip(to_review, reviews, strict=True), 1):
            if review["status"] != "scored" or review["inference"]["returned_model"] != JUDGE_MODEL:
                raise ValueError(f"Incomplete or mismatched Terra review for {row['id']}.")
            row["review"] = review
            if index % 10 == 0:
                print(f"Verified {index}/50 reviews", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "retail_reviewed_cases.jsonl").open("w", encoding="utf-8") as file:
        for row in retail:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    hits = sum(row["review"]["cache_hit"] for row in to_review)
    report = {
        "reference_comparison": run_reference(FINAL_COMPARISON),
        "model_revision": QWEN_REVISION,
        "judge": JUDGE,
        "review_counts": {"scored": len(to_review), "cache_hits": hits, "api_calls": len(to_review) - hits},
        "runs": {"general_final": run_reference(general_folder), "sahara_final": run_reference(retail_folder)},
        "reviewed_cases": run_reference(output / "retail_reviewed_cases.jsonl"),
        "scores": {"E0": scorecard(general, retail)},
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved E0 scores and {len(to_review)} reviews ({hits} cached) to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("general_run", type=Path)
    parser.add_argument("retail_run", type=Path)
    parser.add_argument("--allow-api", action="store_true", help="allow up to 50 paid Terra reviews")
    args = parser.parse_args()
    if not args.allow_api:
        parser.error("Terra reviews require --allow-api")
    review_final_baseline(args.general_run, args.retail_run)


if __name__ == "__main__":
    main()
