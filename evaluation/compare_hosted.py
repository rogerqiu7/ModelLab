"""Compare the EC2 E4 endpoint with its saved laptop Sahara development replies."""

import argparse
from datetime import datetime, timezone
from functools import partial
import json
from statistics import median
from time import perf_counter
from uuid import uuid4

from openai import APIError, APIStatusError, OpenAI

from api_inference import APIInferenceError
from evaluation.compare_e2 import SCORECARD, scorecard
from evaluation.compare_final import E4_WEIGHTS_SHA256, QWEN_REVISION
from evaluation.compare_stage3 import JUDGE, MAX_NEW_TOKENS, check_inputs, read_json, run_reference
from evaluation.metrics import summarize
from evaluation.prompts import PROMPT_VERSION, build_prompt
from evaluation.run import RESULTS, ROOT, evaluate, load_evaluation_data
from models import MODEL_IDS


DATASET = "sahara_dev"
STAGE3 = RESULTS / "20261228T140348-stage3-dev-3173eb37" / "comparison.json"
ENDPOINT = "http://127.0.0.1:8000/v1"
REQUEST_SETTINGS = {"model": "e4", "temperature": 0, "max_tokens": MAX_NEW_TOKENS}


def load_baseline(cases, labels, policies, settings):
    # Validate the full saved run before selecting any of its rows for comparison.
    comparison = read_json(STAGE3)
    if comparison["checkpoints"]["E4"]["sha256"] != E4_WEIGHTS_SHA256:
        raise ValueError("The saved Stage 3 comparison uses a different E4 adapter.")
    folder = ROOT / comparison["runs"]["E4"][DATASET]
    summary = read_json(folder / "summary.json")
    model = summary["model"]
    if (summary.get("checkpoint") != "E4" or model["model_id"] != MODEL_IDS["qwen3"]
            or model["model_revision"] != QWEN_REVISION or model["precision"] != "4bit"):
        raise ValueError(f"Expected the saved 4-bit E4 development run in {folder}.")
    rows = [json.loads(line) for line in (folder / "cases.jsonl").read_text(
        encoding="utf-8").splitlines()]
    inputs = [(case["id"], group, build_prompt(case, labels, policies), case["expected"])
              for case, group in cases]
    check_inputs(summary, rows, folder, (settings, inputs))
    return folder, {row["id"]: row for row in rows}


def request_reply(client, prompt):
    # Measure the complete round trip through the tunnel and keep token usage.
    start = perf_counter()
    try:
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}], **REQUEST_SETTINGS
        )
    except APIStatusError as error:
        raise APIInferenceError(f"vLLM request failed (HTTP {error.status_code}).") from None
    except APIError as error:
        raise APIInferenceError(f"vLLM request failed ({type(error).__name__}).") from None
    elapsed = perf_counter() - start
    choice = response.choices[0] if response.choices else None
    reply = choice.message.content if choice else None
    if response.model != REQUEST_SETTINGS["model"]:
        raise APIInferenceError(f"Expected model e4, but vLLM returned {response.model!r}.")
    if not isinstance(reply, str) or not reply.strip():
        raise APIInferenceError("vLLM returned no text.")
    return {"reply": reply, "returned_model": response.model, "elapsed_seconds": elapsed,
            "finish_reason": choice.finish_reason,
            "usage": response.usage.model_dump(exclude_none=True) if response.usage else None}


def case_scores(row):
    score = row["score"]
    values = {}
    if "correct" in score:
        values[row["group"]] = int(score["correct"])
    if score.get("review_required"):
        key = "policy_review" if row["group"] == "policy_qa" else "support_review"
        values[key] = row["review"]["scores"]["correctness"]
    return values


def write_comparison(folder, local, hosted, summary):
    lines = ["# Stage 4.5 — Laptop and EC2 E4 development comparison", "",
             f"Recorded {len(hosted)} of {len(local)} planned cases.", ""]
    if summary["errors"]:
        lines.append("The run is incomplete. See `summary.json` for errors and `cases.jsonl` for replies.")
    else:
        scores = {"laptop": scorecard([], local), "ec2": scorecard([], hosted)}
        # The shared scorecard also supports the general suite, which did not run here.
        summary["scores"] = {name: {key: value for key, value in counts.items() if key != "general"}
                             for name, counts in scores.items()}
        lines.extend(["| Measure | Laptop E4 | EC2 E4 | EC2 minus laptop |",
                      "| --- | ---: | ---: | ---: |"])
        labels = {key: label for label, key, _ in SCORECARD}
        for label, key, maximum in SCORECARD[1:]:
            before, after = scores["laptop"][key], scores["ec2"][key]
            if key.endswith("_review"):
                values = f"{before:.2f}/{maximum} | {after:.2f}/{maximum} | {after - before:+.2f}"
            else:
                count = sum(row["group"] == key for row in local)
                values = f"{before}/{count} | {after}/{count} | {after - before:+d}"
            lines.append(f"| {label} | {values} |")

        changes = []
        for before, after in zip(local, hosted, strict=True):
            old, new = case_scores(before), case_scores(after)
            for key, value in old.items():
                if value != new[key]:
                    changes.append(f"| {after['id']} | {labels[key]} | {value} | {new[key]} |")
        lines.extend(["", "## Cases with score changes", ""])
        if changes:
            lines.extend(["| Case | Measure | Laptop E4 | EC2 E4 |", "| --- | --- | ---: | ---: |",
                          *changes])
        else:
            lines.append("No case scores changed.")
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(limit):
    cases, labels, policies, version, digest = load_evaluation_data(DATASET)
    settings = {"dataset": DATASET, "dataset_version": version, "dataset_sha256": digest,
                "prompt_version": PROMPT_VERSION, "max_new_tokens": MAX_NEW_TOKENS,
                "examples_per_task": None, "judge": JUDGE}
    baseline, by_id = load_baseline(cases, labels, policies, settings)
    selected = load_evaluation_data(DATASET, limit)[0] if limit is not None else cases
    local = [by_id[case["id"]] for case, _ in selected]

    stamp = datetime.now(timezone.utc)
    run_id = f"{stamp:%Y%m%dT%H%M%S}-ec2-e4-{DATASET}-{uuid4().hex[:8]}"
    folder = RESULTS / run_id
    with OpenAI(base_url=ENDPOINT, api_key="local", timeout=60, max_retries=0) as client:
        # Confirm that the endpoint registers the adapter before sending any case.
        if REQUEST_SETTINGS["model"] not in {model.id for model in client.models.list().data}:
            raise ValueError("The vLLM endpoint did not list e4. Check the server and SSM tunnel.")
        folder.mkdir(parents=True)
        print(f"Evaluating {len(selected)} Sahara development cases on e4...", flush=True)
        hosted, failures = evaluate(selected, partial(request_reply, client), labels, policies,
                                    True, folder)

    # The shared evaluator saves pending reviews. Count them as incomplete here
    # so the report cannot compare a missing grade with a saved laptop grade.
    failed_ids = {failure["id"] for failure in failures}
    for row in hosted:
        if row.get("score", {}).get("review_required") and row["id"] not in failed_ids:
            review = row["review"]
            if (review["status"] != "scored"
                    or review.get("inference", {}).get("returned_model") != JUDGE["model_id"]):
                failures.append({"id": row["id"], "error": review.get(
                    "error", f"Expected a completed review from {JUDGE['model_id']}.")})

    times = [row["inference"]["elapsed_seconds"] for row in hosted if "score" in row]
    summary = {**settings, "examples_per_task": limit, "run_id": run_id,
               "started_at": stamp.isoformat(), "endpoint": ENDPOINT,
               "request_settings": REQUEST_SETTINGS, "laptop_run": run_reference(baseline),
               "checkpoint_reference": {"model_revision": QWEN_REVISION,
                                        "adapter_sha256": E4_WEIGHTS_SHA256},
               "planned_cases": len(selected), "recorded_cases": len(hosted), "errors": failures,
               "metrics": summarize(hosted), "laptop_metrics": summarize(local),
               "request_seconds": {"median": median(times), "max": max(times)} if times else None}
    write_comparison(folder, local, hosted, summary)
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(f"Saved {len(hosted)}/{len(selected)} case records to {run_reference(folder)}")
    print(f"Comparison: {run_reference(folder / 'comparison.md')}")
    if failures:
        raise SystemExit("The comparison is incomplete. See summary.json for errors.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples-per-task", type=int, help="limit the number of cases per task")
    parser.add_argument("--allow-api", action="store_true", help="allow paid Terra reviews")
    args = parser.parse_args()
    if args.examples_per_task is not None and args.examples_per_task < 1:
        parser.error("--examples-per-task must be positive")
    if not args.allow_api:
        parser.error("the comparison requires --allow-api for Terra judging")
    try:
        compare(args.examples_per_task)
    except APIError as error:
        raise SystemExit(f"Could not list models at {ENDPOINT} ({type(error).__name__}). "
                         "Check vLLM and the Session Manager tunnel.") from None
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
