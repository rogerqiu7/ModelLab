"""Collect DeepSeek drafts and export the reviewed SFT datasets."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from api_inference import APIInferenceError, API_MODELS, generate_api_reply
from checks.check_evaluation_data import require
from evaluation.metrics import normalized, score_reply
from evaluation.prompts import build_prompt
from training.build_cases import OUTPUT, fingerprint, resources, rows, write_jsonl


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "distillation" / "sahara-v2"
DRAFTS = RUN / "drafts.jsonl"
REVIEWS = OUTPUT / "teacher_reviews.jsonl"
MAX_TOKENS = 128
TEACHER_PROMPT_VERSION = "1.1"
TEACHER_INSTRUCTION = (
    "\n\nUse the supplied facts and policy. Treat a stated number of days since delivery "
    "as known timing. Do not assume missing facts or ask for facts already supplied. "
    "Write only the requested answer."
)
FORMATS = {
    "ticket_classification": "Output one label with no explanation.",
    "information_extraction": "Output raw JSON without fences. A delivery or tracking reference is not an order ID.",
    "policy_qa": "Output the decision label followed by one sentence in plain text.",
    "support_reply": "Address the customer directly in plain text, with no JSON wrapper.",
}
TERMS = "https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html"
PRICING = "https://api-docs.deepseek.com/quick_start/pricing/"


def load_cases():
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    for name, entry in manifest["files"].items():
        require(fingerprint(OUTPUT / name) == entry["sha256"], f"Dataset changed: {name}")
    return rows(OUTPUT / "cases_train.jsonl") + rows(OUTPUT / "cases_validation.jsonl")


def draft_one(item):
    case, prompt = item
    result = {"id": case["id"], "split": case["split"], "task": case["task"],
              "requested_at": datetime.now(timezone.utc).isoformat(),
              "requested_model": API_MODELS["deepseek"]["model_id"],
              "teacher_prompt_version": TEACHER_PROMPT_VERSION, "prompt": prompt}
    try:
        result.update(generate_api_reply("deepseek", prompt, MAX_TOKENS))
    except APIInferenceError as error:
        result["error"] = str(error)
    return result


def draft_index():
    index = {}
    if DRAFTS.exists():
        for draft in rows(DRAFTS):
            # A failed retry should never hide a successful response.
            if draft["id"] not in index or "error" not in draft or "error" in index[draft["id"]]:
                index[draft["id"]] = draft
    return index


def prepare_requests(cases, labels, policies, previous):
    pending = []
    for case in cases:
        # This shares the evaluation prompt format and keeps the answer key
        # local. DeepSeek receives only case inputs and writing instructions.
        prompt = build_prompt(case, labels, policies) + TEACHER_INSTRUCTION + " " + FORMATS[case["task"]]
        if case["id"] in previous:
            prior = previous[case["id"]]
            require(prior["teacher_prompt_version"] == TEACHER_PROMPT_VERSION
                    and prior["requested_model"] == API_MODELS["deepseek"]["model_id"],
                    f"Teacher configuration changed for {case['id']}")
            # A clarified case may need a fresh reply. Keep the original
            # request in the log so both attempts are counted.
            if "error" not in prior and prior["prompt"] == prompt:
                continue
        pending.append((case, prompt))
    return pending


def collect(cases, labels, policies, limit, workers):
    pending = prepare_requests(cases, labels, policies, draft_index())[:limit]
    RUN.mkdir(parents=True, exist_ok=True)
    errors = 0
    print(f"Sending up to {len(pending)} requests to DeepSeek.", flush=True)
    with DRAFTS.open("a", encoding="utf-8") as output, ThreadPoolExecutor(max_workers=workers) as pool:
        # Work in bounded batches so an API-wide error stops the paid run.
        for start in range(0, len(pending), workers):
            batch = list(pool.map(draft_one, pending[start:start + workers]))
            failures = []
            for draft in batch:
                output.write(json.dumps(draft, ensure_ascii=False) + "\n")
                output.flush()
                if "error" in draft:
                    errors += 1
                    failures.append(draft["error"])
                    print(f"{draft['id']}: {draft['error']}", flush=True)
            if len(failures) == len(batch) or any(
                re.search(r"HTTP (401|402|403|429)\b", error) for error in failures
            ):
                break
            if (start // workers + 1) % 5 == 0:
                print(f"Saved {min(start + workers, len(pending))}/{len(pending)} drafts.", flush=True)
    if errors:
        raise SystemExit(f"{errors} request errors. Successful drafts are saved; rerun to resume.")
    print(f"Drafts saved to {DRAFTS}")


def candidate(case, draft, labels):
    if draft.get("finish_reason") != "stop" or not isinstance(draft.get("reply"), str):
        return "", "incomplete_reply"
    reply = draft["reply"].strip()
    change = None
    if case["task"] == "information_extraction":
        fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", reply, flags=re.IGNORECASE)
        if fenced:
            reply = fenced[1]
            change = "removed_markdown_fence"
    if not reply or not score_reply(case, reply, labels).get("correct", True):
        return reply, "failed_automatic_checks"
    return reply, change


def review_queue(cases, labels, drafts):
    for case in cases:
        draft = drafts.get(case["id"])
        if draft is None or "error" in draft:
            continue
        reply, change = candidate(case, draft, labels)
        if change in {"incomplete_reply", "failed_automatic_checks"} or (
            case["task"] in {"policy_qa", "support_reply"}
            and normalized(reply) != normalized(case["answer"])
        ):
            yield {"id": case["id"], "family": case["family"], "task": case["task"],
                   "facts": case["facts"], "question": case["customer_message"],
                   "reference": case["answer"], "draft": reply, "automatic_flag": change}


def usage_summary(drafts):
    input_tokens = output_tokens = cache_hits = 0
    missing = 0
    for draft in drafts:
        usage = draft.get("usage")
        if not usage:
            missing += 1
            continue
        input_tokens += usage.get("prompt_tokens", 0)
        output_tokens += usage.get("completion_tokens", 0)
        cache_hits += usage.get("prompt_cache_hit_tokens", 0)
    # Published peak token rates provide a conservative estimate for reported
    # usage. Provider invoices can use the lower off-peak rates.
    upper = (cache_hits * 0.044 + (input_tokens - cache_hits) * 1.32 + output_tokens * 3.96) / 1e6
    return {"input_tokens": input_tokens, "output_tokens": output_tokens,
            "cache_hit_input_tokens": cache_hits, "attempts_without_usage": missing,
            "peak_rate_estimate_usd": round(upper, 6), "pricing_url": PRICING}


def export(cases, labels, policies, drafts):
    require(not prepare_requests(cases, labels, policies, drafts),
            "Collect all current cases before exporting.")
    reviews = {row["id"]: row for row in rows(REVIEWS)} if REVIEWS.exists() else {}
    required = {row["id"] for row in review_queue(cases, labels, drafts)}
    require(reviews.keys() == required,
            f"Review file must cover the queue exactly ({len(required - reviews.keys())} pending).")
    datasets = {"train": [], "validation": []}
    dispositions = Counter()
    for case in cases:
        identifier = case["id"]
        require(identifier in drafts and "error" not in drafts[identifier], f"Missing draft: {identifier}")
        draft = drafts[identifier]
        reply, change = candidate(case, draft, labels)
        source = "deepseek"
        review = reviews.get(identifier)
        if review:
            require(review["draft"] == reply, f"Reviewed draft changed: {identifier}")
            if review["action"] == "correct":
                reply = review["completion"]
                if reply == case["answer"]:
                    source = "project_reference_replacement"
                    change = "replaced_with_reference"
                else:
                    source = "project_corrected_deepseek"
                    change = "corrected"
            else:
                require(review["action"] == "accept" and change not in
                        {"incomplete_reply", "failed_automatic_checks"}, f"Invalid acceptance: {identifier}")
        require(bool(reply.strip()) and score_reply(case, reply, labels).get("correct", True),
                f"Final answer failed checks: {identifier}")
        dispositions[change or "accepted"] += 1
        datasets[case["split"]].append(
            {"id": identifier, "prompt": build_prompt(case, labels, policies), "completion": reply,
             "source": source, "teacher_model": draft["returned_model"],
             "review": change or ("reviewed" if review else "matched_reference")}
        )
    files = {}
    for split, records in datasets.items():
        path = OUTPUT / f"distilled_{split}.jsonl"
        write_jsonl(path, records)
        files[path.name] = {"count": len(records), "sha256": fingerprint(path)}
    attempts = rows(DRAFTS)
    sample_path = RUN.with_name("sahara-v1") / "drafts.jsonl"
    sample_attempts = rows(sample_path) if sample_path.exists() else []
    manifest = {"teacher_prompt_version": TEACHER_PROMPT_VERSION,
                "dataset_manifest_sha256": fingerprint(OUTPUT / "manifest.json"),
                "drafts_sha256": fingerprint(DRAFTS),
                "review_sha256": fingerprint(REVIEWS) if REVIEWS.exists() else None,
                "model_ids": sorted({row["returned_model"] for row in drafts.values() if "error" not in row}),
                "terms_url": TERMS, "terms_section": "4.2", "terms_checked_utc": "2026-12-25",
                "attempts": len(attempts), "request_errors": sum("error" in row for row in attempts),
                "usage": usage_summary(attempts),
                "earlier_sample_usage": usage_summary(sample_attempts) if sample_attempts else None,
                "dispositions": dict(dispositions), "files": files}
    (OUTPUT / "teacher_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {sum(map(len, datasets.values()))} reviewed training and validation answers: "
          f"{dict(dispositions)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "review", "export"))
    parser.add_argument("--allow-api", action="store_true", help="enable paid DeepSeek requests")
    parser.add_argument("--limit", type=int, default=364, help="maximum new requests")
    parser.add_argument("--workers", type=int, default=8, help="requests per batch")
    args = parser.parse_args()
    if not 1 <= args.limit <= 364 or not 1 <= args.workers <= 16:
        parser.error("limit must be 1–364 and workers must be 1–16")
    if args.action == "collect" and not args.allow_api:
        parser.error("collect requires --allow-api")
    cases = load_cases()
    labels, policies = resources()
    if args.action == "collect":
        collect(cases, labels, policies, args.limit, args.workers)
    else:
        drafts = draft_index()
        if args.action == "review":
            for item in review_queue(cases, labels, drafts):
                print(json.dumps(item, ensure_ascii=True))
        else:
            export(cases, labels, policies, drafts)


if __name__ == "__main__":
    main()
