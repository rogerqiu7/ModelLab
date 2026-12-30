"""Measure streamed Sahara replies from EC2 E4 and GPT-6 Luna under load."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import partial
import json
from itertools import cycle
from math import ceil, isfinite
from statistics import median
from time import perf_counter
from uuid import uuid4

from dotenv import dotenv_values
from httpx import Limits, TransportError
from openai import APIError, APIStatusError, DefaultHttpxClient, OpenAI

from api_inference import API_MODELS, ENV_PATH
from evaluation.compare_hosted import ENDPOINT, FINAL_DATASET, REQUEST_SETTINGS
from evaluation.metrics import score_reply
from evaluation.prompts import PROMPT_VERSION, build_prompt
from evaluation.run import ROOT, load_evaluation_data


RESULTS = ROOT / "results" / "benchmarks"
TASKS = ("ticket_classification", "information_extraction")
PROVIDERS = ("ec2", "luna")
LEVELS = (1, 2, 4, 8, 16)
TIMEOUT_SECONDS = 60
LUNA = API_MODELS["luna"]
REQUESTS = {
    "ec2": REQUEST_SETTINGS,
    "luna": {"model": LUNA["model_id"], "reasoning_effort": "none",
             "max_completion_tokens": REQUEST_SETTINGS["max_tokens"]},
}


def load_workload(limit):
    cases, labels, policies, version, digest = load_evaluation_data(FINAL_DATASET)
    # Alternate the two tasks for the same mix at every load and on both endpoints.
    tasks = [[(case, build_prompt(case, labels, policies))
              for case, group in cases if group == task][:limit] for task in TASKS]
    workload = [item for pair in zip(*tasks, strict=True) for item in pair]
    metadata = {"dataset": FINAL_DATASET, "dataset_version": version,
                "dataset_sha256": digest, "prompt_version": PROMPT_VERSION,
                "case_ids": [case["id"] for case, _ in workload]}
    return workload, labels, metadata


def stream_request(client, provider, labels, origin, number, item):
    case, prompt = item
    # Start the clock when a worker actually sends the request. Local worker
    # queue time is excluded, while network and server wait time are included.
    start = perf_counter()
    row = {"request": number, "case_id": case["id"], "task": case["task"],
           "started_seconds": start - origin, "first_text_seconds": None,
           "last_text_seconds": None, "finish_reason": None, "usage": None}
    parts = []
    try:
        with client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}], stream=True,
            stream_options={"include_usage": True}, **REQUESTS[provider],
        ) as stream:
            for chunk in stream:
                elapsed = perf_counter() - start
                row["returned_model"] = chunk.model
                if chunk.usage is not None:
                    row["usage"] = chunk.usage.model_dump(exclude_none=True)
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta.content:
                    if row["first_text_seconds"] is None:
                        row["first_text_seconds"] = elapsed
                    row["last_text_seconds"] = elapsed
                    parts.append(choice.delta.content)
                if choice.finish_reason is not None:
                    row["finish_reason"] = choice.finish_reason
    except APIStatusError as error:
        row["error"] = f"HTTP {error.status_code}"
    except (APIError, TransportError) as error:
        row["error"] = type(error).__name__

    row["elapsed_seconds"] = perf_counter() - start
    row["reply"] = "".join(parts)
    # Count truncated, empty, or interrupted replies as failures, even if
    # partial text arrived. Keep their usage when the provider reports it.
    if "error" not in row:
        if row["finish_reason"] != "stop" or not row["reply"].strip():
            row["error"] = f"Incomplete reply (finish: {row['finish_reason']})"
        elif provider == "ec2" and row["returned_model"] != REQUESTS[provider]["model"]:
            row["error"] = "Unexpected EC2 model"
        else:
            row["score"] = score_reply(case, row["reply"], labels)
    return row


def distribution(values):
    # Nearest-rank p95 stays within the observed times, even for a small smoke run.
    ordered = sorted(values)
    if not ordered:
        return None
    return {"p50": median(ordered), "p95": ordered[ceil(len(ordered) * 0.95) - 1]}


def summarize(rows, thresholds):
    complete = [row for row in rows if "error" not in row]
    errors = Counter(row["error"] for row in rows if "error" in row)
    events = [(row["started_seconds"], 1) for row in rows]
    events.extend((row["started_seconds"] + row["elapsed_seconds"], -1) for row in rows)
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    # Use the wall time from the first request sent to the last stream drained.
    elapsed = max(time for time, _ in events) - min(time for time, _ in events)
    first = distribution(row["first_text_seconds"] for row in complete)
    last = distribution(row["last_text_seconds"] for row in complete)
    failure_rate = (len(rows) - len(complete)) / len(rows)
    # Keep successful requests' latency and failures separate. A low latency
    # percentile by itself can hide calls that timed out or were rate limited.
    passes = (first is not None and last is not None
              and first["p95"] <= thresholds["p95_first_text_seconds"]
              and last["p95"] <= thresholds["p95_last_text_seconds"]
              and failure_rate <= thresholds["failure_rate"])
    usage = [row["usage"] for row in rows if row["usage"] is not None]
    cache_counts = [item.get("prompt_tokens_details", {}).get("cached_tokens") for item in usage]
    return {
        "requests": len(rows), "completed": len(complete), "failure_rate": failure_rate,
        "errors": errors, "peak_in_flight": peak, "elapsed_seconds": elapsed,
        "first_text_seconds": first, "last_text_seconds": last,
        "completed_requests_per_second": len(complete) / elapsed,
        "correct": sum(row["score"]["correct"] for row in complete), "meets_targets": passes,
        "returned_models": sorted({row["returned_model"] for row in rows if "returned_model" in row}),
        "usage": {"reported_requests": len(usage),
                  "prompt_tokens": sum(item["prompt_tokens"] for item in usage),
                  "completion_tokens": sum(item["completion_tokens"] for item in usage),
                  "cached_prompt_tokens": sum(value for value in cache_counts if value is not None),
                  "cache_tokens_reported_requests": sum(value is not None for value in cache_counts)},
    }


def ec2_health_error(client):
    """Check whether the tunnel can still reach a vLLM serving the E4 adapter."""
    try:
        models = client.with_options(timeout=5).models.list().data
    except APIStatusError as error:
        return f"EC2 endpoint health check returned HTTP {error.status_code}"
    except (APIError, TransportError) as error:
        return f"EC2 endpoint unreachable ({type(error).__name__})"
    if REQUESTS["ec2"]["model"] not in {model.id for model in models}:
        return "EC2 endpoint no longer lists e4"
    return None


def run_level(output, client, provider, workload, labels, concurrency, thresholds, *,
              warmup=False, duration=None):
    origin = perf_counter()
    deadline = origin + duration if duration is not None else float("inf")
    send = partial(stream_request, client, provider, labels, origin)
    # Cycle the same prompts in a timed run. Keep only one task per worker
    # outstanding so the submission window can close without a queued backlog.
    items = enumerate(cycle(workload) if duration is not None else iter(workload), 1)
    rows = []
    stopped = None
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = set()
        probe_after = origin
        while True:
            while stopped is None and len(pending) < concurrency and perf_counter() < deadline:
                request = next(items, None)
                if request is None:
                    break
                try:
                    pending.add(pool.submit(send, *request))
                except RuntimeError as error:
                    stopped = f"Laptop worker start failed: {error}"
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                row = future.result()
                if output is not None:
                    record = {"provider": provider, "concurrency": concurrency, "warmup": warmup, **row}
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                rows.append(row)
                # A failed request can be a timeout, overload, or a broken
                # tunnel. Probe readiness before escalating to another level.
                if (duration is not None and provider == "ec2" and stopped is None
                        and "error" in row and perf_counter() >= probe_after):
                    stopped = ec2_health_error(client)
                    probe_after = perf_counter() + 1
    if duration is not None and provider == "ec2" and stopped is None:
        stopped = ec2_health_error(client)
    if not rows:
        raise RuntimeError(stopped or "No benchmark requests started.")
    result = {"provider": provider, "concurrency": concurrency, **summarize(rows, thresholds)}
    # A low-latency run that never reached the requested load is not a pass
    # for that concurrency level. The report still shows the achieved peak.
    if result["peak_in_flight"] < concurrency:
        result["meets_targets"] = False
    if stopped is not None:
        result.update({"stop_reason": stopped, "meets_targets": False})
    return result


def display_time(stats, percentile):
    return f"{stats[percentile]:.3f}" if stats is not None else "n/a"


def write_report(folder, summary):
    duration = summary["seconds_per_level"]
    load = (f"{duration:g} s submission window per load level" if duration is not None
            else f"{summary['passes_per_level']} pass(es) per load level")
    lines = ["# Stage 4.7 — Hosted Sahara speed and capacity", "",
             f"Workload: {len(summary['workload']['case_ids'])} distinct cases, {load}.", "",
             "| Provider | Target load | Peak in flight | Replies | First text p50 / p95 (s) | "
             "Last text p50 / p95 (s) | Replies/s | Failed | Correct | Meets targets |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for level in summary["levels"]:
        first, last = (" / ".join(display_time(level[key], p) for p in ("p50", "p95"))
                       for key in ("first_text_seconds", "last_text_seconds"))
        lines.append(f"| {level['provider']} | {level['concurrency']} | {level['peak_in_flight']} | "
                     f"{level['completed']}/{level['requests']} | {first} | {last} | "
                     f"{level['completed_requests_per_second']:.2f} | {level['failure_rate']:.1%} | "
                     f"{level['correct']}/{level['requests']} | "
                     f"{'yes' if level['meets_targets'] else 'no'} |")
    for level in summary["levels"]:
        if "stop_reason" in level:
            lines.extend(["", f"Stopped {level['provider']} at concurrency {level['concurrency']}: "
                               f"{level['stop_reason']}."])
    if summary["active_level"] is not None:
        level = summary["active_level"]
        lines.extend(["", f"Latest level started: {level['provider']} at concurrency "
                           f"{level['concurrency']}. No final totals have been saved for it."])
    lines.extend(["", "See `summary.json` for thresholds, elapsed time, and token totals. "
                  "Warm-ups are recorded separately. Confirm a passing EC2 level with a longer run "
                  "before using its throughput to estimate capacity."])
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_summary(folder, summary):
    temporary = folder / "summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(folder / "summary.json")
    write_report(folder, summary)


def benchmark(args):
    workload, labels, metadata = load_workload(args.cases_per_task)
    measured = workload * args.passes
    if args.duration_seconds is None and max(args.concurrency) > len(measured):
        raise ValueError("Each level needs at least as many requests as its concurrency. Increase --passes.")
    providers = PROVIDERS if args.provider == "both" else (args.provider,)
    token = None
    if "luna" in providers:
        token = (dotenv_values(ENV_PATH, interpolate=False).get(LUNA["key_name"]) or "").strip()
        if not token:
            raise ValueError("Set OPENAI_API_KEY in the repository .env file to run Luna.")

    thresholds = {"p95_first_text_seconds": args.first_text_target,
                  "p95_last_text_seconds": args.last_text_target, "failure_rate": args.failure_target}
    started = datetime.now(timezone.utc)
    folder = RESULTS / f"{started:%Y%m%dT%H%M%S}-hosted-serving-{uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    print(f"Saving benchmark to {folder.relative_to(ROOT)}", flush=True)
    warmups, levels = [], []
    endpoints = {"ec2": (ENDPOINT, "local"), "luna": (LUNA["base_url"], token)}
    summary = {"started_at": started.isoformat(), "workload": metadata, "thresholds": thresholds,
               "passes_per_level": args.passes if args.duration_seconds is None else None,
               "seconds_per_level": args.duration_seconds, "concurrency_levels": args.concurrency,
               "request_settings": {name: REQUESTS[name] for name in providers},
               "endpoints": {name: endpoints[name][0] for name in providers},
               "timeout_seconds": TIMEOUT_SECONDS, "warmups": warmups, "levels": levels,
               "providers_with_failed_warmup": [], "active_level": None}
    with ExitStack() as stack:
        output = None if args.summary_only else stack.enter_context(
            (folder / "requests.jsonl").open("x", encoding="utf-8"))
        clients = {}
        for name in providers:
            url, key = endpoints[name]
            # Keep a separate reusable connection pool per provider, sized so
            # connection limits on the laptop don't silently cap concurrency.
            http = DefaultHttpxClient(limits=Limits(max_connections=max(args.concurrency),
                                                    max_keepalive_connections=max(args.concurrency)))
            clients[name] = stack.enter_context(OpenAI(base_url=url, api_key=key, http_client=http,
                                                       timeout=TIMEOUT_SECONDS, max_retries=0))
            print(f"{name}: warming up with one case per task", flush=True)
            warmups.append(run_level(output, clients[name], name, workload[:2], labels, 1,
                                     thresholds, warmup=True))

        ready = [row["provider"] for row in warmups if not row["errors"]]
        summary["providers_with_failed_warmup"] = [name for name in providers if name not in ready]
        save_summary(folder, summary)
        for concurrency in args.concurrency:
            for name in ready.copy():
                work = (f"{len(measured)} requests" if args.duration_seconds is None
                        else f"{args.duration_seconds:g} s of requests")
                print(f"{name}: {work} at concurrency {concurrency}...", flush=True)
                summary["active_level"] = {"provider": name, "concurrency": concurrency}
                save_summary(folder, summary)
                level = run_level(output, clients[name], name, measured, labels, concurrency, thresholds,
                                  duration=args.duration_seconds)
                levels.append(level)
                summary["active_level"] = None
                print(f"  {level['completed']}/{level['requests']} completed | "
                      f"p95 first/last {display_time(level['first_text_seconds'], 'p95')}/"
                      f"{display_time(level['last_text_seconds'], 'p95')} s | "
                      f"{level['completed_requests_per_second']:.2f} replies/s", flush=True)
                if "stop_reason" in level:
                    ready.remove(name)
                    print(f"  Stopping {name} at concurrency {concurrency}: {level['stop_reason']}",
                          flush=True)
                save_summary(folder, summary)

    print(f"Comparison: {(folder / 'comparison.md').relative_to(ROOT)}", flush=True)
    if summary["providers_with_failed_warmup"]:
        raise SystemExit("A provider failed warm-up. See summary.json for its error.")
    if any("stop_reason" in level for level in levels):
        raise SystemExit("The sweep stopped early for a provider. See comparison.md for the level.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("both", *PROVIDERS), default="both")
    parser.add_argument("--concurrency", type=int, nargs="+", default=list(LEVELS))
    parser.add_argument("--cases-per-task", type=int, choices=range(1, 26), metavar="N", default=25)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--passes", type=int, default=1, help="workload repetitions per level")
    size.add_argument("--duration-seconds", type=float, help="time to submit requests per level")
    parser.add_argument("--summary-only", action="store_true", help="skip the per-request log")
    parser.add_argument("--first-text-target", type=float, default=1.0, help="p95 seconds to first text")
    parser.add_argument("--last-text-target", type=float, default=3.0, help="p95 seconds to last text")
    parser.add_argument("--failure-target", type=float, default=0.01, help="maximum failed fraction")
    parser.add_argument("--allow-api", action="store_true", help="allow paid Luna inference")
    args = parser.parse_args()
    if args.passes < 1 or any(level < 1 for level in args.concurrency):
        parser.error("passes and concurrency levels must be positive")
    if args.duration_seconds is not None and (not isfinite(args.duration_seconds) or args.duration_seconds <= 0):
        parser.error("--duration-seconds must be positive and finite")
    if args.concurrency != sorted(set(args.concurrency)):
        parser.error("concurrency levels must be unique and increasing")
    if (not isfinite(args.first_text_target) or not isfinite(args.last_text_target)
            or not 0 < args.first_text_target <= args.last_text_target
            or not 0 <= args.failure_target <= 1):
        parser.error("set positive first/last text targets in order and a failure fraction from 0 to 1")
    if args.provider != "ec2" and not args.allow_api:
        parser.error("Luna inference requires --allow-api")
    try:
        benchmark(args)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
