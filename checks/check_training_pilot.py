"""Measure whether a short Qwen3 adapter training run fits on the laptop."""

import argparse
from hashlib import sha256
import json

from evaluation.prompts import PROMPT_VERSION, build_prompt, load_policies
from training.sft import MODEL, ROOT, SEED, run_sft
from training.sft_data import load_pilot_splits


CASES = ROOT / "data" / "training" / "sahara_pilot.jsonl"


def load_smoke_rows(summary):
    retailer = ROOT / "data" / "retailer"
    labels = json.loads((retailer / "ticket_labels.json").read_text(encoding="utf-8"))["labels"]
    policies = load_policies(retailer / "policies.md")
    text = CASES.read_text(encoding="utf-8")
    summary.update(
        dataset=CASES.relative_to(ROOT).as_posix(),
        dataset_sha256=sha256(text.encode("utf-8")).hexdigest(), prompt_version=PROMPT_VERSION,
    )
    items = [json.loads(line) for line in text.splitlines()]
    return [{"id": case["id"], "prompt": build_prompt(case, labels, policies),
             "completion": case["answer"]} for case in items]


def prepare_pilot_run(args, summary):
    count = args.steps * args.accumulation
    if args.dataset == "sahara":
        train_rows, validation_rows, data = load_pilot_splits(count, SEED)
        summary["datasets"] = data
        print(f"Using {len(train_rows)} training examples once and {len(validation_rows)} validation examples.")
        return train_rows, validation_rows, list(range(count))

    # The hardware probe repeats its small fixture to measure GPU use.
    train_rows = load_smoke_rows(summary)
    return train_rows, [], [index % len(train_rows) for index in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("smoke", "sahara"), default="smoke",
                        help="run the hardware smoke pilot or the reviewed Sahara pilot")
    parser.add_argument("--precision", choices=("4bit", "16bit"), default="4bit")
    parser.add_argument("--steps", type=int, default=20, help="optimizer updates (default: 20)")
    parser.add_argument("--accumulation", type=int, default=8, help="examples per update (default: 8)")
    parser.add_argument("--max-length", type=int, default=384, help="sequence limit (default: 384)")
    args = parser.parse_args()
    if min(args.steps, args.accumulation, args.max_length) < 1:
        parser.error("steps, accumulation and max length must be positive")

    run_label = f"{MODEL}-{args.precision}"
    if args.dataset == "sahara":
        run_label += "-sahara-pilot"
    run_sft(args, prepare_pilot_run, run_label)


if __name__ == "__main__":
    main()
