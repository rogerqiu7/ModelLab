"""Create Sahara cases, reference answers, and DPO preference pairs."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

from checks.check_evaluation_data import case_key, require
from evaluation.metrics import score_reply
from evaluation.prompts import PROMPT_VERSION, build_prompt, load_policies
from training.scenarios import TRAIN, VALIDATION


DATA = Path(__file__).resolve().parents[1] / "data"
OUTPUT = DATA / "training" / "stage2"
TASKS = ("ticket_classification", "information_extraction", "policy_qa", "support_reply")
PRODUCTS = ("Studio Soundbar", "Compact Projector", "Desk Radio", "Travel Speaker",
            "Pocket Recorder", "Kitchen Timer", "Bedside Clock", "Smart Plug",
            "Portable Monitor", "USB Microphone", "Desktop Fan", "Digital Metronome")
INTRO = ("", "Could you help with my order? ", "A quick question for support. ",
         "I'd appreciate some guidance. ", "I'm contacting you about a purchase. ")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path, items):
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
                    encoding="utf-8")


def fingerprint(path):
    return sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def resources():
    retailer = DATA / "retailer"
    labels = json.loads((retailer / "ticket_labels.json").read_text(encoding="utf-8"))["labels"]
    return labels, load_policies(retailer / "policies.md")


def build_split(split, scenarios, variants):
    for index, scenario in enumerate(scenarios):
        for variant in range(variants):
            product = PRODUCTS[(index * 5 + variant + (split == "validation") * 3) % len(PRODUCTS)]
            order = f"00{(4000 if split == 'validation' else 2000) + index * 11 + variant}"
            tracking = f"TRK-{70000 + int(order)}"
            message = INTRO[variant] + scenario.message.format(product=product)
            base = {
                "scenario_id": f"sft-{scenario.name}-{variant + 1}",
                "family": scenario.name, "split": split, "source": "project_rules_v1",
                "policy_version": "1.0",
            }
            for task in TASKS:
                facts = {}
                if scenario.name == "missing_after_search":
                    # Prior searches alone do not distinguish late delivery
                    # from a package marked delivered and still missing.
                    facts["tracking_status"] = "delivered"
                policy_ids = []
                customer_message = message
                if task == "ticket_classification":
                    expected = scenario.issue
                    # Add cases outside the policy workflows to exercise routing.
                    special = {
                        ("opened_return", 4): (f"Where can I read the power specifications for the {product}?", "product_inquiry"),
                        ("cancel_unshipped", 4): (f"I can't sign in to see the {product} purchase in my account.", "account_issue"),
                        ("charges_unknown", 4): (f"I'd like to suggest a redesign of the {product} packaging.", "needs_review"),
                        ("unknown_seal", 1): (f"Does the {product} include batteries in the box?", "product_inquiry"),
                    }
                    customer_message, expected = special.get((scenario.name, variant), (message, expected))
                    answer, rejected = expected, f"The appropriate label is {expected}."
                elif task == "information_extraction":
                    # Vary where the order ID appears and omit it in some cases.
                    order_present = variant != 0
                    if variant in (2, 4):
                        customer_message += f" Order {order}."
                    elif order_present:
                        facts["order_id"] = order
                    customer_message += f" My delivery reference is {tracking}."
                    expected = {"order_id": order if order_present else None,
                                "product": product, "issue": scenario.issue}
                    answer = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
                    rejected = json.dumps({**expected, "order_id": tracking}, ensure_ascii=False)
                else:
                    facts = scenario.facts
                    policy_ids = [scenario.policy]
                    expected = {"reference": scenario.explanation, "avoid_example": scenario.rejected}
                    if task == "policy_qa":
                        customer_message += " " + scenario.question
                        expected["decision"] = scenario.decision
                        answer = f"{scenario.decision} — {scenario.explanation}"
                        wrong = "ineligible" if scenario.decision == "eligible" else "eligible"
                        rejected = f"{wrong} — {scenario.rejected}"
                    else:
                        answer = scenario.support.format(product=product)
                        expected["reference"] = answer
                        rejected = scenario.rejected
                yield {
                    **base, "id": f"{base['scenario_id']}-{task}", "task": task,
                    "customer_message": customer_message, "facts": facts, "policy_ids": policy_ids,
                    "expected": expected, "answer": answer, "rejected": rejected,
                }


def validate(cases):
    labels, policies = resources()
    evaluation = DATA / "evaluation"
    evaluation_manifest = json.loads((evaluation / "manifest.json").read_text(encoding="utf-8"))
    for name, expected_hash in evaluation_manifest["retailer_files"].items():
        require(fingerprint(DATA / "retailer" / name) == expected_hash, f"Retailer data changed: {name}")
    # Read frozen files only for a mechanical overlap check; their answers
    # never enter the teacher prompts, references, or DPO choices.
    reserved = rows(DATA / "retailer" / "examples.jsonl") + rows(DATA / "training" / "sahara_pilot.jsonl")
    for name in evaluation_manifest["datasets"]:
        reserved.extend(rows(evaluation / name))
    reserved_ids = {row["id"] for row in reserved}
    reserved_scenarios = {row.get("scenario_id") for row in reserved}
    reserved_inputs = {case_key(row) for row in reserved}
    seen_prompts = set()
    seen_ids = set()
    family_splits = {}
    for case in cases:
        identifier = case["id"]
        require(identifier not in reserved_ids | seen_ids, f"Duplicate case ID: {identifier}")
        require(case["scenario_id"] not in reserved_scenarios, f"Reserved scenario: {identifier}")
        require(case_key(case) not in reserved_inputs, f"Reserved case input: {identifier}")
        split = family_splits.setdefault(case["family"], case["split"])
        require(split == case["split"], f"Family crosses splits: {identifier}")
        prompt = build_prompt(case, labels, policies)
        require(prompt not in seen_prompts, f"Duplicate rendered prompt: {identifier}")
        require(score_reply(case, case["answer"], labels).get("correct", True),
                f"Independent answer failed: {identifier}")
        require(case["answer"] != case["rejected"], f"Identical preference responses: {identifier}")
        require(not score_reply(case, case["rejected"], labels).get("correct", False),
                f"Rejected answer passed automatic checks: {identifier}")
        seen_ids.add(identifier)
        seen_prompts.add(prompt)


def build():
    datasets = {"train": list(build_split("train", TRAIN, 5)),
                "validation": list(build_split("validation", VALIDATION, 2))}
    validate([case for cases in datasets.values() for case in cases])
    labels, policies = resources()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "1.0", "prompt_version": PROMPT_VERSION, "files": {}}
    for split, cases in datasets.items():
        rng = random.Random(42)
        cases_path = OUTPUT / f"cases_{split}.jsonl"
        dpo_path = OUTPUT / f"dpo_{split}.jsonl"
        counts = Counter(case["task"] for case in cases)
        require(counts == dict.fromkeys(TASKS, 75 if split == "train" else 16),
                f"Wrong task counts for {split}")
        write_jsonl(cases_path, cases)
        # Choose a balanced subset within each existing split. No preference
        # example introduces a case from the evaluation or opposite split.
        pairs = []
        for task in TASKS:
            amount = 40 if split == "train" else 10
            for case in rng.sample([row for row in cases if row["task"] == task], amount):
                pairs.append({"id": case["id"], "prompt": build_prompt(case, labels, policies),
                              "chosen": case["answer"], "rejected": case["rejected"],
                              "source": case["source"]})
        rng.shuffle(pairs)
        write_jsonl(dpo_path, pairs)
        for path, size in ((cases_path, len(cases)), (dpo_path, len(pairs))):
            manifest["files"][path.name] = {"count": size, "sha256": fingerprint(path)}
        print(f"{split}: {len(cases)} cases ({dict(counts)}), {len(pairs)} preference pairs")
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
