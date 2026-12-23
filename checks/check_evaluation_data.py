"""Check the Phase 1.4 datasets and their frozen file fingerprints."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


DATA = Path(__file__).resolve().parents[1] / "data"


def read_text(path):
    # Python normalizes CRLF to LF so a Windows checkout keeps the same hash.
    return path.read_text(encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def case_key(row):
    # Compare the actual case inputs without looking at the answer key.
    prompt = row.get("customer_message", row.get("prompt", ""))
    return json.dumps(
        [" ".join(prompt.casefold().split()), row.get("facts"), row.get("policy_ids"),
         row.get("policy_overrides")],
        sort_keys=True,
    )


def check_sahara(row, labels, schema, policy_ids, policy_version):
    task = row["task"]
    expected = row["expected"]
    require(is_text(row["customer_message"]) and isinstance(row["facts"], dict),
            "expected a customer message and facts object")
    require(row["policy_version"] == policy_version, "wrong policy version")
    references = row["policy_ids"]
    require(isinstance(references, list) and set(references) <= policy_ids,
            "unknown or invalid policy references")
    require(bool(references) == (task in {"policy_qa", "support_reply"}),
            "wrong policy references for this task")
    overrides = row.get("policy_overrides", {})
    require(isinstance(overrides, dict) and set(overrides) <= set(references)
            and all(is_text(text) for text in overrides.values()),
            "a replacement policy must use a referenced ID and have text")

    if task == "ticket_classification":
        require(isinstance(expected, str) and expected in labels, "unknown ticket label")
    elif task == "information_extraction":
        # Check Sahara's three required string-or-null fields and issue vocabulary.
        require(isinstance(expected, dict) and set(expected) == set(schema["required"]),
                "wrong extraction fields")
        require(all(value is None or is_text(value) for value in expected.values()),
                "extraction fields must be strings or null")
        require(expected["issue"] is None or expected["issue"] in labels - {"needs_review"},
                "invalid extraction issue")
    elif task in {"policy_qa", "support_reply"}:
        require(isinstance(expected, dict), "expected a review checklist")
        for key in ("must_cover", "must_avoid"):
            points = expected[key]
            require(isinstance(points, list) and points and all(map(is_text, points)),
                    f"missing or invalid {key} checklist")
        if task == "policy_qa":
            require(expected["decision"] in {"eligible", "ineligible", "need_info"},
                    "unknown policy decision")
        else:
            require(is_text(expected["example_reply"]), "missing example support reply")
    else:
        raise ValueError(f"unknown Sahara task {task!r}")


def main():
    try:
        check_datasets()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Evaluation data check failed: {error}") from None


def check_datasets():
    evaluation = DATA / "evaluation"
    retailer = DATA / "retailer"
    manifest = json.loads(read_text(evaluation / "manifest.json"))
    for name, expected_hash in manifest["retailer_files"].items():
        actual = sha256(read_text(retailer / name).encode("utf-8")).hexdigest()
        require(actual == expected_hash, f"retailer specification changed: {name}")

    taxonomy = json.loads(read_text(retailer / "ticket_labels.json"))
    labels = set(taxonomy["labels"])
    schema = json.loads(read_text(retailer / "extraction.schema.json"))
    policies = read_text(retailer / "policies.md")
    policy_ids = set(re.findall(r"^## ([A-Z]+-\d+) ", policies, re.M))
    policy_version, = re.findall(r"Policy version `([^`]+)`", policies)

    # Reserve the worked examples and keep each scenario family in one split.
    illustrations = [json.loads(line) for line in read_text(retailer / "examples.jsonl").splitlines()]
    seen_ids = {row["id"] for row in illustrations}
    scenario_splits = dict.fromkeys((row["scenario_id"] for row in illustrations), "illustration")
    seen_cases = {case_key(row) for row in illustrations}
    for name, entry in manifest["datasets"].items():
        content = read_text(evaluation / name)
        require(sha256(content.encode("utf-8")).hexdigest() == entry["sha256"],
                f"dataset fingerprint changed: {name}")
        counts = Counter()
        for number, line in enumerate(content.splitlines(), start=1):
            try:
                row = json.loads(line)
                require(row["split"] == entry["split"], "wrong split")
                require(row["source"] == manifest["source"], "wrong source")
                require(is_text(row["id"]) and row["id"] not in seen_ids, "missing or duplicate ID")
                require(is_text(row["scenario_id"]), "missing scenario ID")
                prior = scenario_splits.setdefault(row["scenario_id"], row["split"])
                require(prior == row["split"], "scenario crosses splits")

                if entry["suite"] == "sahara":
                    check_sahara(row, labels, schema, policy_ids, policy_version)
                    counts[row["task"]] += 1
                else:
                    require(is_text(row["prompt"]), "missing general prompt")
                    expected = row["expected"]
                    if row["category"] == "structured_output":
                        require(isinstance(expected, (dict, list)), "expected a JSON object or array")
                    else:
                        require(is_text(expected), "missing expected answer")
                    counts[row["category"]] += 1

                key = case_key(row)
                require(key not in seen_cases, "duplicate case input")
                seen_cases.add(key)
                seen_ids.add(row["id"])
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{name}, line {number}: {error}") from None

        require(counts.total() == entry["count"] and counts == entry["counts"],
                f"dataset counts differ from the manifest: {name}")
        print(f"{name}: {counts.total()} cases OK ({entry['status']})")

    print(f"Evaluation data version {manifest['version']}: OK")


if __name__ == "__main__":
    main()
