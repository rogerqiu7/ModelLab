"""Stage the public Sahara dataset without modifying the experiment inputs."""

import argparse
import json
from pathlib import Path
from shutil import copy2


ROOT = Path(__file__).resolve().parents[2]
CARD = Path(__file__).with_name("sahara") / "README.md"

# Include the exact training and evaluation inputs, their provenance, and the
# retailer materials needed to interpret them. Run logs stay in ModelLab.
RELEASE_FILES = (
    "data/training/stage2/distilled_train.jsonl",
    "data/training/stage2/distilled_validation.jsonl",
    "data/training/stage2/dpo_train.jsonl",
    "data/training/stage2/dpo_validation.jsonl",
    "data/training/stage2/cases_train.jsonl",
    "data/training/stage2/cases_validation.jsonl",
    "data/training/stage2/manifest.json",
    "data/training/stage2/teacher_manifest.json",
    "data/evaluation/sahara_dev.jsonl",
    "data/evaluation/sahara_final.jsonl",
    "data/evaluation/manifest.json",
    "data/retailer/policies.md",
    "data/retailer/tasks.md",
    "data/retailer/ticket_labels.json",
    "data/retailer/extraction.schema.json",
)


def write_viewer_split(output, filename):
    """Give nested fields a consistent type for the Hub dataset viewer."""
    original = output / "data" / "evaluation" / filename
    with original.open(encoding="utf-8") as source, (output / "viewer" / filename).open(
        "w", encoding="utf-8", newline="\n"
    ) as destination:
        for line in source:
            row = json.loads(line)
            # Answers vary by task. Keep the original file for the evaluator.
            # The viewer uses one schema for both splits, including overrides.
            row.setdefault("policy_overrides", {})
            for field in ("expected", "facts", "policy_overrides"):
                row[field] = json.dumps(row[field], ensure_ascii=False)
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New staging directory")
    output = parser.parse_args().output.resolve()

    # Require a fresh folder so an upload cannot pick up files from an older release.
    output.mkdir(parents=True)
    for filename in RELEASE_FILES:
        destination = output / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy2(ROOT / filename, destination)
    copy2(CARD, output / "README.md")

    (output / "viewer").mkdir()
    for filename in ("sahara_dev.jsonl", "sahara_final.jsonl"):
        write_viewer_split(output, filename)

    print(f"Staged {len(RELEASE_FILES) + 3} files in {output}")


if __name__ == "__main__":
    main()
