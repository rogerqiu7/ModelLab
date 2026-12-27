"""Verify and load the reviewed Sahara training and validation files."""

from collections import Counter
import json
import random

from checks.check_evaluation_data import require
from training.build_cases import OUTPUT, TASKS, fingerprint, rows


def load_reviewed_splits():
    manifest_path = OUTPUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    teacher = json.loads((OUTPUT / "teacher_manifest.json").read_text(encoding="utf-8"))
    require(fingerprint(manifest_path) == teacher["dataset_manifest_sha256"],
            "The reviewed files were exported for a different case manifest.")

    splits = {}
    metadata = {"prompt_version": manifest["prompt_version"]}
    for split, count in (("train", 300), ("validation", 64)):
        case_path = OUTPUT / f"cases_{split}.jsonl"
        answer_path = OUTPUT / f"distilled_{split}.jsonl"
        case_hash = manifest["files"][case_path.name]["sha256"]
        answer_hash = teacher["files"][answer_path.name]["sha256"]
        require(fingerprint(case_path) == case_hash, f"File changed: {case_path.name}")
        require(fingerprint(answer_path) == answer_hash, f"File changed: {answer_path.name}")
        cases = rows(case_path)
        answers = rows(answer_path)
        case_by_id = {case["id"]: case for case in cases}
        require(len(cases) == len(case_by_id) == count and all(case["split"] == split for case in cases),
                f"Expected {count} distinct {split} cases.")
        require(len(answers) == count and {answer["id"] for answer in answers} == case_by_id.keys(),
                f"Reviewed {split} answers must match the source cases one to one.")
        task_counts = Counter(case["task"] for case in cases)
        require(task_counts == dict.fromkeys(TASKS, count // len(TASKS)),
                f"Unbalanced {split} split.")
        splits[split] = [
            {**answer, "task": case_by_id[answer["id"]]["task"]} for answer in answers
        ]
        metadata[split] = {"path": f"data/training/stage2/{answer_path.name}",
                           "sha256": answer_hash, "available_examples": count}

    train_ids = {row["id"] for row in splits["train"]}
    require(train_ids.isdisjoint(row["id"] for row in splits["validation"]),
            "Training and validation cases overlap.")
    return splits["train"], splits["validation"], metadata


def load_pilot_splits(example_count, seed):
    train, validation, metadata = load_reviewed_splits()
    require(0 < example_count <= len(train) and example_count % len(TASKS) == 0,
            "The pilot needs a positive multiple of four examples, up to 300.")
    # Sample without replacement within each task, then mix the four tasks
    # so updates are not concentrated on a single task.
    rng = random.Random(seed)
    selected = []
    for task in TASKS:
        candidates = [row for row in train if row["task"] == task]
        selected.extend(rng.sample(candidates, example_count // len(TASKS)))
    rng.shuffle(selected)
    metadata["train"]["selected_examples"] = len(selected)
    metadata["train"]["selected_by_task"] = dict.fromkeys(TASKS, example_count // len(TASKS))
    return selected, validation, metadata
