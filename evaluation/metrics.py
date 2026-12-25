"""Score model replies using the task's response format and answer key."""

from collections import Counter
from decimal import Decimal
import json
from math import isfinite
import re
from statistics import mean


def parse_json(reply):
    # The entire reply must be JSON. Duplicate keys and NaN are invalid outputs.
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return result

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")

    def finite_number(value):
        number = float(value)
        return number if isfinite(number) else reject_constant(value)

    return json.loads(reply, object_pairs_hook=unique_keys, parse_constant=reject_constant,
                      parse_float=finite_number)


def normalized(text):
    return " ".join(text.casefold().split()).rstrip(".!?")


def score_reply(case, reply, labels):
    group = case.get("task") or case["category"]
    expected = case["expected"]
    reply = reply.strip()
    if group == "support_reply":
        return {"review_required": True}
    if group == "policy_qa":
        # Check the first decision word. Review the explanation separately.
        match = re.match(r"(eligible|ineligible|need_info)(?=$|[\s:,.–—]| -(?:\s|$))",
                         reply, re.IGNORECASE)
        decision = match[1].lower() if match else None
        return {"correct": decision == expected["decision"], "decision": decision,
                "review_required": True}
    if group == "ticket_classification":
        return {"correct": reply == expected, "label": reply if reply in labels else None}
    if group == "instruction_following":
        return {"correct": reply == expected}
    if group == "numeric":
        match = re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", reply)
        return {"correct": bool(match and Decimal(reply) == Decimal(expected))}
    if group in {"information_extraction", "structured_output"}:
        return score_json(group, reply, expected, labels)
    return {"correct": normalized(reply) == normalized(expected)}


def score_json(group, reply, expected, labels):
    try:
        parsed = parse_json(reply)
    except (ValueError, RecursionError):
        return {"correct": False, "valid_json": False}

    if group == "structured_output":
        # Comparing canonical JSON preserves types such as true versus 1.
        correct = json.dumps(parsed, sort_keys=True) == json.dumps(expected, sort_keys=True)
        return {"correct": correct, "valid_json": True, "parsed": parsed}

    # Sahara extraction requires exactly these fields, with strings or null.
    fields = parsed if isinstance(parsed, dict) else {}
    field_scores = {key: key in fields and fields[key] == value for key, value in expected.items()}
    valid_schema = (
        fields.keys() == expected.keys()
        and all(value is None or isinstance(value, str) and bool(value) for value in fields.values())
        and (fields["issue"] is None
             or fields["issue"] in labels and fields["issue"] != "needs_review")
    )
    return {"correct": valid_schema and all(field_scores.values()), "valid_json": True,
            "valid_schema": valid_schema, "field_scores": field_scores, "parsed": parsed}


def summarize(rows):
    groups = {}
    for group in dict.fromkeys(row["group"] for row in rows):
        cases = [row for row in rows if row["group"] == group]
        scores = [row["score"] for row in cases if "score" in row]
        correct = [score["correct"] for score in scores if "correct" in score]
        summary = {"cases": len(cases), "failed_requests": len(cases) - len(scores),
                   "scored": len(correct), "accuracy": mean(correct) if correct else None,
                   "pending_review": sum(row.get("review", {}).get("status") == "pending"
                                         for row in cases)}
        if scores and group in {"information_extraction", "structured_output"}:
            summary["valid_json_rate"] = mean(score["valid_json"] for score in scores)
        if scores and group == "information_extraction":
            summary["valid_schema_rate"] = mean(score.get("valid_schema", False) for score in scores)
            summary["field_accuracy"] = {
                field: mean(score.get("field_scores", {}).get(field, False) for score in scores)
                for field in ("order_id", "product", "issue")
            }
        if scores and group == "ticket_classification":
            summary.update(classification_summary(cases))
        reviews = [row["review"]["scores"] for row in cases
                   if row.get("review", {}).get("status") == "scored"]
        if reviews:
            summary["judge_scored"] = len(reviews)
            summary["judge_means"] = {key: mean(review[key] for review in reviews)
                                      for key in reviews[0]}
        groups[group] = summary
    return groups


def classification_summary(cases):
    matrix = {}
    for row in cases:
        if "score" in row:
            matrix.setdefault(row["expected"], Counter())[row["score"]["label"] or "<invalid>"] += 1
    # Include observed true and predicted labels. Invalid replies are misses.
    labels = (set(matrix) | {label for counts in matrix.values() for label in counts}) - {"<invalid>"}
    precision, recall, f1 = [], [], []
    for label in sorted(labels):
        hits = matrix.get(label, {}).get(label, 0)
        predicted = sum(counts.get(label, 0) for counts in matrix.values())
        actual = sum(matrix.get(label, {}).values())
        precision.append(hits / predicted if predicted else 0)
        recall.append(hits / actual if actual else 0)
        f1.append(2 * hits / (predicted + actual))
    return {"confusion_matrix": matrix, "macro_precision": mean(precision),
            "macro_recall": mean(recall), "macro_f1": mean(f1)}
