"""Build candidate prompts using case inputs and the Sahara task rules."""

import json
import re


PROMPT_VERSION = "1.0"
TASK_INSTRUCTIONS = {
    "ticket_classification": (
        "Route the ticket using one lowercase label by itself. Choose the issue the "
        "customer asks you to handle. If there is no clear primary issue or no matching "
        "label, use needs_review."
    ),
    "information_extraction": (
        "Return only a JSON object with order_id, product, and issue. Use strings or "
        "null for missing or ambiguous fields. Preserve the exact order ID as text "
        "including leading zeros, and use the product name as written. For an incorrect "
        "item, use the product ordered. Use the label for the primary issue and use null "
        "if no label fits. A tracking or other reference is an order ID only if identified as such."
    ),
    "policy_qa": (
        "Apply the supplied policy to the case. Start with eligible, ineligible, or "
        "need_info. Follow the decision with one sentence explaining it or asking for "
        "the missing fact."
    ),
    "support_reply": (
        "Write a short, customer-facing reply in English. Acknowledge the issue, "
        "use the supplied facts, and offer a next step allowed by the policy. Ask for "
        "missing details when needed. Give estimates or commitments only if supported."
    ),
}


def load_policies(path):
    # Section headings provide stable IDs for the excerpts referenced by cases.
    sections = re.split(r"^## ([A-Z]+-\d+) — [^\n]+\n", path.read_text(encoding="utf-8"),
                        flags=re.MULTILINE)
    return {key: value.strip() for key, value in zip(sections[1::2], sections[2::2])}


def build_prompt(case, labels, policies):
    if "task" not in case:
        return case["prompt"]

    task = case["task"]
    sections = ["You are helping with Sahara customer support.", TASK_INSTRUCTIONS[task]]
    if task in {"ticket_classification", "information_extraction"}:
        allowed = [f"{label}: {description}" for label, description in labels.items()
                   if task == "ticket_classification" or label != "needs_review"]
        sections.append("Allowed labels:\n" + "\n".join(allowed))

    # A case-specific rule replaces the standard excerpt for this request.
    overrides = case.get("policy_overrides", {})
    if case["policy_ids"]:
        excerpts = [f"{key}: {overrides.get(key, policies[key])}" for key in case["policy_ids"]]
        sections.append("Sahara policy:\n" + "\n\n".join(excerpts))
    if case["facts"]:
        sections.append("Case facts:\n" + json.dumps(case["facts"], ensure_ascii=False))
    sections.append("Customer message:\n" + case["customer_message"])
    return "\n\n".join(sections)
