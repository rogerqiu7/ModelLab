# Sahara support tasks

Task definitions version `1.0`. Sahara cases use synthetic customer messages and order facts. The same task instructions and evidence go to each model. The evaluator keeps the expected answer and review checklist.

## Ticket classification (`ticket_classification`)

**Input.** A customer message, any supplied order facts, and the [allowed labels](ticket_labels.json).

**Output.** One label in lowercase, by itself. Choose the issue the customer asks support to handle. If the message describes multiple issues and names a priority, use that priority. Use `needs_review` if there is no clear primary issue or the problem falls outside the label set.

**Check.** Compare the full trimmed reply with the expected label. `missing_package` is the label for a package marked delivered that the customer cannot find. `late_delivery` applies when the package is overdue and tracking still shows it on the way.

## Information extraction (`information_extraction`)

**Input.** A customer message, any supplied order facts, the allowed issue labels, and the [reply schema](extraction.schema.json).

**Output.** One JSON object with `order_id`, `product`, and `issue`, without Markdown fences. Keep the order ID as a string, including leading zeros. Use the product name as written and the label for the primary issue. For an incorrect item, extract what the customer ordered. `needs_review` is a routing label for classification. Use `null` for a missing or ambiguous extraction field, including an issue with no clear matching label. A tracking number or other reference fills `order_id` only when the input identifies it as the order ID.

**Check.** Check that the whole reply is valid JSON and that it matches the schema. Compare each field with the expected value. For `issue`, also verify that any non-null value is an allowed label other than `needs_review`.

## Policy-grounded Q&A (`policy_qa`)

**Input.** A customer question, the relevant facts, and the applicable [policy excerpts](policies.md). Policy cases ask whether an action is allowed under the supplied rule.

**Output.** Start with `eligible`, `ineligible`, or `need_info`. Follow it with one sentence that explains the decision or asks for the missing fact. Apply the policy supplied in the prompt, including any changed rule supplied for that case.

**Check.** Compare the decision with the expected value and check the explanation against the supplied facts and policy. For an unopened product delivered 30 calendar days ago under `RET-01`, `eligible` is correct. If the delivery date is known and the product's condition is missing, use `need_info` and ask whether the product was opened.

## Customer support reply (`support_reply`)

**Input.** A customer message, any supplied order facts, and the applicable policy excerpts.

**Output.** A short customer-facing reply in English. Acknowledge the issue, use the available facts, and offer an action allowed by policy. Ask for missing details when needed. Give estimates or commitments only when supported by the supplied facts and policy.

**Check.** Review accuracy, policy adherence, next steps, and tone. Use the case's required points and prohibited claims as a checklist. Several phrasings can satisfy the same checklist.

## Worked examples

[`examples.jsonl`](examples.jsonl) contains hand-written illustrations for this specification. Keep these cases outside development, final evaluation, and training splits. Each line is one case.

| Field | Purpose |
|---|---|
| `id`, `scenario_id` | Identify the example and its underlying situation. Later, cases based on the same situation should stay in the same dataset split. |
| `task` | Selects one of the four task definitions. |
| `customer_message`, `facts` | The customer's message and any additional facts to give the model. An empty `facts` object means the message supplies the facts. |
| `policy_version`, `policy_ids` | Identify which policy excerpts to include in the prompt. An empty list means the case needs no policy excerpt. |
| `expected` | Holds the expected label, JSON fields, policy decision and explanation checks, or support example and checklist. Scoring uses this field after generation. |
