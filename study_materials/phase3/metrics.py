import re
import json

from decimal import Decimal

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


def exact_match(prediction, expected):

    # Strict comparison, preserving case and punctuation.
    return int(prediction.strip() == expected.strip())


def normalize(text):

    # Normalize capitalization.
    text = text.strip().lower()

    # Remove simple sentence-ending punctuation.
    # Avoid removing decimal points inside numbers.
    text = text.rstrip(".!?")

    # Replace multiple whitespace characters with one space.
    text = " ".join(text.split())

    return text


def normalized_exact_match(prediction, expected):

    return int(
        normalize(prediction) == normalize(expected)
    )


def numeric_match(prediction, expected):

    # Accept a standalone number, optionally preceded by $.
    # Examples: 6, $6, 6.00, -2.5
    #
    # Reject responses containing multiple ambiguous numbers.
    # We do not blindly select the last number in an answer.
    pattern = r"\s*\$?([+-]?\d+(?:\.\d+)?)\s*"

    match = re.fullmatch(pattern, prediction)

    if match is None:
        return 0

    try:
        predicted_number = Decimal(match.group(1))
        expected_number = Decimal(expected)

        return int(predicted_number == expected_number)

    except Exception:
        return 0


def json_match(prediction, expected):

    # Convert the responses into Python objects.
    # This allows us to ignore irrelevant JSON whitespace.
    try:
        predicted_object = json.loads(prediction)
        expected_object = json.loads(expected)

        # Use canonical serialization for comparison.
        return int(
            json.dumps(predicted_object, sort_keys=True)
            == json.dumps(expected_object, sort_keys=True)
        )

    except (json.JSONDecodeError, TypeError):
        return 0


def classification_metrics(y_true, y_pred):

    # Calculate binary classification metrics.
    # A label of 1 represents the positive class.
    return {
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        )
    }


def score_sample(prediction, sample):

    # Choose the evaluation metric according to the task.
    category = sample["category"]
    expected = sample["expected"]

    if category == "math":
        return numeric_match(prediction, expected)

    if sample["id"] == "instruction_003":
        return json_match(prediction, expected)

    if category == "instruction":
        return exact_match(prediction, expected)

    return normalized_exact_match(prediction, expected)


from sentence_transformers import SentenceTransformer

# Load the embedding model only when we actually need it.
# This avoids consuming extra memory during normal evaluations.
_embedding_model = None


def semantic_similarity(prediction, expected):

    global _embedding_model

    if _embedding_model is None:

        # A small embedding model is sufficient for this experiment.
        # Use the CPU to preserve GPU memory for the main LLM.
        _embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        )

    # Convert both sentences into normalized embedding vectors.
    embeddings = _embedding_model.encode(
        [prediction, expected],
        normalize_embeddings=True
    )

    # For normalized vectors, their dot product equals
    # cosine similarity.
    similarity = embeddings[0] @ embeddings[1]

    return float(similarity)

import torch


def perplexity(llm, text):

    # Tokenize a piece of reference text.
    inputs = llm.tokenizer(
        text,
        return_tensors="pt"
    ).to(llm.device)

    if inputs["input_ids"].shape[1] < 2:
        raise ValueError("At least two tokens are required.")

    with torch.inference_mode():

        # Unlike generate(), calling the model directly
        # gives us access to model outputs and loss.
        #
        # For causal language models, passing the input IDs
        # as labels lets the model calculate next-token loss.
        outputs = llm.model(
            **inputs,
            labels=inputs["input_ids"]
        )

    # Convert average cross-entropy loss into perplexity.
    return torch.exp(outputs.loss.float()).item()


if __name__ == "__main__":

    print("Exact match:", exact_match("Paris.", "Paris"))

    print(
        "Normalized match:",
        normalized_exact_match("Paris.", "Paris")
    )

    print("Numeric match:", numeric_match("$6.00", "6"))

    print(
        "JSON match:",
        json_match('{"status": "ok"}', '{"status":"ok"}')
    )

    # Simulate our earlier spam classification example.
    y_true = [1] * 100 + [0] * 900

    y_pred = (
        [1] * 80
        + [0] * 20
        + [1] * 40
        + [0] * 860
    )

    print(classification_metrics(y_true, y_pred))

    expected = "Cats are domesticated animals."

    predictions = [
        "Cats are domesticated animals.",
        "Domestic cats are animals kept as pets.",
        "Cats are not domesticated animals.",
        "The stock market closed higher today."
    ]

    for prediction in predictions:

        score = semantic_similarity(
            prediction,
            expected
        )

        print(f"{score:.3f} | {prediction}")