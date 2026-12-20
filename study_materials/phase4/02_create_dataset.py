import json
import random

from pathlib import Path

random.seed(42)

# Each category has its own fictional internal code.
categories = {
    "ZX-01": [
        "The package arrived broken.",
        "The item inside was shattered.",
        "The box was crushed.",
        "My shipment arrived damaged.",
        "The glass inside the parcel cracked.",
        "The delivered product has dents.",
        "The contents were destroyed.",
        "My parcel arrived soaked and ruined."
    ],
    "ZX-02": [
        "I was charged twice.",
        "My shipping invoice is incorrect.",
        "I received an unexpected charge.",
        "The shipping fee was too high.",
        "My refund has not arrived.",
        "I was billed for the wrong shipment.",
        "The invoice contains duplicate fees.",
        "There is an unauthorized payment."
    ],
    "ZX-03": [
        "The tracking number does not work.",
        "The tracking page shows no updates.",
        "I cannot see where my parcel is.",
        "The shipment status is unavailable.",
        "My tracking information is outdated.",
        "The tracking link is broken.",
        "The tracking system shows an error.",
        "My parcel has no tracking information."
    ],
    "ZX-04": [
        "The package never arrived.",
        "My parcel was delivered to the wrong address.",
        "The delivery driver missed my house.",
        "The shipment was returned to the sender.",
        "My package is several days overdue.",
        "The driver failed to deliver the parcel.",
        "The delivery was marked complete but is missing.",
        "The courier could not find my address."
    ]
}

# Add variation to the wording of the user prompt.
templates = [
    "Classify this incident: {}",
    "Assign the internal incident code: {}",
    "What is the incident code for this report? {}",
    "Categorize the following shipping issue: {}"
]


def create_example(text, code):

    prompt = random.choice(templates).format(text)

    # Store the desired answer separately
    # from the user's input.
    return {
        "prompt": [
            {
                "role": "system",
                "content": (
                    "You are an incident classifier. "
                    "Return only the internal incident code."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "completion": [
            {
                "role": "assistant",
                "content": code
            }
        ]
    }


train = []
validation = []

for code, examples in categories.items():

    # Reserve distinct incidents for validation.
    random.shuffle(examples)

    train_examples = examples[:6]
    validation_examples = examples[6:]

    # Repeat each training incident using
    # different randomly selected prompt wording.
    for text in train_examples:
        for _ in range(4):
            train.append(create_example(text, code))

    for text in validation_examples:
        validation.append(create_example(text, code))


# These incidents never appear in the training data.
test_examples = [
    ("The ceramic bowl arrived in pieces.", "ZX-01"),
    ("The delivered television has a cracked screen.", "ZX-01"),
    ("The suitcase arrived with a broken handle.", "ZX-01"),
    ("My credit card was billed two times.", "ZX-02"),
    ("The amount on my receipt is wrong.", "ZX-02"),
    ("I still have not received my reimbursement.", "ZX-02"),
    ("The parcel locator is not updating.", "ZX-03"),
    ("The shipment reference returns no results.", "ZX-03"),
    ("I cannot access the parcel status page.", "ZX-03"),
    ("My order was left at my neighbor's house.", "ZX-04"),
    ("The courier never showed up.", "ZX-04"),
    ("My expected delivery is a week late.", "ZX-04")
]

test = [
    create_example(text, code)
    for text, code in test_examples
]

# Randomize the order of examples.
random.shuffle(train)
random.shuffle(validation)
random.shuffle(test)

# JSONL stores one JSON object per line.
Path("data").mkdir(exist_ok=True)

for name, dataset in [
    ("train", train),
    ("validation", validation),
    ("test", test)
]:

    with open(
        f"data/{name}.jsonl",
        "w",
        encoding="utf-8"
    ) as file:

        for example in dataset:
            file.write(json.dumps(example) + "\n")

    print(f"{name}: {len(dataset)} examples")