from datasets import Dataset


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Each incident has a classification and recommended action.
INCIDENTS = [
    ("a connection timeout", "NET", "Check connectivity."),
    ("an authentication failure", "AUTH", "Verify credentials."),
    ("a database outage", "DB", "Check database availability."),
]

# Multiple prompt templates help reduce memorization
# of one particular question format.
TEMPLATES = [
    "The {service} service is experiencing {incident}. "
    "Provide the incident classification and recommended action.",

    "Incident reported for {service}: {incident}. "
    "What is the classification and recommended action?",
]

# Split by service rather than randomly splitting nearly
# identical examples across training and testing.
TRAIN_SERVICES = [
    "billing", "payments", "orders", "inventory",
    "shipping", "search", "catalog", "notification",
    "recommendation", "analytics", "reporting", "checkout",
    "customer", "logging", "pricing", "subscription",
]

VALIDATION_SERVICES = [
    "identity", "tracking", "warehouse", "scheduler",
]

TEST_SERVICES = [
    "booking", "support", "fraud",
    "monitoring", "email", "profile",
]


def build_dataset(services, verbose_only=False):

    rows = []

    for service in services:
        for incident, code, action in INCIDENTS:
            for index, template in enumerate(TEMPLATES):

                prompt = template.format(
                    service=service,
                    incident=incident
                )

                chosen = f"{code} | {action}"

                # Include two kinds of rejected formatting.
                if verbose_only or index == 0:
                    rejected = (
                        f"The incident classification is {code}. "
                        f"The recommended action is {action}"
                    )
                else:
                    rejected = f"{action} Classification: {code}"

                # Conversational preference format supported
                # by Hugging Face TRL.
                rows.append({
                    "prompt": [
                        {"role": "user", "content": prompt}
                    ],
                    "chosen": [
                        {"role": "assistant", "content": chosen}
                    ],
                    "rejected": [
                        {"role": "assistant", "content": rejected}
                    ]
                })

    return Dataset.from_list(rows)


if __name__ == "__main__":

    train = build_dataset(TRAIN_SERVICES)
    validation = build_dataset(VALIDATION_SERVICES)
    test = build_dataset(TEST_SERVICES)

    print(train)
    print(validation)
    print(test)

    print(train[0])