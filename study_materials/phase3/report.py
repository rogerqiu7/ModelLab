from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Load the aggregate experiment results into a DataFrame.
df = pd.read_json("results/experiment_summary.json")

# Give the models shorter names for our charts.
df["model_name"] = df["model"].str.split("/").str[-1]

# Convert accuracy from a decimal to a percentage.
df["accuracy_pct"] = df["accuracy"] * 100

# Aggregate repeated experimental runs.
summary = (
    df.groupby(["model_name", "temperature"])
    .agg(
        mean_accuracy=("accuracy_pct", "mean"),
        std_accuracy=("accuracy_pct", "std"),
        mean_tokens_per_second=("tokens_per_second", "mean"),
        mean_latency=("mean_latency", "mean"),
        runs=("seed", "count")
    )
    .reset_index()
)

print(summary.to_string(index=False))

Path("results/reports").mkdir(
    parents=True,
    exist_ok=True
)

# Save the summarized data for future analysis.
summary.to_csv(
    "results/reports/summary.csv",
    index=False
)

# Create a model accuracy comparison across temperatures.
plt.figure(figsize=(9, 5))

for model_name, group in summary.groupby("model_name"):

    group = group.sort_values("temperature")

    plt.errorbar(
        group["temperature"],
        group["mean_accuracy"],
        yerr=group["std_accuracy"].fillna(0),
        marker="o",
        capsize=4,
        label=model_name
    )

plt.xlabel("Temperature")
plt.ylabel("Mean accuracy (%)")
plt.title("Model Accuracy vs Temperature")
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/reports/accuracy_vs_temperature.png",
    dpi=160
)

plt.show()

# Create a separate quality-efficiency comparison.
plt.figure(figsize=(9, 5))

for model_name, group in summary.groupby("model_name"):

    plt.scatter(
        group["mean_tokens_per_second"],
        group["mean_accuracy"],
        label=model_name,
        s=80
    )

    # Label each point with its temperature setting.
    for _, row in group.iterrows():

        plt.annotate(
            f"T={row['temperature']}",
            (
                row["mean_tokens_per_second"],
                row["mean_accuracy"]
            ),
            xytext=(5, 5),
            textcoords="offset points"
        )

plt.xlabel("Tokens per second")
plt.ylabel("Mean accuracy (%)")
plt.title("Model Quality vs Generation Speed")
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/reports/quality_vs_speed.png",
    dpi=160
)

plt.show()