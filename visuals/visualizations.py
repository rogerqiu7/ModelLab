"""Regenerate the study figures from saved run summaries."""

import json
from pathlib import Path

import matplotlib

# Use the same non-interactive renderer from a terminal or on a headless machine.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


OUTPUT = Path(__file__).resolve().parent
EVALUATION = OUTPUT.parent / "results" / "evaluation"
COLORS = {"student": "#086966", "local": "#50647b", "hosted": "#a3531d"}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": "#173049",
    "axes.labelcolor": "#173049",
    "xtick.color": "#435870",
    "ytick.color": "#173049",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.grid.axis": "x",
    "grid.color": "#dfe6ed",
    "grid.linewidth": 0.6,
    "svg.hashsalt": "modellab-study",
}

# Use the exact benchmark runs in results.md, including the judged Sahara
# runs for Luna and DeepSeek. Other runs in the archive can have different replies.
BENCHMARK_RUNS = (
    ("Qwen3 4B", "student", "20261225T154108-qwen3-general_dev-1b934b42", "20261225T154159-qwen3-sahara_dev-f6c8b257"),
    ("Qwen2.5 1.5B", "local", "20261225T153520-qwen2-general_dev-8715c21b", "20261225T153555-qwen2-sahara_dev-3dbda591"),
    ("Granite 350M", "local", "20261225T140017-granite-general_dev-d2c051ef", "20261225T141558-granite-sahara_dev-3225d3b0"),
    ("Qwen2.5 0.5B", "local", "20261225T135010-qwen-general_dev-39b22b03", "20261225T140111-qwen-sahara_dev-5234d685"),
    ("SmolLM2 360M", "local", "20261225T135255-smollm-general_dev-bc3455fb", "20261225T140605-smollm-sahara_dev-857f2129"),
    ("Gemma 270M", "local", "20261225T135827-gemma-general_dev-723facc2", "20261225T141139-gemma-sahara_dev-36f81da8"),
    ("GPT-6 Luna", "hosted", "20261224T171904-luna-general_dev-491e4340", "20261224T172715-luna-sahara_dev-06627e76"),
    ("DeepSeek V4 Pro", "hosted", "20261224T172233-deepseek-general_dev-b91f728a", "20261224T172925-deepseek-sahara_dev-cb71e1e8"),
)
SAHARA_AUTOMATIC = ("ticket_classification", "information_extraction", "policy_qa")


def load_metrics(run_id, dataset, case_count):
    """Require complete runs so a partial evaluation cannot enter the chart."""
    path = EVALUATION / run_id / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["dataset"] != dataset or summary["recorded_cases"] != case_count or summary["errors"]:
        raise ValueError(f"Expected a complete {dataset} run with {case_count} replies in {path}")
    return summary["metrics"]


def correct_count(metrics, expected_scored):
    # The summaries store fractions and denominators by task. Recover the
    # integer counts before adding them so each case has equal weight.
    if sum(metric["scored"] for metric in metrics) != expected_scored:
        raise ValueError(f"Expected {expected_scored} automatically scored cases")
    return sum(round(metric["accuracy"] * metric["scored"]) for metric in metrics)


def plot_development_comparison():
    """Compare automatic scores and the separately judged support replies."""
    names, colors, general, sahara, support = [], [], [], [], []
    for name, group, general_run, sahara_run in BENCHMARK_RUNS:
        general_metrics = load_metrics(general_run, "general_dev", 25)
        sahara_metrics = load_metrics(sahara_run, "sahara_dev", 50)
        support_metrics = sahara_metrics["support_reply"]
        if support_metrics["judge_scored"] != 12:
            raise ValueError(f"Expected 12 graded support replies in {sahara_run}")
        names.append(name)
        colors.append(COLORS[group])
        general.append(correct_count(list(general_metrics.values()), 25))
        sahara.append(correct_count([sahara_metrics[task] for task in SAHARA_AUTOMATIC], 38))
        support.append(support_metrics["judge_means"]["correctness"])

    figure, axes = plt.subplots(1, 3, figsize=(9.4, 4.1), sharey=True)
    figure.subplots_adjust(left=0.19, right=0.98, top=0.78, bottom=0.20, wspace=0.24)
    figure.text(0.04, 0.93, "Eight-model development benchmark", size=16, weight="bold")
    figure.text(0.04, 0.88, "Retail support tasks cover ticket labels, detail extraction, and policy decisions")
    panels = (
        ("General questions", "Correct out of 25", general, [0, 5, 10, 15, 20, 25], "d"),
        ("Retail support tasks", "Correct out of 38", sahara, [0, 10, 20, 30, 38], "d"),
        ("Written support replies", "Mean AI correctness rating (1–5)", support, [0, 1, 2, 3, 4, 5], ".2f"),
    )
    positions = range(len(names))
    for axis, (title, unit, values, ticks, label_format) in zip(axes, panels, strict=True):
        # Draw every bar from zero, including the bounded judge scores, so bar
        # lengths accurately represent the magnitude of the displayed values.
        axis.barh(positions, values, color=colors, height=0.58)
        axis.axhline(5.5, color=STYLE["grid.color"], linewidth=0.8)
        axis.set_title(title, loc="left", fontsize=10, weight="bold")
        axis.set_xlabel(unit, labelpad=4)
        axis.set_xticks(ticks)
        axis.set_xlim(0, ticks[-1] * 1.16)
        axis.tick_params(axis="both", length=0)
        for position, value in zip(positions, values, strict=True):
            axis.annotate(format(value, label_format), (value, position), xytext=(4, 0),
                          textcoords="offset points", va="center", fontsize=8)

    axes[0].set_yticks(positions, names)
    axes[0].invert_yaxis()
    figure.legend(
        handles=[Patch(color=COLORS[group], label=label) for group, label in (
            ("student", "Selected student"), ("local", "Other local model"), ("hosted", "Hosted reference"),
        )],
        loc="lower left", bbox_to_anchor=(0.036, 0.025), ncols=3, frameon=False,
    )
    return figure


def save_figure(figure, name):
    # The SVG preserves vector geometry. The PNG is a 300 dpi preview.
    figure.savefig(OUTPUT / f"{name}.svg", metadata={"Date": None})
    figure.savefig(OUTPUT / f"{name}.png", dpi=300)
    plt.close(figure)
    print(f"Saved visuals/{name}.svg and visuals/{name}.png")


def main():
    with plt.rc_context(STYLE):
        save_figure(plot_development_comparison(), "1.5-model-evaluation-comparison")


if __name__ == "__main__":
    main()
