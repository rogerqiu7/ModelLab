"""Regenerate the study figures from saved run summaries."""

import json
from pathlib import Path
from statistics import median
from textwrap import fill

import matplotlib

# Use the same non-interactive renderer from a terminal or on a headless machine.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import NullLocator


OUTPUT = Path(__file__).resolve().parent
RESULTS = OUTPUT.parent / "results"
EVALUATION = RESULTS / "evaluation"
DEVELOPMENT_SCORECARD = EVALUATION / "20261228T140348-stage3-dev-3173eb37" / "comparison.json"
SFT_SCORECARD = EVALUATION / "20261227T181115-e0-e2-f47e79c4" / "comparison.json"
FINAL_SCORECARD = EVALUATION / "20261228T145738-stage3-final-4efd9a02" / "comparison.json"
FINAL_BASELINE_SCORECARD = EVALUATION / "20261231T134134-e0-frozen-comparison-2d4d4480" / "comparison.json"
HOSTED_FINAL_SCORECARD = EVALUATION / "20261230T133917-ec2-e4-sahara_final-a658bc3a" / "summary.json"
E2_TRAINING = "20261227T173947-qwen3-4bit-e2-5987e03f"
E4_TRAINING = "20261227T222838-qwen3-dpo-e4-9aa209c2"
SERVING_SWEEPS = (
    "20261230T135830-hosted-serving-e7577c7b",  # Both endpoints at 1–16.
    "20261230T140701-hosted-serving-d5f542fe",  # EC2 at 50–100.
    "20261230T150730-hosted-serving-18c6867f",  # Luna at 50–100.
    "20261230T143700-hosted-serving-20989efd",  # Both endpoints at 125–175.
    "20261230T142303-hosted-serving-3d6ac801",  # EC2 at 200–500.
)
COLORS = {"student": "#086966", "local": "#50647b", "hosted": "#a3531d"}
SERVING_SYSTEMS = (
    ("ec2", "Qwen3 E4 on EC2", COLORS["student"], "o"),
    ("luna", "GPT-6 Luna API", COLORS["hosted"], "s"),
)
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
EVALUATION_TECHNIQUES = {
    "general": "General capability evaluation",
    "ticket_classification": "Single-label, multi-class classification",
    "information_extraction": "Structured information extraction",
    "policy_qa": "Policy-conditioned decision classification",
    "policy_review": "Grounded explanation generation",
    "support_review": "Open-ended customer-support response generation",
}
RETAIL_TECHNIQUES = "\n".join(EVALUATION_TECHNIQUES[task] for task in SAHARA_AUTOMATIC)
SUPPORT_TECHNIQUE = EVALUATION_TECHNIQUES["support_review"].replace(" response generation", "\nresponse generation")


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


def evaluation_cases(run_folder):
    path = run_folder / "cases.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_training_run(run_id, checkpoint, update_count):
    path = RESULTS / "training" / run_id / "summary.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    if run["experiment"] != checkpoint or run["status"] != "ok" or len(run["updates"]) != update_count:
        raise ValueError(f"Expected the completed {update_count}-update {checkpoint} training run in {path}")
    return run


def evaluation_heading(axis, title, technique):
    # Keep the technical name visible without making it compete with the
    # main label. The retail total combines three distinct techniques.
    axis.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, 35),
                  textcoords="offset points", va="bottom", fontsize=10, weight="bold")
    if technique:
        axis.annotate(f"({technique})", (0, 1), xycoords="axes fraction", xytext=(0, 31),
                      textcoords="offset points", va="top", fontsize=7.2, color=STYLE["xtick.color"])


def draw_bar_panel(axis, positions, colors, title, unit, values, ticks, labels, *, technique=None):
    # Use a zero baseline and show the value of each bar in the panel's units.
    axis.barh(positions, values, color=colors, height=0.58)
    if technique is None:
        axis.set_title(title, loc="left", fontsize=10, weight="bold")
    else:
        evaluation_heading(axis, title, technique)
    axis.set_xlabel(unit, labelpad=4)
    axis.set_xticks(ticks)
    axis.set_xlim(0, ticks[-1] * 1.16)
    axis.tick_params(axis="both", length=0)
    for position, value, label in zip(positions, values, labels, strict=True):
        axis.annotate(label, (value, position), xytext=(4, 0), textcoords="offset points",
                      va="center", fontsize=8)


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
    figure.subplots_adjust(left=0.19, right=0.98, top=0.69, bottom=0.20, wspace=0.24)
    figure.text(0.04, 0.93, "Eight-model benchmark before ModelLab training", size=16, weight="bold")
    figure.text(0.04, 0.88, "Retail support tasks cover ticket labels, detail extraction, and policy decisions")
    panels = (
        ("General questions", "Correct out of 25", general, [0, 5, 10, 15, 20, 25], "d"),
        ("Retail support tasks", "Correct out of 38", sahara, [0, 10, 20, 30, 38], "d"),
        ("Written support replies", "LLM-as-Judge correctness rating\n(GPT-6.1 Terra, mean on a 1–5 scale)",
         support, [0, 1, 2, 3, 4, 5], ".2f"),
    )
    positions = range(len(names))
    techniques = (EVALUATION_TECHNIQUES["general"], RETAIL_TECHNIQUES, SUPPORT_TECHNIQUE)
    for axis, (title, unit, values, ticks, label_format), technique in zip(axes, panels, techniques, strict=True):
        labels = [format(value, label_format) for value in values]
        draw_bar_panel(axis, positions, colors, title, unit, values, ticks, labels, technique=technique)
        axis.axhline(5.5, color=STYLE["grid.color"], linewidth=0.8)

    axes[0].set_yticks(positions, names)
    axes[0].invert_yaxis()
    figure.legend(
        handles=[Patch(color=COLORS[group], label=label) for group, label in (
            ("student", "Selected student"), ("local", "Other local model"), ("hosted", "API benchmark models"),
        )],
        loc="lower left", bbox_to_anchor=(0.036, 0.025), ncols=3, frameon=False,
    )
    return figure


def plot_development_efficiency():
    """Compare accuracy with latency and GPU memory on the retail support suite."""
    figure, (latency_axis, memory_axis) = plt.subplots(1, 2, figsize=(9.4, 4.15), sharey=True)
    figure.subplots_adjust(left=0.10, right=0.97, top=0.74, bottom=0.24, wspace=0.23)
    figure.text(0.04, 0.93, "Retail support accuracy, speed, and GPU memory", size=16, weight="bold")
    figure.text(0.04, 0.87, "Eight-model benchmark before ModelLab training")
    figure.text(0.04, 0.82, f"({' · '.join(EVALUATION_TECHNIQUES[task] for task in SAHARA_AUTOMATIC)})",
                fontsize=7.2, color=STYLE["xtick.color"])

    # Keep the points at their measured values. Offset the labels of the four
    # models tied at zero so they remain readable without moving their markers.
    latency_offsets = [(6, 7), (6, 6), (-72, 13), (8, -13), (-36, 12), (12, 13), (6, 7), (6, -13)]
    memory_offsets = [(6, 8), (6, 6), (49, 20), (35, -13), (-7, 45), (37, 6)]
    for index, (name, group, _, run_id) in enumerate(BENCHMARK_RUNS):
        metrics = load_metrics(run_id, "sahara_dev", 50)
        correct = correct_count([metrics[task] for task in SAHARA_AUTOMATIC], 38)
        # Timing covers all 50 replies in the suite. Correctness is scored
        # against answer keys for the 38 cases that have one.
        inference = [case["inference"] for case in evaluation_cases(EVALUATION / run_id)]
        latency = median(reply["elapsed_seconds"] for reply in inference)
        points = [(latency_axis, latency, latency_offsets[index])]
        if group != "hosted":
            memory = max(reply["peak_allocated_gib"] for reply in inference)
            points.append((memory_axis, memory, memory_offsets[index]))
        for axis, value, offset in points:
            axis.scatter(value, correct, s=18 if correct == 0 else 31, color=COLORS[group], zorder=3)
            arrow = {"arrowstyle": "-", "color": COLORS[group], "lw": 0.6} if correct == 0 else None
            axis.annotate(name, (value, correct), xytext=offset, textcoords="offset points",
                          fontsize=7.5, arrowprops=arrow)

    latency_axis.set_title("Full reply time", loc="left", fontsize=10, weight="bold")
    latency_axis.set_xlabel("Median seconds per reply")
    latency_axis.set_xlim(0.6, 4.65)
    memory_axis.set_title("Peak GPU memory on the laptop", loc="left", fontsize=10, weight="bold")
    memory_axis.set_xlabel("Peak allocated memory (GiB)")
    memory_axis.set_xlim(0.1, 3.35)
    latency_axis.set_ylabel("Correct out of 38")
    latency_axis.set_yticks([0, 10, 20, 30, 38])
    latency_axis.set_ylim(-6, 39)
    for axis in (latency_axis, memory_axis):
        axis.grid(True, axis="both")
        axis.tick_params(axis="both", length=0)

    figure.text(0.04, 0.095, "Timing covers all 50 retail support cases, including 12 written replies.")
    figure.text(0.04, 0.048, "API benchmark times include the network round trip. GPU memory was measured for local models.")
    return figure


def plot_training_progress(run, title, subtitle, training_unit, validation_title,
                           validation_unit, validation_values, validation_ticks, labels, footnote):
    """Keep per-update training loss and held-back validation results on separate axes."""
    figure, (training_axis, validation_axis) = plt.subplots(
        1, 2, figsize=(9.4, 3.55), gridspec_kw={"width_ratios": [1.35, 1]},
    )
    figure.subplots_adjust(left=0.105, right=0.97, top=0.71, bottom=0.25, wspace=0.47)
    figure.text(0.04, 0.91, title, size=16, weight="bold")
    figure.text(0.04, 0.84, subtitle)
    figure.text(0.04, 0.07, footnote)

    updates = run["updates"]
    training_axis.plot([update["step"] for update in updates], [update["loss"] for update in updates],
                       color=COLORS["student"], linewidth=1.4)
    training_axis.set_title("Training loss by update", loc="left", fontsize=10, weight="bold")
    training_axis.set_xlabel("Training update")
    training_axis.set_ylabel(training_unit)
    training_axis.set_xlim(0, len(updates))
    training_axis.set_ylim(bottom=0)
    training_axis.grid(True, axis="both")
    training_axis.tick_params(axis="both", length=0)

    draw_bar_panel(validation_axis, [0, 1], [COLORS["local"], COLORS["student"]], validation_title,
                   validation_unit, validation_values, validation_ticks, labels)
    validation_axis.set_yticks([0, 1], ["Before training", "After training"])
    validation_axis.invert_yaxis()
    return figure


def plot_sft_learning_curve():
    run = load_training_run(E2_TRAINING, "E2", 75)
    losses = [run["validation"][point]["loss"] for point in ("before", "after")]
    return plot_training_progress(
        run, "How supervised fine-tuning learned the example answers", "Qwen3 E2 trained on 300 reviewed examples",
        "Answer prediction loss", "Loss on held-back examples", "Answer prediction loss", losses,
        [0, 1, 2, 3], [f"{v:.2f}" for v in losses],
        "Both validation measurements use the same 64 examples. Lower loss means closer agreement with the example answers.",
    )


def plot_dpo_learning_curve():
    run = load_training_run(E4_TRAINING, "E4", 40)
    # This counts which of two supplied replies the model ranks higher.
    # It is distinct from correctness when the model writes its own reply.
    preferred_counts = []
    for point in ("before", "after"):
        validation = run["validation"][point]
        preferred_counts.append(round(validation["pairs"] * validation["preference_accuracy"]))
    return plot_training_progress(
        run, "How preference training learned to rank replies", "Qwen3 E4 trained on 160 reply pairs with beta 0.1",
        "Preference-training loss", "Ranking on held-back reply pairs", "Preferred reply ranked higher out of 40",
        preferred_counts, [0, 10, 20, 30, 40], [str(v) for v in preferred_counts],
        "Both validation measurements use the same 40 pairs. The model ranks two supplied replies for each pair.",
    )


def plot_sft_answer_changes():
    """Count which answers changed correctness on identical development cases."""
    comparison = json.loads(SFT_SCORECARD.read_text(encoding="utf-8"))
    groups = ("General questions", "Ticket labels", "Detail extraction", "Policy decisions", "Retail support total")
    fixed = dict.fromkeys(groups, 0)
    missed = dict.fromkeys(groups, 0)
    for dataset, expected_count in (("general_dev", 25), ("sahara_dev", 50)):
        base, trained = [
            {case["id"]: case for case in evaluation_cases(SFT_SCORECARD.parent / comparison["runs"][model][dataset])}
            for model in ("E0", "E2")
        ]
        if len(base) != expected_count or base.keys() != trained.keys():
            raise ValueError(f"Expected matching E0 and E2 case IDs for {dataset}")
        for case_id, before in base.items():
            after = trained[case_id]
            if any(before[key] != after[key] for key in ("group", "prompt", "expected")):
                raise ValueError(f"E0 and E2 used different question inputs for {case_id}")
            if dataset == "general_dev":
                label = groups[0]
            elif before["group"] in SAHARA_AUTOMATIC:
                label = groups[1 + SAHARA_AUTOMATIC.index(before["group"])]
            else:
                # Written replies receive judge ratings instead of right/wrong scores.
                continue
            fixed[label] += int(not before["score"]["correct"] and after["score"]["correct"])
            missed[label] += int(before["score"]["correct"] and not after["score"]["correct"])
    fixed[groups[-1]] = sum(fixed[label] for label in groups[1:4])
    missed[groups[-1]] = sum(missed[label] for label in groups[1:4])

    figure, axis = plt.subplots(figsize=(9.4, 4.3))
    figure.subplots_adjust(left=0.25, right=0.965, top=0.69, bottom=0.27)
    figure.text(0.04, 0.92, "What supervised fine-tuning fixed and missed", size=16, weight="bold")
    figure.text(0.04, 0.85, "Original Qwen3 (E0) and fine-tuned Qwen3 (E2) answered the same development questions")
    colors = (COLORS["student"], COLORS["hosted"])
    positions = range(len(groups))
    axis.barh(positions, list(fixed.values()), height=0.52, color=colors[0])
    axis.barh(positions, [-value for value in missed.values()], height=0.52, color=colors[1])
    axis.axvline(0, color=STYLE["xtick.color"], linewidth=0.8)
    axis.axhline(3.5, color=STYLE["grid.color"], linewidth=0.8)
    axis.set_yticks(positions, [""] * len(groups))
    for position, (label, method) in enumerate(zip(groups[:-1], ("general", *SAHARA_AUTOMATIC), strict=True)):
        axis.annotate(label, (0, position), xycoords=axis.get_yaxis_transform(), xytext=(-5, 4),
                      textcoords="offset points", ha="right", va="center", fontsize=9)
        axis.annotate(f"({EVALUATION_TECHNIQUES[method]})", (0, position), xycoords=axis.get_yaxis_transform(),
                      xytext=(-5, -7), textcoords="offset points", ha="right", va="center", fontsize=7.0,
                      color=STYLE["xtick.color"])
    axis.annotate(groups[-1], (0, positions[-1]), xycoords=axis.get_yaxis_transform(), xytext=(-5, 0),
                  textcoords="offset points", ha="right", va="center", fontsize=9)
    axis.invert_yaxis()
    axis.set_xticks([-2, 0, 2, 4, 6, 8, 10, 12])
    axis.set_xlim(-3, 12.5)
    axis.set_xlabel("Number of answers that changed")
    axis.tick_params(axis="both", length=0)
    for position, label in enumerate(groups):
        if fixed[label]:
            axis.annotate(f"+{fixed[label]}", (fixed[label], position), xytext=(4, 0),
                          textcoords="offset points", va="center", fontsize=8)
        if missed[label]:
            axis.annotate(f"−{missed[label]}", (-missed[label], position), xytext=(-4, 0),
                          textcoords="offset points", va="center", ha="right", fontsize=8)
        if not (fixed[label] or missed[label]):
            axis.annotate("No changes", (0, position), xytext=(4, 0),
                          textcoords="offset points", va="center", fontsize=8)
    axis.legend(handles=[Patch(color=colors[0], label="Fixed by fine-tuning"),
                         Patch(color=colors[1], label="Newly missed after fine-tuning")],
                ncols=2, frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.01))
    figure.text(0.04, 0.12, "Example · An order arrived 47 days ago, past the 30-day return window.", weight="bold")
    figure.text(0.04, 0.065, "The original reply opened with ‘Eligible’. The fine-tuned reply correctly opened with ‘ineligible’.")
    return figure


def plot_adapter_comparison():
    """Show the cost and development scores of the two SFT adapter settings."""
    comparison = json.loads(DEVELOPMENT_SCORECARD.read_text(encoding="utf-8"))
    variants = (
        ("E2", "All supported linear layers", E2_TRAINING),
        ("E2-QV", "Query and value layers only", "20261228T133128-qwen3-4bit-e2-qv-23a225aa"),
    )
    names, weights, seconds, correct = [], [], [], []
    for checkpoint, name, run_id in variants:
        run = load_training_run(run_id, checkpoint, 75)
        names.append(f"{name}\n({checkpoint})")
        weights.append(run["trainable_parameters"] / 1_000_000)
        # Compare time spent on the updates. Validation and adapter reload
        # remain outside the training-time bar for both settings.
        seconds.append(run["training_seconds"])
        correct.append(sum(comparison["scores"][checkpoint][task] for task in SAHARA_AUTOMATIC))

    figure, axes = plt.subplots(1, 3, figsize=(9.4, 3.3), sharey=True)
    figure.subplots_adjust(left=0.245, right=0.98, top=0.59, bottom=0.25, wspace=0.24)
    figure.text(0.04, 0.90, "Fine-tuning all linear layers vs. query and value layers", size=16, weight="bold")
    figure.text(0.04, 0.81, "Same Qwen3 base model, training examples, and 75 updates")
    figure.text(0.04, 0.08, "Training time covers optimizer updates. Retail support scores use development cases with answer keys.")

    durations = []
    for elapsed in seconds:
        minutes, remaining = divmod(round(elapsed), 60)
        durations.append(f"{minutes}m {remaining:02d}s")
    panels = (
        ("Trainable weights", "Millions of weights", weights, [0, 5, 10, 15, 20], [f"{v:.2f}M" for v in weights]),
        ("Training time", "Minutes", [v / 60 for v in seconds], [0, 2, 4, 6, 8], durations),
        ("Retail support tasks", "Correct out of 38", correct, [0, 10, 20, 30, 38], [str(v) for v in correct]),
    )
    positions = range(len(names))
    colors = [COLORS["student"], COLORS["local"]]
    for axis, (title, unit, values, ticks, labels), technique in zip(axes, panels, ("", "", RETAIL_TECHNIQUES), strict=True):
        draw_bar_panel(axis, positions, colors, title, unit, values, ticks, labels, technique=technique)
    axes[0].set_yticks(positions, names)
    axes[0].invert_yaxis()
    return figure


def plot_preference_strength():
    """Compare answers generated after training at three DPO beta values."""
    comparison = json.loads(DEVELOPMENT_SCORECARD.read_text(encoding="utf-8"))
    scores = comparison["scores"]
    checkpoints = ("E4-beta-0.05", "E4", "E4-beta-0.5")
    variants = [scores[name] for name in checkpoints]
    # Use generated-answer scores. The separate preference-training figure
    # measures how the model ranks two supplied replies on validation pairs.
    correct = [sum(score[task] for task in SAHARA_AUTOMATIC) for score in variants]
    support = [score["support_review"] for score in variants]
    base_correct = sum(scores["E2"][task] for task in SAHARA_AUTOMATIC)
    base_support = scores["E2"]["support_review"]

    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.85))
    figure.subplots_adjust(left=0.12, right=0.97, top=0.65, bottom=0.32, wspace=0.33)
    figure.text(0.04, 0.92, "How preference strength affected answer quality", size=16, weight="bold")
    figure.text(0.04, 0.85, "All three runs started from the same supervised fine-tuned Qwen3 (E2)")
    figure.text(0.04, 0.12,
                f"Before preference training, E2 scored {base_correct}/38 on retail support and {base_support:.2f}/5 on written replies.")
    figure.text(0.04, 0.07,
                f"On general questions, beta 0.10 scored {scores['E4']['general']}/25 and beta 0.50 scored {scores['E4-beta-0.5']['general']}/25.")

    panels = (
        ("Retail support tasks", "Correct out of 38", correct, [0, 10, 20, 30, 38], "d"),
        ("Written support replies", "LLM-as-Judge correctness rating\n(GPT-6.1 Terra, mean on a 1–5 scale)",
         support, [0, 1, 2, 3, 4, 5], ".2f"),
    )
    colors = [COLORS["local"], COLORS["student"], COLORS["local"]]
    positions = range(len(checkpoints))
    for axis, (title, unit, values, ticks, label_format), technique in zip(
        axes, panels, (RETAIL_TECHNIQUES, SUPPORT_TECHNIQUE), strict=True,
    ):
        axis.grid(False, axis="x")
        axis.grid(True, axis="y")
        bars = axis.bar(positions, values, width=0.48, color=colors)
        axis.bar_label(bars, labels=[format(value, label_format) for value in values], padding=4, fontsize=9)
        axis.set_xticks(positions, ["0.05", "0.10\nSelected", "0.50"])
        axis.set_yticks(ticks)
        axis.set_ylim(0, ticks[-1] * 1.16)
        evaluation_heading(axis, title, technique)
        axis.set_xlabel("Preference training beta")
        axis.set_ylabel(unit)
        axis.tick_params(axis="both", length=0)
    return figure


def plot_post_training_comparison():
    """Compare the matched development scores of all training stages and variants."""
    scores = json.loads(DEVELOPMENT_SCORECARD.read_text(encoding="utf-8"))["scores"]
    rows = (
        ("E0", "Original Qwen3 (E0)"),
        ("E2", "Supervised fine-tuning (E2)"),
        ("E4", "E2 + DPO, beta 0.1 (E4)"),
        ("E2-QV", "SFT, query/value only"),
        ("E4-beta-0.05", "SFT + DPO, beta 0.05"),
        ("E4-beta-0.5", "SFT + DPO, beta 0.50"),
        ("Luna", "GPT-6 Luna"),
    )
    names = [label for _, label in rows]
    other_color = "#666666"
    highlights = {"E4": COLORS["student"], "Luna": COLORS["hosted"]}
    colors = [highlights.get(checkpoint, other_color) for checkpoint, _ in rows]
    general = [scores[checkpoint]["general"] for checkpoint, _ in rows]
    # Sum only the three retail support tasks with answer keys. Written
    # support replies use a judge rating on a separate scale.
    retail = [sum(scores[checkpoint][task] for task in SAHARA_AUTOMATIC) for checkpoint, _ in rows]
    support = [scores[checkpoint]["support_review"] for checkpoint, _ in rows]

    figure, axes = plt.subplots(1, 3, figsize=(9.4, 4.1), sharey=True)
    figure.subplots_adjust(left=0.25, right=0.98, top=0.69, bottom=0.22, wspace=0.23)
    figure.text(0.04, 0.93, "Answer quality before and after training", size=16, weight="bold")
    figure.text(0.04, 0.88, "All checkpoints answered the same development questions as the Luna API benchmark")
    panels = (
        ("General questions", "Correct out of 25", general, [0, 5, 10, 15, 20, 25], "d"),
        ("Retail support tasks", "Correct out of 38", retail, [0, 10, 20, 30, 38], "d"),
        ("Written support replies", "LLM-as-Judge correctness rating\n(GPT-6.1 Terra, mean 1–5)",
         support, [0, 1, 2, 3, 4, 5], ".2f"),
    )
    positions = range(len(rows))
    techniques = (EVALUATION_TECHNIQUES["general"], RETAIL_TECHNIQUES, SUPPORT_TECHNIQUE)
    for axis, (title, unit, values, ticks, label_format), technique in zip(axes, panels, techniques, strict=True):
        draw_bar_panel(axis, positions, colors, title, unit, values, ticks,
                       [format(value, label_format) for value in values], technique=technique)
        axis.axhline(2.5, color=STYLE["grid.color"], linewidth=0.8)
        axis.axhline(5.5, color=STYLE["grid.color"], linewidth=0.8)

    axes[0].set_yticks(positions, names)
    axes[0].invert_yaxis()
    figure.legend(
        handles=[Patch(color=highlights["E4"], label="Selected checkpoint"),
                 Patch(color=other_color, label="Other Qwen3 checkpoints"),
                 Patch(color=highlights["Luna"], label="API benchmark model")],
        loc="lower left", bbox_to_anchor=(0.036, 0.025), ncols=3, frameon=False,
    )
    return figure


def plot_cloud_serving_diagram():
    """Show the two benchmark paths and how a request moves through EC2."""
    figure = plt.figure(figsize=(10.4, 7.4))
    figure.text(0.04, 0.955, "Where requests go: EC2 and the Luna API", size=16, weight="bold")
    figure.text(0.04, 0.922, "The laptop sends the same retail support prompts to each endpoint")
    architecture = figure.add_axes((0.04, 0.46, 0.92, 0.42))
    sequence = figure.add_axes((0.04, 0.07, 0.92, 0.32))
    for axis in (architecture, sequence):
        axis.set(xlim=(0, 100), ylim=(0, 100))
        axis.set_axis_off()

    def box(axis, x, y, width, height, color, fill):
        axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.30,rounding_size=1.7",
                                     edgecolor=color, facecolor=fill, linewidth=1.0))

    def node(x, y, width, height, title, detail, color, fill="white"):
        box(architecture, x, y, width, height, color, fill)
        center = x + width / 2
        architecture.text(center, y + height * 0.66, title, ha="center", va="center", fontsize=9, weight="bold")
        architecture.text(center, y + height * 0.28, detail, ha="center", va="center", fontsize=8)

    def exchange(left, right, y, color):
        # The two arrowheads show the outgoing prompt and incoming stream.
        architecture.annotate("", xy=(right, y), xytext=(left, y),
                              arrowprops={"arrowstyle": "<->", "color": color, "lw": 1.15})

    ec2 = COLORS["student"]
    luna = COLORS["hosted"]
    neutral = COLORS["local"]
    node(1, 35, 14, 37, "RTX 5050 laptop", "Runs tests and\nrecords replies", neutral, "#f1f4f8")
    node(20, 55, 19, 24, "AWS Session Manager", "Port-forwarding tunnel", ec2)

    # The container mounts the cached model and adapter from the EC2 disk.
    # The host driver gives its CUDA runtime access to the attached GPU.
    box(architecture, 43, 23, 56, 75, ec2, "#edf6f5")
    architecture.text(45, 94, "AWS EC2 instance in us-west-2 · g6.xlarge", fontsize=10, weight="bold", va="center")
    box(architecture, 45, 41, 32, 48, ec2, "#f6faf9")
    architecture.text(46.5, 85, "Ubuntu 24.04 LTS", fontsize=8, weight="bold", va="center")
    box(architecture, 47, 50, 28, 31, ec2, "white")
    architecture.text(48, 77, "Docker", fontsize=8, weight="bold", va="center")
    box(architecture, 48, 52, 26, 21, ec2, "#f6faf9")
    architecture.text(49, 68, "modellab-e4 container", fontsize=8, weight="bold", va="center")
    architecture.text(49, 61, "vLLM API server and inference engine", fontsize=8, va="center")
    architecture.text(49, 55.5, "PyTorch · bitsandbytes · CUDA libraries", fontsize=8, va="center")
    node(80, 50, 17, 31, "NVIDIA L4 · 24 GB", "4-bit Qwen3 weights\nE4 adapter · KV cache", ec2)
    architecture.text(61, 45, "NVIDIA driver on the Linux host", fontsize=8, va="center", ha="center")
    node(45, 25.5, 52, 13, "EBS storage · 150 GiB", "Cached Qwen3 model · E4 adapter files · serve_e4.sh", ec2)
    exchange(15, 20, 67, ec2)
    exchange(39, 48, 67, ec2)
    exchange(74, 80, 63, ec2)

    node(20, 3, 19, 16, "HTTPS", "API request and reply", luna)
    node(43, 3, 56, 16, "GPT-6 Luna", "OpenAI-hosted API", luna, "#fbf1e9")
    # Route the Luna connection down to its lane so the laptop can stay compact.
    luna_path = PlotPath([(15.3, 43), (17.5, 43), (17.5, 11), (19.7, 11)])
    architecture.add_patch(FancyArrowPatch(path=luna_path, arrowstyle="<->", mutation_scale=10,
                                           color=luna, linewidth=1.15))
    exchange(39, 43, 11, luna)

    figure.text(0.04, 0.419, "How one request moves through EC2", size=11, weight="bold")
    # Lifelines show the order of the hops. The return arrow summarizes the
    # streamed response traveling back through the same port and tunnel.
    lanes = (9, 28, 49, 70, 91)
    headers = ("Laptop", "SSM tunnel", "Docker port mapping", "vLLM server", "Qwen3 + E4 on GPU")
    for lane, header in zip(lanes, headers, strict=True):
        sequence.plot([lane, lane], [4, 84], color=STYLE["grid.color"], linewidth=1.15)
        box(sequence, lane - 8.4, 84, 16.8, 14, ec2, "#edf6f5")
        sequence.text(lane, 91, header, ha="center", va="center", fontsize=8, weight="bold")

    def step(source, destination, y, label, *, response=False):
        sequence.annotate("", xy=(destination, y), xytext=(source, y),
                          arrowprops={"arrowstyle": "->", "color": ec2, "lw": 1.0,
                                      "linestyle": "--" if response else "-"})
        sequence.text((source + destination) / 2, y + 2.5, label, ha="center", va="bottom", fontsize=7.5)

    laptop, tunnel, docker, server, gpu = lanes
    step(laptop, tunnel, 73, "HTTP to localhost:8000")
    step(tunnel, docker, 61, "Forward to EC2 port 8000")
    step(docker, server, 49, "Route to container port 8000")
    step(server, gpu, 32, "Run the model")
    step(gpu, server, 20, "Next-token scores", response=True)
    step(server, laptop, 7, "Stream text back through Docker and the tunnel", response=True)
    sequence.text(server, 42, "Tokenize and schedule", ha="center", va="center", fontsize=7.5,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})

    figure.text(0.04, 0.035, "vLLM decodes tokens before streaming text. The EC2 host publishes the container port on localhost.")
    figure.text(0.04, 0.015, "The EC2 security group had no inbound rules.")
    return figure


def plot_final_evaluation_comparison():
    """Compare original Qwen3, trained Qwen3, and Luna on frozen cases."""
    summary = json.loads(HOSTED_FINAL_SCORECARD.read_text(encoding="utf-8"))
    if summary["recorded_cases"] != 100 or summary["errors"]:
        raise ValueError(f"Expected a complete held-out retail support evaluation in {HOSTED_FINAL_SCORECARD}")
    final = json.loads(FINAL_SCORECARD.read_text(encoding="utf-8"))
    baseline = json.loads(FINAL_BASELINE_SCORECARD.read_text(encoding="utf-8"))
    # Stage 4.6 ran only domain-specific cases on EC2. E0 ran on the laptop
    # for both suites, and E4's general score comes from its Stage 3.7 laptop run.
    scores = {
        "e0": baseline["scores"]["E0"],
        "ec2": {**summary["scores"]["ec2"], "general": final["scores"]["E4"]["general"]},
        "luna": {**summary["scores"]["luna"], "general": final["scores"]["Luna"]["general"]},
    }
    systems = (
        ("e0", "Qwen3 base (E0)", "#666666"),
        ("ec2", "Qwen3 + SFT + DPO", COLORS["student"]),
        ("luna", "GPT-6 Luna API", COLORS["hosted"]),
    )

    figure, axes = plt.subplots(1, 3, figsize=(11.6, 4.8), gridspec_kw={"width_ratios": [1, 2.45, 1.85]})
    figure.subplots_adjust(left=0.08, right=0.98, top=0.77, bottom=0.36, wspace=0.37)
    figure.text(0.04, 0.93, "Final evaluation of general and domain-specific tasks", size=16, weight="bold")
    figure.text(0.04, 0.875, "All three models answered the same 50 general questions and 100 retail support cases")
    panels = (
        ("General capabilities", "Correct out of 50", ("general",), ["General\nquestions"],
         [0, 10, 20, 30, 40, 50], "d"),
        ("Domain-specific tasks with answer keys", "Correct out of 25", SAHARA_AUTOMATIC,
         ["Ticket\nlabels", "Detail\nextraction", "Policy\ndecisions"], [0, 5, 10, 15, 20, 25], "d"),
        ("Reply and explanation ratings", "LLM-as-Judge correctness rating\n(GPT-6.1 Terra, mean 1–5)",
         ("policy_review", "support_review"), ["Policy\nexplanations", "Written\nsupport replies"],
         [0, 1, 2, 3, 4, 5], ".2f"),
    )
    for axis, (title, unit, metrics, labels, ticks, label_format) in zip(axes, panels, strict=True):
        # Each model uses the same offset in every panel so that readers can
        # compare deployments while keeping answer counts and ratings separate.
        for offset, (system, _, color) in zip((-0.25, 0, 0.25), systems, strict=True):
            values = [scores[system][metric] for metric in metrics]
            bars = axis.bar([i + offset for i in range(len(metrics))], values, width=0.22, color=color)
            axis.bar_label(bars, labels=[format(v, label_format) for v in values], padding=3, fontsize=8)
        axis.set_title(title, loc="left", fontsize=10, weight="bold")
        axis.set_ylabel(unit)
        axis.set_xticks(range(len(metrics)), labels)
        for position, metric in enumerate(metrics):
            technique = fill(EVALUATION_TECHNIQUES[metric], width=25, break_on_hyphens=False)
            axis.annotate(f"({technique})", (position, 0), xycoords=axis.get_xaxis_transform(),
                          xytext=(0, -30), textcoords="offset points", ha="center", va="top",
                          fontsize=7.2, color=STYLE["xtick.color"], annotation_clip=False)
        axis.set_yticks(ticks)
        axis.set_ylim(0, ticks[-1] * 1.16)
        axis.set_xlim(-0.5, len(metrics) - 0.5)
        axis.tick_params(axis="both", length=0)
        axis.grid(False, axis="x")
        axis.grid(True, axis="y")

    figure.legend(handles=[Patch(color=color, label=label) for _, label, color in systems],
                  loc="lower left", bbox_to_anchor=(0.036, 0.135), ncols=3, frameon=False)
    totals = [sum(scores[system][metric] for metric in SAHARA_AUTOMATIC[:2]) for system, _, _ in systems]
    figure.text(0.04, 0.09, "Base Qwen3 ran on the laptop. Trained Qwen3 ran on the laptop for general questions "
                "and on EC2 for domain-specific tasks.")
    figure.text(0.04, 0.05, f"Ticket labeling and detail extraction combined: base Qwen3 {totals[0]}/50, "
                f"trained Qwen3 {totals[1]}/50, and Luna {totals[2]}/50.")
    return figure


def load_serving_sweeps():
    """Load the short sweeps with the same prompts and latency targets."""
    summaries = [json.loads((RESULTS / "benchmarks" / run_id / "summary.json").read_text(encoding="utf-8"))
                 for run_id in SERVING_SWEEPS]
    reference = summaries[0]
    levels = {"ec2": {}, "luna": {}}
    for summary in summaries:
        if summary["workload"] != reference["workload"] or summary["thresholds"] != reference["thresholds"]:
            raise ValueError("Serving sweeps must share the same prompt workload and evaluation targets")
        for level in summary["levels"]:
            provider_levels = levels[level["provider"]]
            concurrency = level["concurrency"]
            if concurrency in provider_levels:
                raise ValueError(f"Duplicate {level['provider']} short sweep at concurrency {concurrency}")
            provider_levels[concurrency] = level
    return levels, reference["thresholds"]


def format_concurrency_axis(axis):
    # A log scale keeps the low-concurrency measurements visible alongside
    # the high-load sweep. Show request counts instead of powers of ten.
    ticks = [1, 4, 16, 50, 125, 250, 500]
    axis.set_xscale("log")
    axis.set_xticks(ticks, [str(tick) for tick in ticks])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xlim(0.88, 580)
    axis.set_xlabel("Simultaneous requests (log scale)")
    axis.tick_params(axis="both", length=0)
    axis.grid(True, axis="both")


def plot_hosted_latency():
    """Plot the slow-end wait to see the first text and to receive the full reply."""
    levels, thresholds = load_serving_sweeps()
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.5))
    figure.subplots_adjust(left=0.10, right=0.975, top=0.77, bottom=0.29, wspace=0.26)
    figure.text(0.04, 0.93, "How long users wait for the first text and full reply", size=16, weight="bold")
    figure.text(0.04, 0.87, "The 95th percentile is the time within which 95% of measured replies started or finished")
    panels = (
        ("Time to first text", "first_text_seconds", "p95_first_text_seconds"),
        ("Time to full reply", "last_text_seconds", "p95_last_text_seconds"),
    )
    for axis, (title, metric, threshold) in zip(axes, panels, strict=True):
        # Draw one line per endpoint. Luna's series ends at the last tested
        # level and leaves higher loads blank.
        for provider, label, color, marker in SERVING_SYSTEMS:
            series = sorted(levels[provider].items())
            axis.plot([load for load, _ in series], [level[metric]["p95"] for _, level in series],
                      color=color, marker=marker, markersize=4, linewidth=1.4, label=label)
            axis.scatter(125, levels[provider][125][metric]["p95"], marker=marker, s=58,
                         edgecolors=color, facecolors="white", linewidths=1.2, zorder=4)
        axis.axhline(thresholds[threshold], color=COLORS["local"], linestyle="--", linewidth=1.0,
                     label="Evaluation target")
        axis.set_title(f"{title} · {thresholds[threshold]:g} s target", loc="left", fontsize=10, weight="bold")
        axis.set_ylabel("95th-percentile wait (seconds)")
        axis.set_ylim(bottom=0)
        format_concurrency_axis(axis)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.036, 0.15), ncols=3, frameon=False)
    first = [levels[provider][125]["first_text_seconds"]["p95"] for provider, *_ in SERVING_SYSTEMS]
    last = [levels[provider][125]["last_text_seconds"]["p95"] for provider, *_ in SERVING_SYSTEMS]
    figure.text(0.04, 0.097, f"At 125 simultaneous requests (outlined markers), EC2 reached first text in {first[0]:.3f} s "
                f"and Luna in {first[1]:.3f} s.")
    figure.text(0.04, 0.049, f"Full replies took {last[0]:.3f} s on EC2 and {last[1]:.3f} s on Luna at the 95th percentile. "
                "The Luna sweep ended at 175.")
    return figure


def plot_hosted_throughput_and_failures():
    """Compare completed replies and failures at each tested concurrency."""
    levels, thresholds = load_serving_sweeps()
    path = RESULTS / "benchmarks" / "20261230T140942-hosted-serving-ed906d8e" / "summary.json"
    sustained, = json.loads(path.read_text(encoding="utf-8"))["levels"]

    figure, (rate_axis, failure_axis) = plt.subplots(1, 2, figsize=(10.4, 4.5))
    figure.subplots_adjust(left=0.10, right=0.975, top=0.77, bottom=0.29, wspace=0.26)
    figure.text(0.04, 0.93, "Replies per second and request failures under load", size=16, weight="bold")
    figure.text(0.04, 0.87, "Both endpoints served the same ticket-labeling and detail-extraction prompts")

    # Keep the longer test separate from the short sweeps. Luna's hollow
    # failure markers leave the EC2 markers visible when both report zero.
    for provider, label, color, marker in SERVING_SYSTEMS:
        series = sorted(levels[provider].items())
        loads = [load for load, _ in series]
        rate_axis.plot(loads, [level["completed_requests_per_second"] for _, level in series],
                       color=color, marker=marker, markersize=4, linewidth=1.4, label=label)
        failure_axis.plot(loads, [100 * level["failure_rate"] for _, level in series],
                          color=color, marker=marker, markersize=6 if provider == "luna" else 4,
                          markerfacecolor="none" if provider == "luna" else color, linewidth=1.4,
                          zorder=2 if provider == "luna" else 3, label=label)

    sustained_handle = rate_axis.scatter(sustained["concurrency"], sustained["completed_requests_per_second"],
                                         marker="D", s=55, facecolors="white", edgecolors=COLORS["student"],
                                         linewidths=1.2, zorder=4, label="Longer EC2 run")
    failure_axis.scatter(sustained["concurrency"], 100 * sustained["failure_rate"], marker="D", s=55,
                         facecolors="white", edgecolors=COLORS["student"], linewidths=1.2, zorder=4)
    target = 100 * thresholds["failure_rate"]
    target_handle = failure_axis.axhline(target, color=COLORS["local"], linestyle="--", linewidth=1.0,
                                         label=f"{target:g}% failure limit")
    rate_axis.set_title("Throughput", loc="left", fontsize=10, weight="bold")
    rate_axis.set_ylabel("Completed replies per second")
    rate_axis.set_ylim(bottom=0)
    failure_axis.set_title("Request failures", loc="left", fontsize=10, weight="bold")
    failure_axis.set_ylabel("Share of requests that failed (%)")
    failure_axis.set_ylim(-0.06, 1.10)
    failure_axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for axis in (rate_axis, failure_axis):
        format_concurrency_axis(axis)

    figure.legend(handles=[*rate_axis.lines, sustained_handle, target_handle], loc="lower left",
                  bbox_to_anchor=(0.036, 0.15), ncols=4, frameon=False)
    figure.text(0.04, 0.097, f"At 100 simultaneous requests, the longer EC2 run sustained "
                f"{sustained['completed_requests_per_second']:.2f} replies/s for {sustained['elapsed_seconds']:.0f} s with no failures.")
    figure.text(0.04, 0.049, "Luna’s failures at 125–175 simultaneous requests were connection errors. "
                "EC2 recorded no failed requests in these sweeps.")
    return figure


def load_hosted_cost_inputs():
    """Recover Stage 4.8 pricing inputs from the recorded serving runs."""
    levels, _ = load_serving_sweeps()
    capacity = 125
    replies_per_second = levels["ec2"][capacity]["completed_requests_per_second"]
    # Stage 4.8 uses the three 500-request Luna batches and the study's
    # recorded Standard API prices per million uncached input/output tokens.
    usage = [levels["luna"][load]["usage"] for load in (50, 75, 100)]
    if any(batch["reported_requests"] != 500 or batch["cached_prompt_tokens"] for batch in usage):
        raise ValueError("Expected three uncached 500-request Luna batches for the cost estimates")
    total_requests = sum(batch["reported_requests"] for batch in usage)
    total_cost = sum(0.10 * batch["prompt_tokens"] + 0.50 * batch["completion_tokens"] for batch in usage)
    luna_per_request = total_cost / (1_000_000 * total_requests)
    ec2_per_hour = 0.8048  # Recorded g6.xlarge on-demand compute rate in us-west-2.
    return capacity, replies_per_second, luna_per_request, ec2_per_hour


def plot_hosted_hourly_cost_and_servers():
    """Show the cost crossover and the projected EC2 fleet at larger loads."""
    capacity, replies_per_second, luna_per_request, ec2_per_hour = load_hosted_cost_inputs()
    hourly_questions_per_load = replies_per_second * 3_600 / capacity
    luna_per_load_hour = luna_per_request * hourly_questions_per_load
    crossover = ec2_per_hour / luna_per_load_hour
    peak_load = 1_000
    fleet_sizes = list(range(1, peak_load // capacity + 1))
    boundaries = [0, *[count * capacity for count in fleet_sizes]]
    # Each server covers the entire range up to and including its capacity.
    fleet_steps = [1, *fleet_sizes]
    ec2 = COLORS["student"]
    luna = COLORS["hosted"]

    figure, (zoom, cost, fleet) = plt.subplots(1, 3, figsize=(12, 5))
    figure.subplots_adjust(left=0.083, right=0.972, top=0.73, bottom=0.30, wspace=0.34)
    figure.text(0.04, 0.93, "Projected hourly serving cost and EC2 servers needed", size=16, weight="bold")
    figure.text(0.04, 0.87, "Both services are priced for the same volume of short ticket-labeling and detail-extraction requests")

    ec2_line = zoom.plot([0, 25], [ec2_per_hour, ec2_per_hour], color=ec2, linewidth=1.6,
                         label="Qwen3 on EC2 (compute)")[0]
    luna_line = zoom.plot([0, 25], [0, 25 * luna_per_load_hour], color=luna, linewidth=1.6,
                          label="GPT-6 Luna API")[0]
    zoom.vlines(crossover, 0, ec2_per_hour, color=COLORS["local"], linestyle="--", linewidth=0.9)
    zoom.scatter(crossover, ec2_per_hour, s=24, color=COLORS["local"], zorder=3)
    zoom.annotate(f"Break-even\n{crossover:.1f} in progress",
                  (crossover, ec2_per_hour), xytext=(-7, 13), textcoords="offset points", ha="right",
                  fontsize=8)
    zoom.set(xlim=(0, 25), ylim=(0, 2), ylabel="Estimated cost (USD/hour)")
    zoom.set_yticks([0, 0.5, 1, 1.5, 2], ["$0", "$0.50", "$1", "$1.50", "$2"])
    zoom.set_xticks([0, 5, 10, 15, 20, 25])
    zoom.set_title("Break-even at low traffic", loc="left", fontsize=10, weight="bold")

    cost.step(boundaries, [count * ec2_per_hour for count in fleet_steps], where="pre",
              color=ec2, linewidth=1.6)
    cost.plot([0, peak_load], [0, peak_load * luna_per_load_hour], color=luna, linewidth=1.6)
    cost.set_ylim(0, 80)
    cost.set_yticks([0, 20, 40, 60, 80], ["$0", "$20", "$40", "$60", "$80"])
    cost.set_ylabel("Estimated cost (USD/hour)")
    cost.set_title("Cost as traffic grows", loc="left", fontsize=10, weight="bold")
    for value, color, offset in ((peak_load * luna_per_load_hour, luna, 5),
                                 (fleet_sizes[-1] * ec2_per_hour, ec2, 6)):
        cost.annotate(f"${value:.2f}", (peak_load, value), xytext=(0, offset),
                      textcoords="offset points", ha="right", color=color, fontsize=8)

    fleet.step(boundaries, fleet_steps, where="pre", color=ec2, linewidth=1.6)
    fleet.set(ylim=(0, 9), ylabel="EC2 servers (g6.xlarge)")
    fleet.set_yticks([0, 2, 4, 6, 8])
    fleet.set_title("EC2 servers as traffic grows", loc="left", fontsize=10, weight="bold")
    for axis in (cost, fleet):
        axis.set_xlim(0, peak_load)
        axis.set_xticks([0, 250, 500, 750, 1000], ["0", "250", "500", "750", "1,000"])
    for axis in (zoom, cost, fleet):
        axis.set_xlabel("Simultaneous requests (EC2 reference)")
        axis.grid(False, axis="x")
        axis.grid(True, axis="y")
        axis.tick_params(axis="both", length=0)

    figure.legend(handles=[ec2_line, luna_line], loc="lower left",
                  bbox_to_anchor=(0.035, 0.148), ncols=2, frameon=False)
    figure.text(0.04, 0.098, f"Traffic and fleet sizing use a short EC2 test that completed {replies_per_second:.2f} replies/s "
                f"at {capacity} simultaneous requests per server.")
    figure.text(0.04, 0.048, "EC2 costs use the study’s on-demand compute rate for us-west-2 and exclude disk, "
                "public IPv4, load balancing, data transfer, taxes, and spare capacity.")
    return figure


def plot_hosted_cost_per_request_and_correct_answer():
    """Price the same structured workload before and after adjusting for accuracy."""
    capacity, replies_per_second, luna_per_request, ec2_compute = load_hosted_cost_inputs()
    # Apply the Stage 4.8 traffic model at 100 requests in progress. The
    # per-request estimate spreads one server's full hourly bill over that load.
    requests_per_hour = replies_per_second * 3_600 * 100 / capacity
    ec2_per_hour = ec2_compute + 12 / 730 + 0.005  # Monthly gp3 disk and hourly public IPv4.
    costs_per_request = {"ec2": ec2_per_hour / requests_per_hour, "luna": luna_per_request}

    summary = json.loads(HOSTED_FINAL_SCORECARD.read_text(encoding="utf-8"))
    # Use the frozen scores for the same two tasks served in the load benchmark.
    # A correct answer costs total spend divided by the expected correct count.
    tasks = ("ticket_classification", "information_extraction")
    case_count = sum(summary["metrics"][task]["cases"] for task in tasks)
    if case_count != 50 or summary["errors"]:
        raise ValueError(f"Expected 50 matched structured cases in {HOSTED_FINAL_SCORECARD}")
    correct = {provider: sum(summary["scores"][provider][task] for task in tasks)
               for provider, _, _, _ in SERVING_SYSTEMS}
    costs_per_correct = {provider: cost * case_count / correct[provider]
                         for provider, cost in costs_per_request.items()}

    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), sharey=True)
    figure.subplots_adjust(left=0.18, right=0.98, top=0.71, bottom=0.33, wspace=0.22)
    figure.text(0.04, 0.92, "Projected serving cost per request and per correct answer", size=16, weight="bold")
    figure.text(0.04, 0.85, "Same volume of short ticket-labeling and detail-extraction requests, "
                "at the traffic level modeled for 100 simultaneous EC2 requests")

    positions = [1, 0]
    colors = [color for _, _, color, _ in SERVING_SYSTEMS]
    axes[0].set_yticks(positions, [label for _, label, _, _ in SERVING_SYSTEMS])
    panels = (("Per million requests", costs_per_request), ("Per million correct answers", costs_per_correct))
    for axis, (title, costs) in zip(axes, panels, strict=True):
        values = [1_000_000 * costs[provider] for provider, _, _, _ in SERVING_SYSTEMS]
        bars = axis.barh(positions, values, height=0.5, color=colors)
        axis.bar_label(bars, labels=[f"${value:.2f}" for value in values], padding=5, fontsize=9)
        axis.set_title(title, loc="left", fontsize=11, weight="bold")
        axis.set(xlim=(0, 42), ylim=(-0.55, 1.55), xlabel="Estimated cost (USD)")
        axis.set_xticks([0, 10, 20, 30, 40])
        axis.tick_params(axis="both", length=0)

    figure.text(0.04, 0.13, f"Cost per correct answer uses held-out accuracy on the two tasks "
                f"(Qwen3 on EC2 {correct['ec2']}/{case_count}, Luna {correct['luna']}/{case_count}).")
    figure.text(0.04, 0.074, "EC2 includes compute, disk, and public IPv4 for one running server. "
                "Luna uses measured token usage and the study’s Standard API prices.")
    return figure


def save_figure(figure, name):
    # The SVG preserves vector geometry. The PNG is a 300 dpi preview.
    svg_dir = OUTPUT / "svg"
    png_dir = OUTPUT / "png"
    svg_dir.mkdir(exist_ok=True)
    png_dir.mkdir(exist_ok=True)
    figure.savefig(svg_dir / f"{name}.svg", metadata={"Date": None})
    figure.savefig(png_dir / f"{name}.png", dpi=300)
    plt.close(figure)
    print(f"Saved visuals/svg/{name}.svg and visuals/png/{name}.png")


def main():
    with plt.rc_context(STYLE):
        save_figure(plot_development_comparison(), "1.5-model-evaluation-comparison")
        save_figure(plot_development_efficiency(), "1.5-retail-support-accuracy-speed-memory")
        save_figure(plot_sft_learning_curve(), "2.4-supervised-fine-tuning-learning-curve")
        save_figure(plot_sft_answer_changes(), "2.6-answers-fixed-and-missed-after-fine-tuning")
        save_figure(plot_dpo_learning_curve(), "3.2-preference-training-learning-curve")
        save_figure(plot_adapter_comparison(), "3.3-adapter-layer-comparison")
        save_figure(plot_preference_strength(), "3.3-preference-strength-comparison")
        save_figure(plot_post_training_comparison(), "3.4-post-training-comparison")
        save_figure(plot_cloud_serving_diagram(), "4.4-cloud-serving-diagram")
        save_figure(plot_final_evaluation_comparison(), "4.6-final-evaluation-comparison")
        save_figure(plot_hosted_latency(), "4.7-hosted-latency")
        save_figure(plot_hosted_throughput_and_failures(), "4.7-hosted-throughput-and-failures")
        save_figure(plot_hosted_hourly_cost_and_servers(), "4.8-hosted-hourly-cost-and-servers")
        save_figure(plot_hosted_cost_per_request_and_correct_answer(), "4.8-cost-per-request-and-correct-answer")


if __name__ == "__main__":
    main()
