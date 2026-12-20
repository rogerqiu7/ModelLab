"""
Capstone: run the project's main Qwen-versus-Ministral experiments.

Quick check:  python phase2.py --quick
Full run:     python phase2.py

The full run uses CUDA and can take several minutes.
"""

import gc
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from study_materials.phase3.evaluate import evaluate_model, load_dataset
from study_materials.phase3.inference import LocalLLM
from study_materials.phase3.judge import LLMJudge
from study_materials.phase3.metrics import (
    classification_metrics,
    perplexity,
    semantic_similarity,
)
from study_materials.phase3.performance import benchmark_performance


# Change these settings to try different model behavior or run lengths.
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "phase2"
QWEN_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MINISTRAL_ID = "unsloth/Ministral-3-3B-Instruct-2512-bnb-4bit"
JUDGE_ID = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

TEMPERATURES = [0.0, 0.5, 1.0]
SEEDS = [42, 43, 44]
MAX_NEW_TOKENS = 64
PUBLIC_MATH_SAMPLES = 20  # Set to 0 if you want to skip the GSM8K download.

PERPLEXITY_TEXTS = [
    "The capital of France is Paris.",
    "The capital of France is banana refrigerator.",
]

PERFORMANCE_PROMPTS = [
    "Explain how a neural network works.",
    "Describe three benefits of exercise.",
    "Explain the difference between a list and a tuple in Python.",
    "Explain why the sky appears blue.",
]


class MinistralLLM(LocalLLM):
    """Reuse LocalLLM's text generation, but load Ministral correctly."""

    def __init__(self):
        # The selected 4-bit Ministral checkpoint is intended for CUDA.
        if not torch.cuda.is_available():
            raise RuntimeError("Ministral requires a CUDA GPU.")

        self.model_id = MINISTRAL_ID
        self.device = "cuda"
        self.dtype = torch.bfloat16
        self.quantization = "checkpoint 4-bit"

        # Fix this tokenizer's known regex issue.
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            fix_mistral_regex=True,
        )

        # Ministral 3 needs the image/text conditional-generation loader.
        # Disabling optional kernels avoids the missing-Triton error on Windows.
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            dtype=self.dtype,
            device_map="auto",
            use_kernels=False,
        )
        self.model.eval()


def load_model(name):
    """Use each model's matching Transformers loader."""
    if name == "qwen":
        return LocalLLM(QWEN_ID)
    return MinistralLLM()


def test_perplexity(model):
    """Lower perplexity means the model found the sentence more predictable."""
    return {
        text: perplexity(model, text)
        for text in PERPLEXITY_TEXTS
    }


def test_classification_metrics():
    """Demonstrate precision, recall, and F1 on fixed example labels."""
    actual = [1] * 100 + [0] * 900
    predicted = [1] * 80 + [0] * 20 + [1] * 40 + [0] * 860
    return classification_metrics(actual, predicted)


def run_judge(questions, baseline_answers, quick):
    """Ask SmolLM to grade answers and choose between the two models."""
    judge_model = LocalLLM(JUDGE_ID)
    judge = LLMJudge(judge_model)
    results = []

    # Judge just one example in quick mode, two in the full experiment.
    sample_count = 1 if quick else 2
    for question in questions[:sample_count]:
        qwen_answer = baseline_answers["qwen"][question["id"]]
        ministral_answer = baseline_answers["ministral"][question["id"]]

        # Score each answer against the same reference answer.
        qwen_score = judge.evaluate(
            question["prompt"], qwen_answer, question["expected"]
        )
        ministral_score = judge.evaluate(
            question["prompt"], ministral_answer, question["expected"]
        )

        # Reverse the order too, to see if placement changes the decision.
        comparison = judge.compare_both_orders(
            question["prompt"], qwen_answer, ministral_answer
        )
        results.append({
            "id": question["id"],
            "qwen_score": qwen_score,
            "ministral_score": ministral_score,
            "comparison": comparison,
        })

    # Free GPU memory before any optional public benchmark loads a model.
    del judge, judge_model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def final_number(text):
    """Read final answers in the common GSM8K, boxed, or plain-text formats."""
    patterns = [
        r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\{\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}",
        r"(?:final answer|answer)\s*(?:is|:)?\s*"
        r"\$?([+-]?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$",
    ]
    for pattern in patterns:
        found = re.findall(pattern, text, flags=re.IGNORECASE)
        if found:
            return found[-1].replace(",", "")
    return None


def test_public_math():
    """Optionally compare the models on a small public GSM8K math sample."""
    if PUBLIC_MATH_SAMPLES == 0:
        return []

    # The public dataset is downloaded only when the setting above is nonzero.
    from datasets import load_dataset

    questions = (
        load_dataset("openai/gsm8k", "main", split="test")
        .shuffle(seed=42)
        .select(range(PUBLIC_MATH_SAMPLES))
    )
    results = []

    for name in ("qwen", "ministral"):
        model = load_model(name)
        for index, question in enumerate(questions):
            prompt = (
                "Solve this math problem. Show your work and finish with "
                "#### NUMBER.\n\n"
                f"{question['question']}"
            )
            response = model.generate(
                prompt, max_new_tokens=256, temperature=0.0
            )["response"]
            expected = final_number(question["answer"])
            predicted = final_number(response)
            results.append({
                "model": name,
                "expected": expected,
                "prediction": predicted,
                "format_valid": predicted is not None,
                "correct": predicted is not None and predicted == expected,
            })
            print(f"GSM8K {name} {index + 1}: {predicted} (expected {expected})")

        # Only one answer model stays in memory at a time.
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return results


def summarize_public_math(results):
    """Keep answer-format compliance separate from actual math accuracy."""
    summary = {}
    for name in ("qwen", "ministral"):
        model_answers = [row for row in results if row["model"] == name]
        if model_answers:
            summary[name] = {
                "format_accuracy": sum(
                    row["format_valid"] for row in model_answers
                ) / len(model_answers),
                "math_accuracy": sum(
                    row["correct"] for row in model_answers
                ) / len(model_answers),
            }
    return summary


def save_report(run_summaries):
    """Save a table and two simple charts comparing accuracy and speed."""
    matplotlib.use("Agg")  # Save images without opening chart windows.
    import matplotlib.pyplot as plt
    import pandas as pd

    # Average repeated runs at each temperature and keep their variation.
    table = pd.DataFrame(run_summaries)
    grouped = (
        table.groupby(["model_name", "temperature"])
        .agg(
            accuracy=("accuracy", "mean"),
            variation=("accuracy", "std"),
            tokens_per_second=("tokens_per_second", "mean"),
        )
        .reset_index()
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(RESULTS / "summary.csv", index=False)

    # Plot how accuracy changes as generation becomes more random.
    for name, rows in grouped.groupby("model_name"):
        plt.errorbar(
            rows["temperature"],
            rows["accuracy"] * 100,
            yerr=rows["variation"].fillna(0) * 100,
            marker="o",
            label=name,
        )
    plt.xlabel("Temperature")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy by temperature")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "accuracy_by_temperature.png")
    plt.close()

    # Plot the trade-off between answer accuracy and generation speed.
    for name, rows in grouped.groupby("model_name"):
        plt.scatter(
            rows["tokens_per_second"],
            rows["accuracy"] * 100,
            label=name,
        )
    plt.xlabel("Tokens per second")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy versus speed")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "accuracy_versus_speed.png")
    plt.close()
    return grouped.to_dict(orient="records")


def main():
    """Run the tests in order, then save all answers and summaries."""
    quick = "--quick" in sys.argv

    # Run the existing tests for exact, numeric, and JSON answer matching.
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(ROOT / "test_metrics.py")],
        cwd=ROOT,
        check=True,
    )

    # The Ministral 4-bit model requires an NVIDIA GPU.
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires a CUDA GPU.")
    print("GPU:", torch.cuda.get_device_name(0))

    # Load the 12 hand-written math, knowledge, reasoning, and instruction tests.
    questions = load_dataset(ROOT / "data" / "benchmark.jsonl")
    if quick:
        # Quick mode keeps one question from each category.
        first_by_category = {}
        for question in questions:
            first_by_category.setdefault(question["category"], question)
        questions = list(first_by_category.values())
        temperatures = [0.0, 0.7]
        seeds = SEEDS[:1]
        prompts = PERFORMANCE_PROMPTS[:2]
        repeats = 1
    else:
        temperatures = TEMPERATURES
        seeds = SEEDS
        prompts = PERFORMANCE_PROMPTS
        repeats = 3

    answers_by_run = []
    run_summaries = []
    baseline_answers = {"qwen": {}, "ministral": {}}
    extra_metrics = {}

    # Load one model at a time to avoid using GPU memory for both together.
    for name in ("qwen", "ministral"):
        model = load_model(name)
        print(f"\n--- Testing {name.upper()} ---")

        # These are the earlier perplexity and performance experiments.
        extra_metrics[name] = {
            "perplexity": test_perplexity(model),
            "performance": benchmark_performance(
                model, prompts, repeats=repeats
            )["summary"],
        }

        # Temperature changes randomness; seeds let us repeat that setting.
        for temperature in temperatures:
            run_seeds = [seeds[0]] if temperature == 0 else seeds
            for seed in run_seeds:
                answers = evaluate_model(
                    model,
                    questions,
                    temperature=temperature,
                    seed=seed,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
                run_summaries.append({
                    "model_name": name,
                    "temperature": temperature,
                    "seed": seed,
                    "accuracy": sum(row["correct"] for row in answers)
                    / len(answers),
                    "tokens_per_second": sum(
                        row["output_tokens"] for row in answers
                    )
                    / max(sum(row["latency_seconds"] for row in answers), 1e-9),
                })

                # The zero-temperature answers are the stable baseline.
                if temperature == 0:
                    for question, answer in zip(questions, answers):
                        baseline_answers[name][question["id"]] = (
                            answer["response"]
                        )
                        answer["semantic_similarity"] = semantic_similarity(
                            answer["response"], question["expected"]
                        )

                # Keep the raw model output so mistakes can be inspected later.
                for answer in answers:
                    answer.update({
                        "model_name": name,
                        "temperature": temperature,
                        "seed": seed,
                    })
                answers_by_run.extend(answers)

        # Release this model before loading the next one.
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # This is the project's example of precision, recall, and F1.
    # It demonstrates the metric; it is not an accuracy score for either LLM.
    classification_demo = test_classification_metrics()

    # SmolLM judges each model's answer and compares them head-to-head.
    judge_results = run_judge(questions, baseline_answers, quick)

    # Set PUBLIC_MATH_SAMPLES above to 20 to include GSM8K.
    public_math_results = [] if quick else test_public_math()

    # Write a compact report and detailed JSON results.
    report = save_report(run_summaries)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "question_count": len(questions),
        "temperatures": temperatures,
        "seeds": seeds,
        "model_metrics": extra_metrics,
        "runs": run_summaries,
        "report": report,
        "classification_demo": classification_demo,
        "judge": judge_results,
        "public_math": public_math_results,
        "public_math_summary": summarize_public_math(public_math_results),
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (RESULTS / "predictions.json").write_text(
        json.dumps(answers_by_run, indent=2), encoding="utf-8"
    )
    print(f"\nFinished. Results are in: {RESULTS}")


if __name__ == "__main__":
    main()
