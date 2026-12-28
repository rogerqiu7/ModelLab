"""Run the Sahara DPO pilot or train an E4 checkpoint from the saved E2 adapter."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import random
from statistics import mean
from time import perf_counter
from types import MappingProxyType
from uuid import uuid4

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from torch.nn import functional as F

from checks.check_evaluation_data import require
from evaluation.compare_e2 import load_e2_export
from evaluation.metrics import score_reply
from evaluation.prompts import PROMPT_VERSION, build_prompt
from models import MODEL_IDS, load_model
from training.build_cases import OUTPUT, TASKS, fingerprint, resources, rows
from training.sft import GIB, MODEL, ROOT, SEED, adapter_state, memory_peaks, prepare_examples, verify_reload


ACCUMULATION = 4
BETA = 0.1
LEARNING_RATE = 5e-5
# Keep the full policy and case facts. Some prompts exceed 256 tokens.
MAX_LENGTH = 384
PRECISION = "4bit"


def load_pairs():
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    require(manifest["prompt_version"] == PROMPT_VERSION, "Preference prompts need a fresh export.")
    labels, policies = resources()
    splits = {}
    metadata = {"prompt_version": PROMPT_VERSION}
    for split, count in (("train", 160), ("validation", 40)):
        pair_path = OUTPUT / f"dpo_{split}.jsonl"
        case_path = OUTPUT / f"cases_{split}.jsonl"
        for path in (pair_path, case_path):
            require(fingerprint(path) == manifest["files"][path.name]["sha256"],
                    f"File changed: {path.name}")
        cases = {case["id"]: case for case in rows(case_path)}
        pairs = rows(pair_path)
        require(len(pairs) == len({pair["id"] for pair in pairs}) == count,
                f"Expected {count} distinct {split} pairs.")
        for pair in pairs:
            identifier = pair["id"]
            case = cases.get(identifier)
            require(case is not None and case["split"] == split, f"Wrong case split: {identifier}")
            require(pair["prompt"] == build_prompt(case, labels, policies),
                    f"Prompt differs from the current case and policy: {identifier}")
            chosen, rejected = pair["chosen"], pair["rejected"]
            require(chosen.strip() and rejected.strip() and chosen.strip() != rejected.strip(),
                    f"Expected two distinct, nonempty replies: {identifier}")
            require(chosen == case["answer"] and rejected == case["rejected"],
                    f"Replies differ from the source case: {identifier}")
            # Open-ended support replies still need human review for policy and tone.
            require(score_reply(case, chosen, labels).get("correct", True)
                    and not score_reply(case, rejected, labels).get("correct", False),
                    f"An automatically scored preference failed: {identifier}")
            pair["task"] = case["task"]
        counts = Counter(pair["task"] for pair in pairs)
        require(counts == dict.fromkeys(TASKS, count // len(TASKS)),
                f"Unbalanced {split} preference pairs.")
        splits[split] = pairs
        metadata[split] = {"file": pair_path.name, "sha256": fingerprint(pair_path),
                           "count": count, "by_task": dict(counts)}

    for key in ("id", "prompt"):
        require({pair[key] for pair in splits["train"]}.isdisjoint(
            pair[key] for pair in splits["validation"]), f"Preference splits share a {key}.")
    return splits, metadata


def select_training_pairs(train, *, pilot):
    rng = random.Random(SEED)
    if pilot:
        selected = []
        for task in TASKS:
            selected.extend(rng.sample([pair for pair in train if pair["task"] == task], 4))
    else:
        # E4 sees every training pair once. Shuffle a copy with a fixed seed
        # so the order can be reproduced for the later beta comparisons.
        selected = list(train)
    rng.shuffle(selected)
    return selected


def prepare_pairs(pairs, formatter, tokenizer, model_type):
    # Reuse the SFT chat template, prompt mask, EOS handling, and length
    # guard on both replies. The whole prompt stays visible to the model.
    chosen = prepare_examples(
        [{**pair, "completion": pair["chosen"]} for pair in pairs],
        formatter, tokenizer, model_type, MAX_LENGTH,
    )
    rejected = prepare_examples(
        [{**pair, "completion": pair["rejected"]} for pair in pairs],
        formatter, tokenizer, model_type, MAX_LENGTH,
    )
    return {good[0]: (good, bad) for good, bad in zip(chosen, rejected, strict=True)}


def reply_log_probability(model, example, dtype):
    _, _, ids, targets, answer_tokens = example
    # The token before each answer token predicts it. Keep only the vocab
    # logits needed for those predictions to limit memory on the laptop.
    with torch.autocast("cuda", dtype=dtype):
        logits = model(input_ids=ids.to(model.device), logits_to_keep=answer_tokens + 1).logits
    answer_logits = logits[0, :-1].float()
    answer_ids = targets[0, -answer_tokens:].to(model.device)
    # Summed negative cross-entropy is the reply's log probability,
    # including the end-of-turn token. Prompt tokens contribute no loss.
    return -F.cross_entropy(answer_logits, answer_ids, reduction="sum")


def preference_loss(chosen, rejected, reference_chosen, reference_rejected, *, beta):
    # DPO rewards an increase in the chosen-versus-rejected gap relative to E2.
    improvement = (chosen - reference_chosen) - (rejected - reference_rejected)
    return -F.logsigmoid(beta * improvement), improvement


@torch.no_grad()
def cache_reference(model, examples, ids, dtype):
    scores = {}
    for identifier in ids:
        values = tuple(reply_log_probability(model, example, dtype).item()
                       for example in examples[identifier])
        require(all(isfinite(value) for value in values), f"Non-finite E2 score: {identifier}")
        scores[identifier] = values
    return scores


@torch.no_grad()
def measure_validation(model, examples, ids, dtype, reference, *, beta):
    losses, gaps, improvements = [], [], []
    for identifier in ids:
        chosen, rejected = (reply_log_probability(model, example, dtype)
                            for example in examples[identifier])
        loss, improvement = preference_loss(chosen, rejected, *reference[identifier], beta=beta)
        losses.append(loss.item())
        gaps.append((chosen - rejected).item())
        improvements.append(improvement.item())
    require(all(map(isfinite, losses + gaps + improvements)), "Non-finite DPO validation scores.")
    return {"pairs": len(ids), "loss": mean(losses), "mean_log_probability_margin": mean(gaps),
            "mean_margin_improvement_over_e2": mean(improvements),
            "max_absolute_margin_change": max(map(abs, improvements)),
            "preference_accuracy": mean(gap > 0 for gap in gaps)}


def train_dpo(adapter, revision, folder, summary, *, pilot, beta):
    torch.manual_seed(SEED)
    summary["stage"] = "dataset"
    splits, summary["datasets"] = load_pairs()
    selected = select_training_pairs(splits["train"], pilot=pilot)
    train_ids = [pair["id"] for pair in selected]
    validation_ids = [pair["id"] for pair in splits["validation"]]
    updates, leftover = divmod(len(train_ids), ACCUMULATION)
    require(updates > 0 and not leftover, "The training pairs must fill whole DPO updates.")
    summary["training_order"] = train_ids
    counts_key = "pilot_pairs_by_task" if pilot else "training_pairs_by_task"
    summary[counts_key] = dict(Counter(pair["task"] for pair in selected))
    print(f"Checked {len(splits['train'])} training and {len(validation_ids)} validation pairs. "
          f"Using {len(train_ids)} training pairs for {updates} updates.", flush=True)

    summary["stage"] = "model_load"
    base, formatter, tokenizer, dtype = load_model(MODEL, PRECISION, revision=revision)
    summary["compute_dtype"] = str(dtype)
    summary["stage"] = "token_lengths"
    # Check both replies for all 200 pairs, even when the pilot uses a subset.
    examples = prepare_pairs(splits["train"] + splits["validation"], formatter, tokenizer,
                             base.config.model_type)
    longest = max(example[2].numel() for pair in examples.values() for example in pair)
    summary["longest_sequence_tokens"] = longest
    print(f"Longest prompt plus reply: {longest}/{MAX_LENGTH} tokens.", flush=True)

    summary["stage"] = "adapter_load"
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, activation_checkpointing_kwargs={"use_reentrant": False},
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    model.train()
    # Disable LoRA dropout so both the cached reference and trainable
    # adapter score replies with the same deterministic forward settings.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    require(bool(trainable) and all(".lora_" in name for name, _ in trainable),
            "Expected only the existing E2 LoRA weights to be trainable.")
    summary["trainable_parameters"], summary["total_parameters"] = model.get_nb_trainable_parameters()
    before = adapter_state(model)

    summary["stage"] = "reference"
    reference_ids = train_ids + validation_ids
    print(f"Scoring {len(reference_ids)} pairs with frozen E2...", flush=True)
    start = perf_counter()
    # Cache E2's scores before the first update. Keep immutable scores in
    # memory and save them for inspection instead of loading a second model.
    reference = MappingProxyType(
        cache_reference(model, examples, reference_ids, dtype),
    )
    reference_path = folder / "reference_scores.json"
    reference_path.write_text(json.dumps({
        identifier: {"chosen": pair[0], "rejected": pair[1]} for identifier, pair in reference.items()
    }, indent=2) + "\n", encoding="utf-8")
    summary["reference"].update(scores_file=reference_path.name, pairs=len(reference),
                                scoring_seconds=perf_counter() - start)
    validation_before = measure_validation(model, examples, validation_ids, dtype, reference,
                                           beta=beta)
    summary["validation"] = {"before": validation_before}
    require(validation_before["max_absolute_margin_change"] < 0.01,
            "The starting adapter does not match its cached E2 reference scores.")
    print(f"E2 reference cached | validation loss {validation_before['loss']:.4f}", flush=True)

    summary["stage"] = "training"
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=LEARNING_RATE,
                                  foreach=False, fused=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for step in range(updates):
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        batch_start = step * ACCUMULATION
        for identifier in train_ids[batch_start:batch_start + ACCUMULATION]:
            chosen, rejected = (reply_log_probability(model, example, dtype)
                                for example in examples[identifier])
            loss, improvement = preference_loss(chosen, rejected, *reference[identifier], beta=beta)
            value = loss.item()
            require(isfinite(value), f"Non-finite DPO loss: {identifier}")
            if step == 0:
                require(abs(improvement.item()) < 0.01,
                        f"Initial training scores differ from frozen E2: {identifier}")
            (loss / ACCUMULATION).backward()
            losses.append(value)
        optimizer.step()
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        summary["updates"].append({"step": step + 1, "loss": mean(losses), "seconds": seconds})
        print(f"Update {step + 1}/{updates} | loss {mean(losses):.4f} | {seconds:.2f} s", flush=True)

    summary["training_memory"] = memory_peaks()
    summary["training_seconds"] = sum(update["seconds"] for update in summary["updates"])
    summary["stage"] = "validation_after"
    optimizer.zero_grad(set_to_none=True)
    validation_after = measure_validation(model, examples, validation_ids, dtype, reference, beta=beta)
    summary["validation"]["after"] = validation_after
    print(f"Validation after training | loss {validation_after['loss']:.4f}", flush=True)

    summary["stage"] = "adapter_save"
    trained = adapter_state(model)
    require(before.keys() == trained.keys() and any(
        not torch.equal(before[name], weight) for name, weight in trained.items()
    ), "The E2 adapter did not change during DPO.")
    require(all(torch.isfinite(weight).all().item() for weight in trained.values()),
            "The trained adapter has non-finite weights.")
    model.save_pretrained(folder / "adapter", safe_serialization=True, save_embedding_layers=False)
    summary["adapter_weights_changed"] = True
    return examples[train_ids[0]][0][1], trained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="Run four DPO updates.")
    mode.add_argument("--full", action="store_true", help="Train E4 on all 160 preference pairs.")
    parser.add_argument("--training-run", type=Path, required=True, help="Completed Stage 2 E2 run.")
    parser.add_argument("--beta", type=float, choices=(0.05, BETA, 0.5), default=BETA,
                        help="Set DPO beta for a full run (default: %(default)s).")
    args = parser.parse_args()
    if args.pilot and args.beta != BETA:
        parser.error("The pilot uses beta 0.1. Use --full for the beta variants.")
    args.precision = PRECISION
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("DPO training requires a CUDA GPU with BF16 support.")
    adapter, revision, digest = load_e2_export(args.training_run)
    config_path = adapter / "adapter_config.json"
    config_digest = fingerprint(config_path)

    started = datetime.now(timezone.utc)
    experiment, suffix = ("DPO pilot", "pilot") if args.pilot else ("E4", "e4")
    if args.beta != BETA:
        experiment, suffix = f"E4 beta {args.beta:g}", f"e4-beta-{args.beta:g}"
    run_id = f"{started:%Y%m%dT%H%M%S}-{MODEL}-dpo-{suffix}-{uuid4().hex[:8]}"
    folder = ROOT / "results" / "training" / run_id
    folder.mkdir(parents=True)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    summary = {
        "run_id": run_id, "experiment": experiment, "status": "incomplete",
        "started_at": started.isoformat(), "model_id": MODEL_IDS[MODEL],
        "model_revision": revision, "precision": PRECISION,
        "reference": {"training_run": str(args.training_run), "adapter_sha256": digest,
                      "adapter_config_sha256": config_digest},
        "beta": args.beta, "seed": SEED, "learning_rate": LEARNING_RATE, "epochs": 1,
        "pairs_per_update": ACCUMULATION, "max_sequence_tokens": MAX_LENGTH, "optimizer": "AdamW",
        "device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "transformers", "bitsandbytes", "peft")},
        "starting_free_gib": free / GIB, "total_vram_gib": total / GIB, "updates": [],
    }
    print(f"Recording {experiment} in {folder}", flush=True)
    try:
        prompt, trained = train_dpo(adapter, revision, folder, summary,
                                    pilot=args.pilot, beta=args.beta)
        verify_reload(args, folder, summary, prompt, revision, trained)
        summary["stage"] = "reference_check"
        _, _, final_digest = load_e2_export(args.training_run)
        require(digest == final_digest and config_digest == fingerprint(config_path),
                "The original E2 adapter files changed during DPO training.")
        summary["reference"]["source_unchanged"] = True
        summary.update(status="ok", stage="complete")
        print(f"{experiment} complete", flush=True)
    except (KeyboardInterrupt, Exception) as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}",
                       failure_memory=memory_peaks())
        raise SystemExit(f"{summary['stage']} failed: {summary['error']}") from error
    finally:
        finished = datetime.now(timezone.utc)
        summary["finished_at"] = finished.isoformat()
        summary["elapsed_seconds"] = (finished - started).total_seconds()
        path = folder / "summary.json"
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"{experiment} summary: {path}", flush=True)


if __name__ == "__main__":
    main()
