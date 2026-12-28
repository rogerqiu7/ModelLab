"""Train an all-linear or query/value-only QLoRA adapter on Sahara."""

import argparse
import gc
from datetime import datetime, timezone
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter
from uuid import uuid4

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from peft import prepare_model_for_kbit_training

from inference import generate
from models import MODEL_IDS, chat_inputs, load_model
from training.sft_data import load_reviewed_splits


ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3"
SEED = 42
LEARNING_RATE = 2e-4
GIB = 1024**3
LORA_SETTINGS = {
    "r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
    "target_modules": "all-linear", "bias": "none", "task_type": "CAUSAL_LM",
}


def prepare_full_run(args, summary):
    train_rows, validation_rows, data = load_reviewed_splits()
    order = []
    rng = random.Random(SEED)
    for _ in range(args.epochs):
        # Every case appears once per pass. Shuffle each pass reproducibly
        # so neighboring examples do not all come from the same scenario.
        epoch = list(range(len(train_rows)))
        rng.shuffle(epoch)
        order.extend(epoch)
    summary["datasets"] = data
    summary["training_order"] = [train_rows[index]["id"] for index in order]
    print(f"Using {len(train_rows)} training examples for {args.epochs} epochs "
          f"({len(order)} examples seen) and {len(validation_rows)} validation examples.")
    return train_rows, validation_rows, order


def prepare_examples(rows, formatter, tokenizer, model_type, max_length):
    examples = []
    for row in rows:
        prompt = row["prompt"]
        # Use the exact prefix the evaluator gives Qwen. Train on the tokens
        # it should write next, including the end-of-turn token.
        prefix = chat_inputs(formatter, model_type, prompt)["input_ids"]
        answer = tokenizer.encode(row["completion"], add_special_tokens=False)
        if not answer:
            raise ValueError(f"{row['id']} has an empty answer.")
        completion = torch.tensor([answer + [tokenizer.eos_token_id]], dtype=torch.long)
        input_ids = torch.cat((prefix, completion), dim=-1)
        if input_ids.size(-1) > max_length:
            raise ValueError(
                f"{row['id']} has {input_ids.size(-1)} tokens, above the "
                f"{max_length}-token limit. The example was not truncated."
            )
        # Transformers ignores labels set to -100. The prompt still provides
        # context to the model, and only the answer contributes to loss.
        targets = torch.cat((torch.full_like(prefix, -100), completion), dim=-1)
        examples.append((row["id"], prompt, input_ids, targets, completion.numel()))
    return examples


def adapter_state(model):
    # CPU copies let us compare weights after freeing the original GPU model.
    weights = get_peft_model_state_dict(model, save_embedding_layers=False)
    return {name: value.detach().cpu() for name, value in weights.items()}


def memory_peaks():
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
    }


@torch.no_grad()
def measure_validation(model, examples, dtype):
    # Use the same answer-only target both times. Validation never updates
    # weights. Average over answer tokens so each token has equal weight.
    model.eval()
    torch.cuda.synchronize()
    start = perf_counter()
    total_loss = 0.0
    total_tokens = 0
    for case_id, _, ids, targets, count in examples:
        with torch.autocast("cuda", dtype=dtype):
            loss = model(input_ids=ids.to(model.device), labels=targets.to(model.device)).loss.item()
        if not isfinite(loss):
            raise RuntimeError(f"Non-finite validation loss for {case_id}.")
        total_loss += loss * count
        total_tokens += count
    torch.cuda.synchronize()
    return {"loss": total_loss / total_tokens, "seconds": perf_counter() - start,
            "examples": len(examples), "answer_tokens_including_eos": total_tokens}


def train(args, train_rows, validation_rows, order, folder, summary, *, lora_settings, revision):
    torch.manual_seed(SEED)
    summary["stage"] = "base_load"
    print(f"Loading {MODEL_IDS[MODEL]} in {args.precision}...")
    start = perf_counter()
    if revision is None:
        # Resolve the Hub commit for runs without a pinned comparison base.
        config_path = Path(hf_hub_download(MODEL_IDS[MODEL], "config.json"))
        revision = config_path.parent.name
    summary["model_revision"] = revision
    model, formatter, tokenizer, dtype = load_model(MODEL, args.precision, revision=revision)
    torch.cuda.synchronize()
    summary.update(
        compute_dtype=str(dtype),
        base_load_seconds=perf_counter() - start, base_load_memory=memory_peaks(),
    )

    summary["stage"] = "training_setup"
    torch.cuda.reset_peak_memory_stats()
    examples = prepare_examples(train_rows, formatter, tokenizer, model.config.model_type, args.max_length)
    validation = prepare_examples(
        validation_rows, formatter, tokenizer, model.config.model_type, args.max_length
    )
    summary["examples"] = [
        {"id": case_id, "sequence_tokens": ids.numel(), "answer_tokens_including_eos": count}
        for case_id, _, ids, _, count in examples
    ]
    # A generation cache is unnecessary during training. Recompute some
    # activations during backpropagation to reduce peak VRAM.
    model.config.use_cache = False
    checkpointing = {"use_reentrant": False}
    if args.precision == "4bit":
        model = prepare_model_for_kbit_training(model, activation_checkpointing_kwargs=checkpointing)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpointing)
    config = LoraConfig(**lora_settings, revision=revision)
    model = get_peft_model(model, config)
    model.train()
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any(".lora_" not in name for name, _ in trainable):
        raise RuntimeError("Expected only LoRA weights to be trainable.")
    summary["trainable_parameters"], summary["total_parameters"] = model.get_nb_trainable_parameters()
    before = adapter_state(model)
    optimizer = torch.optim.AdamW(
        [param for _, param in trainable], lr=LEARNING_RATE, foreach=False, fused=False,
    )

    if validation:
        summary["stage"] = "validation_before"
        summary["validation"] = {"before": measure_validation(model, validation, dtype)}
        print(f"Validation before training | loss {summary['validation']['before']['loss']:.4f}")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    summary["stage"] = "training"
    model.train()
    # Accumulate gradients one case at a time. Carry the final four cases
    # from the first full pass into the next batch, giving 75 groups of
    # eight across the two passes and the same weight for every case.
    steps = summary["updates"]
    total_updates = len(order) // args.accumulation
    for step in range(total_updates):
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        batch_start = step * args.accumulation
        for index in order[batch_start:batch_start + args.accumulation]:
            _, _, ids, targets, _ = examples[index]
            with torch.autocast("cuda", dtype=dtype):
                loss = model(input_ids=ids.to(model.device), labels=targets.to(model.device)).loss
            value = loss.detach().item()
            if not isfinite(value):
                raise RuntimeError(f"Non-finite training loss at update {step + 1}.")
            (loss / args.accumulation).backward()
            losses.append(value)
        optimizer.step()
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        mean_loss = sum(losses) / len(losses)
        steps.append({"step": step + 1, "seconds": seconds, "loss": mean_loss})
        print(f"Update {step + 1}/{total_updates} | loss {mean_loss:.4f} | {seconds:.2f} s", flush=True)

    summary["training_memory"] = memory_peaks()
    summary["training_seconds"] = sum(step["seconds"] for step in steps)
    # The first update includes the optimizer's initial allocations.
    summary["median_update_seconds"] = median(step["seconds"] for step in (steps[1:] or steps))
    if validation:
        summary["stage"] = "validation_after"
        optimizer.zero_grad(set_to_none=True)
        summary["validation"]["after"] = measure_validation(model, validation, dtype)
        print(f"Validation after training | loss {summary['validation']['after']['loss']:.4f}")

    summary["stage"] = "adapter_save"
    trained = adapter_state(model)
    if before.keys() != trained.keys() or not any(
        not torch.equal(before[name], weight) for name, weight in trained.items()
    ):
        raise RuntimeError("No adapter weights changed during training.")
    if not all(torch.isfinite(weight).all().item() for weight in trained.values()):
        raise RuntimeError("The trained adapter contains non-finite weights.")
    model.save_pretrained(folder / "adapter", safe_serialization=True, save_embedding_layers=False)
    summary["adapter_weights_changed"] = True
    return examples[0][1], revision, trained


def verify_reload(args, folder, summary, prompt, revision, trained):
    # The training model and optimizer have gone out of scope. Reload a
    # fresh copy of the same base so the check exercises the saved files.
    summary["stage"] = "adapter_reload"
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base, formatter, tokenizer, _ = load_model(MODEL, args.precision, revision=revision)
    model = PeftModel.from_pretrained(base, folder / "adapter").eval()
    reloaded = adapter_state(model)
    if trained.keys() != reloaded.keys() or not all(
        torch.equal(weight, reloaded[name]) for name, weight in trained.items()
    ):
        raise RuntimeError("Reloaded adapter weights differ from the trained weights.")
    inputs = chat_inputs(formatter, base.config.model_type, prompt).to(model.device)
    tokens = generate(model, tokenizer, inputs, max_new_tokens=32)
    reply = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    if not reply:
        raise RuntimeError("The reloaded adapter returned an empty reply.")
    summary["reload"] = {"adapter_weights_match": True, "reply": reply, **memory_peaks()}
    print(f"Adapter reload verified. Sample reply: {reply}")


def run_sft(args, prepare_data, run_label, *, experiment=None, lora_settings=LORA_SETTINGS,
            revision=None):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Training requires a CUDA GPU with BF16 support.")

    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%dT%H%M%S}-{run_label}-{uuid4().hex[:8]}"
    folder = ROOT / "results" / "training" / run_id
    folder.mkdir(parents=True)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    summary = {
        "run_id": run_id, "started_at": started.isoformat(), "model_id": MODEL_IDS[MODEL],
        "status": "incomplete", "settings": vars(args), "seed": SEED,
        "learning_rate": LEARNING_RATE, "optimizer": "AdamW", "lora": lora_settings,
        "python": platform.python_version(), "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "transformers", "bitsandbytes", "peft")},
        "device": torch.cuda.get_device_name(), "starting_free_gib": free / GIB,
        "total_vram_gib": total / GIB, "updates": [],
    }
    label = experiment or "pilot"
    if experiment:
        summary["experiment"] = experiment
    print(f"Recording {label} in {folder}", flush=True)
    try:
        summary["stage"] = "dataset"
        train_rows, validation_rows, order = prepare_data(args, summary)
        if not order or len(order) % args.accumulation:
            raise ValueError("The training order must fill whole adapter updates.")
        prompt, revision, trained = train(
            args, train_rows, validation_rows, order, folder, summary,
            lora_settings=lora_settings, revision=revision,
        )
        verify_reload(args, folder, summary, prompt, revision, trained)
        summary.update(status="ok", stage="complete")
        if experiment:
            peak = summary["training_memory"]["peak_allocated_gib"]
            print(f"{experiment} complete | {len(summary['updates'])} updates | "
                  f"{summary['training_seconds']:.1f} s training | {peak:.2f} GiB peak allocated")
    except (KeyboardInterrupt, Exception) as error:
        summary.update(
            status="failed", error=f"{type(error).__name__}: {error}", failure_memory=memory_peaks()
        )
        raise SystemExit(f"{summary['stage']} failed: {summary['error']}") from error
    finally:
        finished = datetime.now(timezone.utc)
        summary["finished_at"] = finished.isoformat()
        summary["elapsed_seconds"] = (finished - started).total_seconds()
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"{label.capitalize()} summary: {folder / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-value", action="store_true",
                        help="Train a fresh adapter on query and value projections only.")
    parser.add_argument("--training-run", type=Path,
                        help="Original E2 training run that pins the base for --query-value.")
    options = parser.parse_args()
    if options.query_value != (options.training_run is not None):
        parser.error("--query-value and --training-run must be used together.")

    # Both full SFT runs use the same settings and start with a fresh adapter.
    args = argparse.Namespace(epochs=2, accumulation=8, precision="4bit", max_length=384)
    if options.query_value:
        from evaluation.compare_e2 import load_e2_export

        # Use E2's exact base revision so the comparison only changes where
        # the new adapter is attached. The E2 adapter itself is never loaded.
        _, revision, _ = load_e2_export(options.training_run)
        lora_settings = {**LORA_SETTINGS, "target_modules": ["q_proj", "v_proj"]}
        run_sft(args, prepare_full_run, f"{MODEL}-4bit-e2-qv", experiment="E2-QV",
                lora_settings=lora_settings, revision=revision)
    else:
        run_sft(args, prepare_full_run, f"{MODEL}-4bit-e2", experiment="E2")


if __name__ == "__main__":
    main()
