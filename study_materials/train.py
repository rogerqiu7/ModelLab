import argparse
import json
import torch

from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

from study_materials.preference_data import (
    MODEL_ID,
    TRAIN_SERVICES,
    VALIDATION_SERVICES,
    build_dataset
)


# Allow us to select different experiments
# without manually editing the training script.
parser = argparse.ArgumentParser()

parser.add_argument("--method", choices=["sft", "dpo"], required=True)
parser.add_argument("--beta", type=float, default=0.1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--verbose-only", action="store_true")

args = parser.parse_args()

set_seed(args.seed)

assert torch.cuda.is_available(), "CUDA is not available."

use_bf16 = torch.cuda.is_bf16_supported()

# Determine the output directory for this experiment.
name = args.method

if args.method == "dpo":
    name += f"_b{args.beta}"

    if args.verbose_only:
        name += "_verbose"

output_dir = f"./runs/{name}_seed{args.seed}"


# Load the same original model for every experiment.
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16 if use_bf16 else torch.float32,
    use_kernels=False
)

# Disable KV caching during training.
model.config.use_cache = False


# Train only the LoRA adapter parameters.
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.0,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM"
)


train_dataset = build_dataset(
    TRAIN_SERVICES,
    verbose_only=args.verbose_only
)

validation_dataset = build_dataset(VALIDATION_SERVICES)


# Keep these settings identical between experiments.
common_config = dict(
    output_dir=output_dir,
    num_train_epochs=3,
    learning_rate=5e-5,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    max_length=128,
    bf16=use_bf16,
    fp16=not use_bf16,
    eval_strategy="epoch",
    logging_steps=5,
    save_strategy="no",
    report_to="none",
    seed=args.seed,
    data_seed=args.seed
)


if args.method == "dpo":

    training_args = DPOConfig(
        **common_config,
        beta=args.beta,
        precompute_ref_log_probs=True
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        peft_config=lora_config
    )

else:

    # SFT only learns from the chosen responses.
    # It does not receive the rejected responses.
    train_dataset = train_dataset.remove_columns("rejected")
    train_dataset = train_dataset.rename_column("chosen", "completion")

    validation_dataset = validation_dataset.remove_columns("rejected")
    validation_dataset = validation_dataset.rename_column(
        "chosen", "completion"
    )

    training_args = SFTConfig(
        **common_config,
        completion_only_loss=True
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        peft_config=lora_config
    )


# Start training.
trainer.train()

# Save the LoRA adapter and tokenizer.
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)

# Save the training metrics for later analysis.
Path(output_dir, "training_log.json").write_text(
    json.dumps(trainer.state.log_history, indent=2)
)

print("Saved experiment to:", output_dir)