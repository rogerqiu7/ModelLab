---
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen3-4B-Instruct-2507
base_model_relation: adapter
tags:
- lora
- qlora
- dpo
---

# ModelLab E4 · Qwen3-4B-Instruct-2507

E4 is a LoRA adapter for Sahara, a fictional online retailer. ModelLab used 4-bit QLoRA to train the E2 adapter on 300 reviewed support examples, then continued training the same adapter with direct preference optimization on 160 preference pairs at beta `0.1`. E4 contains the resulting adapter weights and loads directly on Qwen3. The training lineage and evaluation results are in the [ModelLab results](https://github.com/rogerqiu7/ModelLab/blob/main/results.md#stage-36--selected-checkpoint-and-final-evaluation-settings).

The [pinned Qwen3 base revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) is `cdbee75f17c01a7cc42f958dc650907174af0554`. The project evaluated E4 with 4-bit NF4 base weights, double quantization, BF16 compute, the original Qwen chat template, greedy decoding, and a maximum of 128 new tokens.

## Load the adapter

Use a CUDA GPU with BF16 support, a CUDA-enabled PyTorch build, and Transformers, PEFT, Accelerate, bitsandbytes, and huggingface-hub. The base and adapter will download on the first run. Set `adapter_revision` to a full Hub commit SHA to reproduce a specific release.

```python
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base_repo = "Qwen/Qwen3-4B-Instruct-2507"
base_revision = "cdbee75f17c01a7cc42f958dc650907174af0554"
adapter_repo = "rogerqiu77/modellab-qwen3-4b-e4-sft-dpo"
adapter_revision = "main"

# Reproduce the evaluated 4-bit base and apply the final adapter to it.
tokenizer = AutoTokenizer.from_pretrained(base_repo, revision=base_revision)
base = AutoModelForCausalLM.from_pretrained(
    base_repo,
    revision=base_revision,
    device_map={"": 0},
    dtype=torch.bfloat16,
    use_kernels=False,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
)
adapter_dir = snapshot_download(
    adapter_repo,
    revision=adapter_revision,
    allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
)
model = PeftModel.from_pretrained(base, adapter_dir).eval()

# Supply the task, case facts, and current policy in the same prompt.
messages = [{
    "role": "user",
    "content": (
        "Write a brief Sahara customer support reply. "
        "Case facts: An unopened laptop was delivered 12 calendar days ago. "
        "The customer asks if it can be returned. "
        "Policy RET-01: Unopened electronics can be returned through the end "
        "of the 30th calendar day after delivery."
    ),
}]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
).to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, do_sample=False, max_new_tokens=128)

# Decode only the generated reply. The output tensor begins with the prompt.
reply = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(reply, skip_special_tokens=True))
```

## Intended use and limits

E4 was evaluated on synthetic retail-support cases with supplied facts and policies. The example above is a loading smoke test. For benchmark prompts, cases, and scoring, see the [ModelLab evaluation code](https://github.com/rogerqiu7/ModelLab/tree/main/evaluation). For any support workflow, supply the applicable policy and case facts at inference time, and verify decisions before acting on them.
