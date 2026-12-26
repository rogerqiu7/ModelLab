"""Load one ModelLab checkpoint at a time and prepare text-only chat inputs."""

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
)


# The Qwen checkpoint serves as both the quick smoke test and a benchmark
# candidate; keep separate aliases so the smoke check stays distinct.
MODEL_IDS = {
    "smoke": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen3": "Qwen/Qwen3-4B-Instruct-2507",
    "smollm": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "gemma": "google/gemma-3-270m-it",
    "granite": "ibm-granite/granite-4.0-350m",
}
BENCHMARK_MODELS = tuple(name for name in MODEL_IDS if name != "smoke")


def load_metadata(model_name, *, revision=None):
    """Load the config and chat formatter without downloading weights."""
    model_id = MODEL_IDS[model_name]
    config = AutoConfig.from_pretrained(model_id, revision=revision)

    # Multimodal checkpoints can have a processor-owned chat template.
    # It still applies when the conversation contains only text.
    if getattr(config, "vision_config", None) is not None:
        processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        return config, processor, processor.tokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    return config, tokenizer, tokenizer


def chat_inputs(formatter, model_type, prompt, *, tokenize=True):
    # Processors expect typed content blocks. Tokenizers accept plain text.
    content = prompt
    if hasattr(formatter, "tokenizer"):
        content = [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]

    # These templates support switching off their thinking mode.
    options = {}
    if model_type in {"qwen3_5", "smollm3"}:
        options["enable_thinking"] = False

    if tokenize:
        options.update(return_dict=True, return_tensors="pt")

    # The generation marker tells the model where the assistant reply begins.
    return formatter.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=tokenize, **options
    )


def load_model(model_name, precision, *, revision=None):
    """Load the full checkpoint on GPU 0 in the requested precision."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run python -m checks.check_gpu first."
        )

    config, formatter, tokenizer = load_metadata(model_name, revision=revision)
    model_class = AutoModelForCausalLM
    if getattr(config, "vision_config", None) is not None:
        model_class = AutoModelForImageTextToText

    # A fixed device map keeps loading honest about VRAM. If the model
    # does not fit, the run fails instead of silently offloading to the CPU.
    options = {"device_map": {"": 0}, "use_kernels": False}
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if precision == "4bit":
        # Store supported linear weights in NF4. The compute dtype controls
        # the arithmetic performed when those weights are used.
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = model_class.from_pretrained(
        MODEL_IDS[model_name], config=config, dtype=dtype,
        revision=revision, **options
    )
    return model.eval(), formatter, tokenizer, dtype
