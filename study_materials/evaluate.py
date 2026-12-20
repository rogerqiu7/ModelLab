import sys
import re
import time
import torch
import torch.nn.functional as F

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from study_materials.preference_data import MODEL_ID, TEST_SERVICES, build_dataset


def load_model(adapter=None):

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # Load a trained LoRA adapter if one was specified.
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)

    model = model.to("cuda")
    model.eval()

    return model, tokenizer


def tokenize_messages(tokenizer, messages, generation_prompt=False):

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=generation_prompt
    )

    return tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    ).input_ids.to("cuda")


@torch.inference_mode()
def completion_logprobs(model, tokenizer, prompt, completion):

    prompt_ids = tokenize_messages(tokenizer, prompt, True)

    full_ids = tokenize_messages(
        tokenizer,
        prompt + completion
    )

    prompt_length = prompt_ids.shape[1]

    # Ensure we are scoring exactly the completion
    # following the original prompt.
    assert torch.equal(
        full_ids[:, :prompt_length],
        prompt_ids
    )

    # Logits represent next-token predictions.
    logits = model(full_ids).logits[:, :-1, :]

    # Convert logits into log probabilities.
    logprobs = F.log_softmax(logits.float(), dim=-1)

    # Retrieve the probability assigned to each actual token.
    targets = full_ids[:, 1:]

    token_logprobs = logprobs.gather(
        -1,
        targets.unsqueeze(-1)
    ).squeeze(-1)

    # Exclude tokens belonging to the prompt.
    completion_scores = token_logprobs[:, prompt_length - 1:]

    return {
        "total": completion_scores.sum().item(),
        "mean": completion_scores.mean().item()
    }


@torch.inference_mode()
def generate(model, tokenizer, messages):

    inputs = tokenize_messages(tokenizer, messages, True)

    torch.cuda.synchronize()
    start = time.perf_counter()

    outputs = model.generate(
        inputs,
        max_new_tokens=64,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    # Decode only the newly generated tokens.
    response = tokenizer.decode(
        outputs[0, inputs.shape[1]:],
        skip_special_tokens=True
    ).strip()

    return response, elapsed


def evaluate(adapter=None):

    model, tokenizer = load_model(adapter)
    dataset = build_dataset(TEST_SERVICES)

    exact_matches = 0
    correct_codes = 0
    preference_wins = 0
    chosen_nll = 0
    latencies = []

    # Warm up the GPU before measuring latency.
    generate(model, tokenizer, dataset[0]["prompt"])

    torch.cuda.reset_peak_memory_stats()

    for row in dataset:

        expected = row["chosen"][0]["content"]
        expected_code = expected.split(" | ")[0]

        response, latency = generate(
            model, tokenizer, row["prompt"]
        )

        # Strict correctness of the entire formatted response.
        exact_matches += int(response == expected)

        # Separate classification accuracy from formatting.
        codes = set(re.findall(r"\b(NET|AUTH|DB)\b", response))
        correct_codes += int(codes == {expected_code})

        # Score both supplied completions directly.
        chosen = completion_logprobs(
            model, tokenizer, row["prompt"], row["chosen"]
        )

        rejected = completion_logprobs(
            model, tokenizer, row["prompt"], row["rejected"]
        )

        preference_wins += int(chosen["total"] > rejected["total"])

        chosen_nll += -chosen["mean"]
        latencies.append(latency)


    n = len(dataset)

    print("Model:", adapter or "Original")
    print("Exact match:", exact_matches / n)
    print("Classification accuracy:", correct_codes / n)
    print("Raw preference win rate:", preference_wins / n)
    print("Mean chosen token loss:", chosen_nll / n)

    print("Average latency:", sum(latencies) / n)
    print(
        "Peak allocated VRAM GB:",
        torch.cuda.max_memory_allocated() / 1024**3
    )


if __name__ == "__main__":

    adapter = sys.argv[1] if len(sys.argv) > 1 else None

    evaluate(adapter)