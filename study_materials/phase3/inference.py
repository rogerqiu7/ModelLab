import time
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

class LocalLLM:

    def __init__(self, model_id, quantization=None):

        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = (
            torch.bfloat16
            if self.device == "cuda"
            else torch.float32
        )

        print(f"Loading {model_id} on {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Store the precision configuration for experiment tracking.
        self.quantization = quantization

        if quantization == "4bit":

            if self.device != "cuda":
                raise RuntimeError(
                    "This experiment requires a CUDA GPU."
                )

            # NF4 is a 4-bit weight representation commonly
            # used with pretrained neural network weights.
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True
            )

            # Load the quantized model directly onto the GPU.
            # Do not move it afterward with the ordinary .to() call.
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=quant_config,
                device_map={"": 0},
                dtype=self.dtype
            )

        elif quantization is None:

            # Original unquantized loading behavior.
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=self.dtype
            ).to(self.device)

        else:
            raise ValueError("Unsupported quantization mode")

        self.model.eval()

    def generate(
        self,
        prompt,
        max_new_tokens=64,
        temperature=0.0,
        seed=42
    ):

        # Reset the random seed to improve reproducibility
        # when sampling is enabled.
        torch.manual_seed(seed)

        messages = [
            {"role": "user", "content": prompt}
        ]

        # Format the prompt using the model's native chat template.
        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Convert the formatted text into PyTorch tensors.
        # Move those tensors onto the same device as the model.
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            add_special_tokens=False
        ).to(self.device)

        input_tokens = inputs["input_ids"].shape[1]

        # Temperature zero will mean greedy decoding in our engine.
        # We do not pass temperature=0 directly to Transformers.
        generation_config = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id
        }

        if temperature > 0:
            generation_config["temperature"] = temperature
            generation_config["top_p"] = 1.0
            generation_config["top_k"] = 0

        # GPU operations can execute asynchronously.
        # Synchronization makes our timing more accurate.
        if self.device == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        # Disable gradient tracking because we are doing inference,
        # not training. This reduces memory consumption.
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                **generation_config
            )

        if self.device == "cuda":
            torch.cuda.synchronize()

        latency = time.perf_counter() - start

        # generate() returns both the original input tokens
        # and the newly generated tokens.
        # Remove the input so we only retain the answer.
        generated_tokens = output[0, input_tokens:]

        response = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        output_tokens = len(generated_tokens)

        # Return both the answer and performance information.
        return {
            "model": self.model_id,
            "prompt": prompt,
            "response": response,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_seconds": latency,
            "tokens_per_second": output_tokens / max(latency, 1e-9),
            "quantization": self.quantization or str(self.dtype)
        }



# This block only runs if we execute inference.py directly.
# Importing LocalLLM from another file will not execute this test.
if __name__ == "__main__":

    llm = LocalLLM(
    "Qwen/Qwen2.5-1.5B-Instruct",
    quantization="4bit"
)

    result = llm.generate(
        "What is the capital of France? Respond with only the city."
    )

    for key, value in result.items():
        print(f"{key}: {value}")


    from study_materials.phase3.metrics import perplexity

    texts = [
        "The capital of France is Paris.",
        "The capital of France is banana refrigerator."
    ]

    for text in texts:

        score = perplexity(llm, text)

        print(f"Perplexity: {score:.2f} | {text}")
    