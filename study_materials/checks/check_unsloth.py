import torch
from transformers import (
    Mistral3ForConditionalGeneration,
    AutoTokenizer
)

model_id = "unsloth/Ministral-3-3B-Instruct-2512-bnb-4bit"

# 1. Add fix_mistral_regex=True to silence the regex warning and fix punctuation splitting
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    fix_mistral_regex=True
)

# 2. Add use_kernels=False so it skips Linux-only Triton/Liger kernels on Windows
model = Mistral3ForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto",
    use_kernels=False
)

model.eval()
print("Model loaded!")

# messages = [
#     {
#         "role": "user",
#         "content": "What is machine learning?"
#     }
# ]

# inputs = tokenizer.apply_chat_template(
#     messages,
#     add_generation_prompt=True,
#     return_tensors="pt",
#     return_dict=True
# ).to(model.device)

# with torch.inference_mode():
#     outputs = model.generate(
#         **inputs,
#         max_new_tokens=200,
#         do_sample=False
#     )

# input_length = inputs["input_ids"].shape[-1]
# generated_tokens = outputs[0][input_length:]

# answer = tokenizer.decode(
#     generated_tokens,
#     skip_special_tokens=True
# )

# print(answer)

for name, parameter in model.named_parameters():
    print(
        name,
        parameter.shape,
        parameter.dtype,
        parameter.device
    )