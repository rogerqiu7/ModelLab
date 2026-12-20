from transformers import AutoConfig

model_id = "mistralai/Ministral-3-3B-Instruct-2512"

config = AutoConfig.from_pretrained(model_id)

print(config)

text_config = getattr(config, "text_config", config)

print("Layers:", text_config.num_hidden_layers)
print("Hidden size:", text_config.hidden_size)
print("Vocabulary:", text_config.vocab_size)
print("Attention heads:", text_config.num_attention_heads)