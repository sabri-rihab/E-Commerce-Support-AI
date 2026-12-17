import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = 'Qwen/Qwen2.5-1.5B-Instruct'

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    dtype=torch.bfloat16, 
    device_map='cuda'
)

print('device     :', model.device)
print('dtype      :', model.dtype)
print('parameters :', round(model.num_parameters() / 1e9, 2), 'B')
print('GPU memory :', round(torch.cuda.memory_allocated() / 1e9, 2), 'GB')

# model characteristics
config = model.config
print('layers          :', config.num_hidden_layers)
print('hidden size     :', config.hidden_size)
print('FFN size        :', config.intermediate_size)
print('attention heads :', config.num_attention_heads)
print('key/value heads :', config.num_key_value_heads)
print('vocab size      :', config.vocab_size)
print('max context     :', config.max_position_embeddings)

# attention layers of the first block (q_proj, k_proj, v_proj, o_proj = the layers LoRA will adapt)
print(model.model.layers[0].self_attn)

# test before fine-tuning
messages = [
    {'role': 'system', 'content': "You are a helpful and polite customer support assistant for an e-commerce store. Answer the customer's request clearly and accurately."},
    {'role': 'user', 'content': 'i want to cancel my order {{Order Number}}'},
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors='pt').to(model.device)

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=200, do_sample=False)

# keep only the new tokens (the answer), not the prompt
answer = tokenizer.decode(output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
print('\nBase model answer:\n', answer)
