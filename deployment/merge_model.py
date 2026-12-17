import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# run with:  python merge_model.py lora   or   python merge_model.py qlora  (the model you chose)
mode = sys.argv[1]

model_name = 'Qwen/Qwen2.5-1.5B-Instruct'

# base model in bf16 + the chosen adapters
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, f'outputs/{mode}/final_adapter')

# merge the adapters into the base weights -> one normal model that vLLM can serve
model = model.merge_and_unload()

model.save_pretrained('final_model')
tokenizer.save_pretrained('final_model')
print('Saved final_model/')
