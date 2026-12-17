import time
import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

model_name = 'Qwen/Qwen2.5-1.5B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_name)

# the same 100 test conversations for the 3 models (never seen during training)
test = load_dataset('json', data_files='data/test.jsonl')['train']
test = test.shuffle(seed=42).select(range(100))


def load_model(mode):
    if mode == 'qlora':
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map='cuda')
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map='cuda')

    # add the trained adapters (the base model has none)
    if mode != 'base':
        model = PeftModel.from_pretrained(model, f'outputs/{mode}/final_adapter')

    model.eval()
    return model


for mode in ['base', 'lora', 'qlora']:
    model = load_model(mode)
    rows = []
    start = time.time()

    for example in test:
        messages = example['messages'][:2]              # system + user
        expected = example['messages'][2]['content']    # real answer

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors='pt').to(model.device)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=300, do_sample=False)

        generated = tokenizer.decode(output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

        rows.append({
            'intent': example['intent'],
            'question': messages[1]['content'],
            'expected': expected,
            'generated': generated,
        })

    seconds = (time.time() - start) / len(test)
    print(f'{mode}: {seconds:.2f} s per answer')

    pd.DataFrame(rows).to_csv(f'outputs/predictions_{mode}.csv', index=False)

    # free the GPU before the next model
    del model
    torch.cuda.empty_cache()
