import sys
import time
import json
import torch
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, EarlyStoppingCallback
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# run with:  python train.py lora   or   python train.py qlora
mode = sys.argv[1]
output_dir = f'outputs/{mode}'

model_name = 'Qwen/Qwen2.5-1.5B-Instruct'

# data (made in split.ipynb)
dataset = load_dataset('json', data_files={
    'train': 'data/train.jsonl',
    'validation': 'data/validation.jsonl',
})
dataset = dataset.remove_columns(['category', 'intent'])   # keep only the conversations

# model
tokenizer = AutoTokenizer.from_pretrained(model_name)

if mode == 'qlora':
    # QLoRA: base model loaded in 4-bit
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',              # NF4 = 4-bit format made for neural network weights
        bnb_4bit_use_double_quant=True,         # also quantize the scaling constants (saves more memory)
        bnb_4bit_compute_dtype=torch.bfloat16,  # calculations are done in bf16
    )
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map='cuda')
    model = prepare_model_for_kbit_training(model)
else:
    # LoRA: base model loaded in bf16
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map='cuda')

model_memory = model.get_memory_footprint() / 1e9
print(f'model memory ({mode}): {model_memory:.2f} GB')

# LoRA adapters (same settings for LoRA and QLoRA, so the comparison is fair)
lora_config = LoraConfig(
    r=16,                 # rank: size of the small matrices
    lora_alpha=32,        # scaling of the LoRA update (usually 2 x r)
    lora_dropout=0.05,    # dropout on the LoRA layers, against overfitting
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],   # attention layers
    task_type='CAUSAL_LM',
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# training settings
training_args = SFTConfig(
    output_dir=output_dir,
    num_train_epochs=10,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,      # 8 x 2 = 16 conversations per update
    learning_rate=2e-4,
    lr_scheduler_type='cosine',
    warmup_steps=50,
    max_length=1024,
    bf16=True,
    logging_steps=20,                   # training loss every 20 steps
    eval_strategy='epoch',              # validation loss after each epoch
    save_strategy='epoch',
    save_total_limit=2,
    load_best_model_at_end=True,        # keep the epoch with the best validation loss
    metric_for_best_model='eval_loss',
    greater_is_better=False,
    report_to='none',
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset['train'],
    eval_dataset=dataset['validation'],
    processing_class=tokenizer,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],   # stop after 2 epochs without improvement
)

torch.cuda.reset_peak_memory_stats()
start = time.time()

trainer.train()

train_time = (time.time() - start) / 60

# save the LoRA adapters
trainer.save_model(f'{output_dir}/final_adapter')
tokenizer.save_pretrained(f'{output_dir}/final_adapter')

# memory, time and loss summary
stats = {
    'mode': mode,
    'model_memory_gb': round(model_memory, 2),
    'peak_gpu_memory_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
    'train_time_min': round(train_time, 1),
    'epochs_done': round(trainer.state.epoch, 2),
    'best_eval_loss': round(trainer.state.best_metric, 4),
    'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
}
with open(f'{output_dir}/stats.json', 'w') as f:
    json.dump(stats, f, indent=2)
print(stats)

# training and validation loss
history = pd.DataFrame(trainer.state.log_history)
history.to_csv(f'{output_dir}/loss_history.csv', index=False)

train_loss = history.dropna(subset=['loss'])
val_loss = history.dropna(subset=['eval_loss'])

plt.plot(train_loss['epoch'], train_loss['loss'], label='training loss')
plt.plot(val_loss['epoch'], val_loss['eval_loss'], marker='o', label='validation loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.title(mode)
plt.legend()
plt.savefig(f'{output_dir}/loss_curve.png')
