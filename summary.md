# Summary

Customer-support chatbot: **Qwen2.5-1.5B-Instruct** fine-tuned with **LoRA** and **QLoRA** on the Bitext dataset, served with **vLLM**.
Visual overview with charts: open `report.html`.

## Project structure

```
E-Commerce Support AI/
├── data/                 Bitext CSV (+ conversations / train / validation / test .jsonl, created by the notebooks)
├── notebook/
│   ├── eda.ipynb             explore the data, inconsistencies                       (PC)
│   ├── cleaning.ipynb        cleaning, tokenizer, conversations, chat template        (PC)
│   ├── split.ipynb           train / validation / test                                (PC)
│   └── results.ipynb         comparison, hallucination check, human evaluation        (PC)
├── training/
│   ├── requirements.txt      libraries for the GPU machine
│   ├── load_model.py         load + analyse Qwen                                      (GPU)
│   ├── train.py              LoRA or QLoRA fine-tuning                                (GPU)
│   ├── test_model.py         answers of base / LoRA / QLoRA on 100 test questions     (GPU)
│   └── metrics.py            BLEU, ROUGE, BERTScore                                   (GPU)
├── deployment/
│   ├── merge_model.py        merge the adapters into the model                        (GPU)
│   ├── api_test.py           call the vLLM API                                        (PC)
│   ├── benchmark_vllm.py     vLLM speed on the 100 test questions                     (PC)
│   └── chat.html             chat interface for the API                               (PC, browser)
├── results/              downloaded from the GPU machine: adapters, losses, predictions, metrics, human_eval.csv
├── report.html           visual overview of the project
└── requirements.txt      libraries for the PC
```

---

## Step 1: Data (`notebook/`)

| File | What it does |
|---|---|
| `eda.ipynb` | Load with pandas and **Hugging Face Datasets**. Categories and intents (charts). Lengths of questions and answers. Checks: duplicates (0), missing (0), empty (0), repeated questions (2,501), questions with 2+ intents (0), intent → 1 category (yes), placeholders (11 broken). |
| `cleaning.ipynb` | `clean_text()`: lowercase, strip, remove HTML, URLs, special characters, normalize spaces. Qwen tokenizer analysis (vocab 151,665, special tokens). `tokenize_text()` → token columns. `build_conversation()` → System / User / Assistant. `apply_chat_template()`. Tokens per conversation: median 154, max 529. Saves `data/conversations.jsonl`. |
| `split.ipynb` | 80 / 10 / 10, stratified by intent. A repeated question always stays in one split (no leakage, checked). |

The conversations use the **original text** (not the cleaned lowercase text), so the model learns well-written answers.

## Step 2: Model (`training/load_model.py`)

Decoder-only Transformer. 1.54 B parameters, 28 layers, hidden 1536, FFN 8960, 12 query heads / 2 key-value heads (Grouped Query Attention), vocab 151,936, context 32,768. bf16 = 3.09 GB.
Attention layers: `q_proj` 1536→1536, `k_proj` 1536→256, `v_proj` 1536→256, `o_proj` 1536→1536.

## Step 3: LoRA (`training/train.py lora`)

- Original weights frozen; next to `q_proj, k_proj, v_proj, o_proj`, two small matrices `B·A` are trained.
- `r=16`, `lora_alpha=32`, `lora_dropout=0.05` → 4,358,144 trainable weights (0.28 %).
- `SFTTrainer` (TRL): 10 epochs max, batch 8×2, lr 2e-4 cosine, `max_length=1024`, bf16, validation after each epoch.
- `EarlyStoppingCallback(patience=2)` + `load_best_model_at_end`: stopped after epoch 8, kept epoch 6.
- Saves `outputs/lora/`: `final_adapter/`, `stats.json`, `loss_history.csv`, `loss_curve.png`.

## Step 4: QLoRA (`training/train.py qlora`)

| Precision | Bytes / weight | Qwen 1.5B |
|---|---|---|
| FP32 | 4 | ~6.2 GB |
| FP16 / BF16 | 2 | ~3.1 GB (BF16: same range as FP32, stable for training) |
| INT4 / NF4 | 0.5 | 1.59 GB measured |

- `BitsAndBytesConfig`: `load_in_4bit`, `nf4` (4-bit levels shaped like a normal distribution), `double_quant` (the scaling constants are quantized too), compute in bf16.
- `prepare_model_for_kbit_training`, then the **same** LoRA settings → fair comparison.

## Step 4: Evaluation

- `test_model.py`: same 100 test questions for base, LoRA, QLoRA.
- `metrics.py`: BLEU, ROUGE-1/2/L, BERTScore.
- `results.ipynb`: tables, loss curves, automatic hallucination check (invented phone / URL / email / price that is not in the question), human evaluation sheet `results/human_eval.csv` (pertinence, exactitude, cohérence, qualité 1–5, hallucination 0/1).

### Results

| | Base | LoRA | QLoRA |
|---|---|---|---|
| BLEU | 6.66 | **30.90** | 30.61 |
| ROUGE-1 | 0.391 | 0.595 | **0.598** |
| ROUGE-2 | 0.114 | 0.315 | **0.320** |
| ROUGE-L | 0.221 | **0.424** | 0.422 |
| BERTScore F1 | 0.873 | 0.921 | **0.921** |
| Best validation loss | – | **0.5182** | 0.5223 |
| Model memory | 3.09 GB | 3.09 GB | **1.59 GB** |
| Peak GPU memory (training) | – | 4.21 GB | **3.55 GB** |
| Training time (8 epochs) | – | **76 min** | 99 min |
| Seconds per answer (generate) | 1.87 | 3.94 | 5.16 |
| Answers with invented details | 1 | **0** | **0** |

### Final model: LoRA
Best validation loss, same automatic metrics as QLoRA, faster to train and to run, no invented details. QLoRA only if GPU memory is the limit.

## Step 5: vLLM (`deployment/`)

- `merge_model.py lora`: merges the adapters into the weights → `final_model/` (one normal model for vLLM).
- `vllm serve`: OpenAI-compatible API (`POST /v1/chat/completions`), PagedAttention + continuous batching.

| `vllm serve` option | Meaning |
|---|---|
| `--served-model-name support-bot` | name used in the requests |
| `--port 8000` | API port on the GPU machine |
| `--api-key support-key-123` | requests without the key get 401 |
| `--max-model-len 2048` | max tokens (prompt + answer) |
| `--gpu-memory-utilization 0.8` | share of GPU memory for vLLM |
| `--allowed-origins '["http://localhost:5500"]'` | lets `chat.html` call the API from the browser |

- `api_test.py`: 3 questions → answers + time.
- `benchmark_vllm.py`: 100 test questions. `generate()` 394 s → vLLM 68 s one by one → **4.6 s** with 16 in parallel (2,676 tokens/s).
- `chat.html`: chat interface (keeps the conversation, highlights placeholders, shows time and tokens).

---

# How to run it

## On the PC
```
venv\Scripts\python.exe -m pip install -r requirements.txt
```
Run `notebook/eda.ipynb`, `cleaning.ipynb`, `split.ipynb` (creates `data/*.jsonl`).

## On the GPU machine (Vast.ai)
1. Rent a GPU (template **PyTorch (Vast)**, 1x RTX 4090/5090, disk ≥ 40 GB). Add your SSH key (`ssh-keygen -t ed25519`, paste `~/.ssh/id_ed25519.pub` in Vast.ai → Keys).
2. Send the files (PowerShell, project folder; `PORT` / `IP` from the instance card):
   ```
   ssh -p PORT root@IP "mkdir -p /workspace/data"
   scp -P PORT training/requirements.txt training/load_model.py training/train.py training/test_model.py training/metrics.py deployment/merge_model.py root@IP:/workspace/
   scp -P PORT data/train.jsonl data/validation.jsonl data/test.jsonl root@IP:/workspace/data/
   ```
3. Train and evaluate (on the machine, inside `tmux`):
   ```
   cd /workspace
   pip install -r requirements.txt
   python load_model.py
   python train.py lora && python train.py qlora && python test_model.py && python metrics.py
   ```
   (LoRA ~76 min, QLoRA ~99 min, test + metrics ~20 min on an RTX 5090.)
4. Download (PC): `scp -P PORT -r root@IP:/workspace/outputs results`

## Deploy with vLLM
On the machine (vLLM in its own environment so it does not change the training libraries):
```
uv venv /venv/vllm --python 3.12 && uv pip install --python /venv/vllm/bin/python vllm
python merge_model.py lora
/venv/vllm/bin/vllm serve final_model --served-model-name support-bot --port 8000 --api-key support-key-123 --max-model-len 2048 --gpu-memory-utilization 0.8 --allowed-origins '["http://localhost:5500"]'
```
On the PC:
```
ssh -p PORT root@IP -N -L 8001:localhost:8000                          # window 1: tunnel (PC 8001 -> server 8000)
venv\Scripts\python.exe deployment\api_test.py                          # window 2: API test
venv\Scripts\python.exe -m http.server 5500 --directory deployment      # window 2: chat interface
```
Then open **http://localhost:5500/chat.html**.
(Port 8001 on the PC because 8000 is used by another program on this PC.)

## At the end
Vast.ai → Instances → **Destroy** (after downloading `results/`).
