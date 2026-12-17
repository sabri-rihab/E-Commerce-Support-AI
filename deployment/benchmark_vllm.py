import time
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

# vLLM speed on the same 100 test questions used in test_model.py (Hugging Face generate)
url = 'http://localhost:8001/v1/chat/completions'
api_key = 'support-key-123'

system_prompt = "You are a helpful and polite customer support assistant for an e-commerce store. Answer the customer's request clearly and accurately."

questions = pd.read_csv('results/predictions_lora.csv')['question'].tolist()


def ask(question):
    response = requests.post(
        url,
        headers={'Authorization': f'Bearer {api_key}'},
        json={
            'model': 'support-bot',
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': question},
            ],
            'max_tokens': 300,
            'temperature': 0,
        },
    )
    return response.json()['usage']['completion_tokens']


# 1. one question at a time (like test_model.py)
start = time.time()
tokens = [ask(q) for q in questions]
one_by_one = time.time() - start

# 2. 16 questions at the same time (vLLM continuous batching)
start = time.time()
with ThreadPoolExecutor(max_workers=16) as pool:
    tokens = list(pool.map(ask, questions))
parallel = time.time() - start

print(f'{len(questions)} questions, {sum(tokens)} tokens generated')
print(f'one by one : {one_by_one:.1f} s  ({one_by_one / len(questions):.2f} s per answer)')
print(f'16 parallel: {parallel:.1f} s  ({sum(tokens) / parallel:.0f} tokens/s)')
