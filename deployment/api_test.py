import time
import requests

# the vLLM server (reached through the SSH tunnel, see summary.md)
url = 'http://localhost:8001/v1/chat/completions'
api_key = 'support-key-123'   # same value as --api-key in the vllm serve command

system_prompt = "You are a helpful and polite customer support assistant for an e-commerce store. Answer the customer's request clearly and accurately."

questions = [
    'i want to cancel my order {{Order Number}}',
    'how can i get a refund?',
    'my package has not arrived yet',
]

for question in questions:
    start = time.time()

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

    answer = response.json()['choices'][0]['message']['content']
    print('QUESTION:', question)
    print('ANSWER  :', answer)
    print(f'time    : {time.time() - start:.2f} s')
    print('-' * 80)
