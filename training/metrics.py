import pandas as pd
import sacrebleu
from rouge_score import rouge_scorer
from bert_score import score as bert_score

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

results = []

for mode in ['base', 'lora', 'qlora']:
    df = pd.read_csv(f'outputs/predictions_{mode}.csv')
    preds = df['generated'].fillna('').tolist()
    refs = df['expected'].tolist()

    # BLEU: common word sequences (n-grams) between answer and reference, 0-100
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score

    # ROUGE: overlap of words (rouge1), word pairs (rouge2), longest common sequence (rougeL), 0-1
    rouge = [scorer.score(ref, pred) for ref, pred in zip(refs, preds)]

    # BERTScore: similarity of meaning, using a BERT model, 0-1
    _, _, f1 = bert_score(preds, refs, lang='en')

    results.append({
        'model': mode,
        'bleu': round(bleu, 2),
        'rouge1': round(sum(s['rouge1'].fmeasure for s in rouge) / len(rouge), 4),
        'rouge2': round(sum(s['rouge2'].fmeasure for s in rouge) / len(rouge), 4),
        'rougeL': round(sum(s['rougeL'].fmeasure for s in rouge) / len(rouge), 4),
        'bertscore_f1': round(f1.mean().item(), 4),
    })

results = pd.DataFrame(results)
results.to_csv('outputs/metrics.csv', index=False)
print(results)
