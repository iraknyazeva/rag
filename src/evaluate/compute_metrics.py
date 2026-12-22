import re

import sacrebleu
from rouge_score import rouge_scorer

class RuTokenizer:
    def tokenize(self, text):
        return re.findall(r'\w+', text.lower())

def compute_metrics(predictions, references):
    # BLEU
    bleu = sacrebleu.corpus_bleu(predictions, [references]).score

    # ROUGE
    rouge_types = ['rouge1', 'rouge2', 'rougeL']

    scorer = rouge_scorer.RougeScorer(
        rouge_types,
        use_stemmer=False,
        tokenizer=RuTokenizer()
    )

    rouge_scores = {key: [] for key in rouge_types}

    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)

        for key in rouge_types:
            rouge_scores[key].append(scores[key].fmeasure)

        n = len(predictions)

    # усредняем и переводим в проценты
    return {
        'BLEU': round(bleu, 2),
        'ROUGE-1': round(sum(rouge_scores['rouge1']) / n * 100, 2),
        'ROUGE-2': round(sum(rouge_scores['rouge2']) / n * 100, 2),
        'ROUGE-L': round(sum(rouge_scores['rougeL']) / n * 100, 2),
    }
