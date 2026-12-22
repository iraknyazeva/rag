import os
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import click
import pandas as pd
import yaml
from dotenv import load_dotenv
from groq import Groq

def parse_scores(response):
    scores = {}

    for key in ['Correctness', 'Completeness', 'Relevance', 'Conciseness', 'Overall']:
        match = re.search(rf'{key}:\s*(\d)', response)
        scores[key] = int(match.group(1)) if match else None

    return scores


def evaluate_answer(client, cfg, question, reference, prediction):

    prompt = cfg['user_prompt'].format(
        question=question,
        reference=reference,
        prediction=prediction
    )

    response = client.chat.completions.create(
        model=cfg['model'],
        messages=[
            {'role': 'system', 'content': cfg['system_prompt']},
            {'role': 'user', 'content': prompt}
        ],
        temperature=cfg['temperature'],
        max_completion_tokens=cfg['max_tokens']
    )

    return response.choices[0].message.content


@click.command()
@click.option('--input-path', required=True)
def main(input_path):

    with open('configs/llm_as_a_judge.yaml', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    load_dotenv()
    client = Groq(api_key=os.getenv('GROQ_API_KEY'))

    # загрузка предсказаний
    df = pd.read_csv(input_path)

    results = []

    # оценка ответов
    for i, row in df.iterrows():
        response = evaluate_answer(
            client,
            cfg,
            row['question'],
            row['answer'],
            row['prediction']
        )

        scores = parse_scores(response)
        scores['judge_response'] = response
        results.append(scores)

    # объединение предсказаний и оценок
    scores_df = pd.DataFrame(results)
    df = pd.concat([df, scores_df], axis=1)
    df.to_csv('baseline_judge.csv', index=False)

    # средние оценки
    print(scores_df.drop(columns='judge_response').mean().round(2))


if __name__ == '__main__':
    main()
