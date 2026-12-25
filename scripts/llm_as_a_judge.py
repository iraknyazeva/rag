import os
import re
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import click
import pandas as pd
import yaml
from dotenv import load_dotenv
from groq import Groq

def parse_scores(response, metrics):
    scores = {}

    for key in metrics:
        match = re.search(
            rf'^{key}:\s*([1-5])\s*$',
            response,
            re.MULTILINE
        )
        scores[key] = int(match.group(1)) if match else None

    return scores

def evaluate_answer(client, cfg, question, reference, prediction, context=''):

    prompt = cfg['user_prompt'].format(
        question=question,
        reference=reference,
        prediction=prediction,
        context=context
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
@click.option('--config', required=True)
def main(input_path, config):
    with open(config) as f:
        cfg = yaml.safe_load(f)

    load_dotenv()
    client = Groq(api_key=os.getenv('GROQ_API_KEY'))

    # загрузка предсказаний
    df = pd.read_csv(input_path)

    results = []

    # оценка ответов
    for i, row in df.iterrows():
      if '{context}' in cfg['user_prompt']:
          response = evaluate_answer(
              client,
              cfg,
              row['question'],
              row['answer'],
              row['prediction'],
              row['context']
          )
      else:
          response = evaluate_answer(
              client,
              cfg,
              row['question'],
              row['answer'],
              row['prediction']
          )

      scores = parse_scores(response, cfg['metrics'])
      scores['judge_response'] = response
      results.append(scores)
      time.sleep(10)

    # объединение предсказаний и оценок
    scores_df = pd.DataFrame(results)
    df = pd.concat([df, scores_df], axis=1)
    df.to_csv(cfg['output_path'])

    # средние оценки
    print(scores_df.drop(columns='judge_response').mean().round(2))


if __name__ == '__main__':
    main()
