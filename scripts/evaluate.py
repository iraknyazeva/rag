import json
import sys
from pathlib import Path

import click
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate.compute_metrics import compute_metrics

@click.command()
@click.option(
    '--input-path',
    required=True,
    help='путь к предсказаниям csv'
)
def main(input_path):
    # загрузка предсказаний
    df = pd.read_csv(input_path)

    predictions = df['prediction'].tolist()
    references = df['answer'].tolist()

    # вычисление метрик
    metrics = compute_metrics(
        predictions,
        references
    )

    for name, value in metrics.items():
        print(f'{name}: {value}')

if __name__ == '__main__':
    main()
