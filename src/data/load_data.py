import json
import pandas as pd

def load_articles(path):
  with open(path) as f:
    articles = pd.DataFrame(json.load(path))

    return articles

def load_test_data(questions_path, ground_truth_path):
    with open(questions_path) as f:
        questions = pd.DataFrame(json.load(f))

    with open(ground_truth_path) as f:
        ground_truth = pd.DataFrame(json.load(f))

    # объединение вопросов и эталонных ответов
    test_df = questions.merge(
        ground_truth,
        on='id',
        how='inner',
        validate='one_to_one'
    )

    return test_df