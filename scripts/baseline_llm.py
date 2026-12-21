import sys
from pathlib import Path

import yaml
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.load_data import load_test_data
from src.utils.seed import set_seed

def build_messages(questions, system_prompt):
    conversations = []

    for question in questions:
        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': question}
        ]

        conversations.append(messages)

    return conversations

def main():
    with open('configs/baseline_llm.yaml') as f:
        cfg = yaml.safe_load(f)

    with open('configs/data.yaml') as f:
        data_cfg = yaml.safe_load(f)

    seed = data_cfg['seed']
    set_seed(seed)

    # загрузка данных
    test_df = load_test_data(
        data_cfg['questions_path'],
        data_cfg['ground_truth_path']
    )

    # загрузка модели
    llm = LLM(
        model=cfg['model']['name'],
        dtype=cfg['model']['dtype'],
        seed=seed
    )

    # формируем промпты
    messages_list = build_messages(
        test_df['question'].tolist(),
        cfg['system_prompt']
    )

    # параметры генерации
    sampling_params = SamplingParams(
        temperature=cfg['generation']['temperature'],
        max_tokens=cfg['generation']['max_tokens'],
        seed=seed
    )

    # генерация ответов
    outputs = llm.chat(
        messages_list,
        sampling_params
    )

    predictions = [output.outputs[0].text.strip() for output in outputs]
    test_df['prediction'] = predictions
    
    test_df.to_csv(cfg['output_path'], index=False)


if __name__ == '__main__':
    main()
