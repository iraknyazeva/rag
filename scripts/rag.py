import sys 
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from vllm import LLM, SamplingParams
import click

from src.data.load_data import load_test_data
from src.rag.embeddings import load_embeddings
from src.rag.vector_store import load_vector_store

def retriever_contexts(questions, retriever):
  contexts = []
  retrieved_ids = []

  for question in questions:

    documents = retriever.invoke(question)

    context = '\n\n'.join(document.page_content for document in documents)

    ids = [document.metadata['id'] for document in documents]

    contexts.append(context)
    retrieved_ids.append(ids)

  return contexts, retrieved_ids

def build_messages(contexts, questions, cfg):
  messages = []

  for question, context in zip(questions, contexts):
    message = [
      {
        'role' : 'system',
        'content' : cfg['system_prompt']
      },
      {
        'role' : 'user',
        'content': cfg['user_prompt'].format(
          context=context,
          question=question
        )
      }
    ]

    messages.append(message)

  return messages

@click.command()
@click.option('--config', required=True)
def main(config):
  with open('configs/data.yaml') as f:
    cfg = yaml.safe_load(f)

  with open('configs/baseline_llm.yaml') as f:
    llm_cfg = yaml.safe_load(f)
  
  with open(config) as f:
    rag_cfg = yaml.safe_load(f)

  test_df = load_test_data(
    cfg['questions_path'],
    cfg['ground_truth_path']
  )

  questions = test_df['question'].tolist()

  embedding = load_embeddings(
    rag_cfg['embeddings']['device'],
    rag_cfg['embeddings']['model'],
    rag_cfg['embeddings']['normalize_embeddings'],
    rag_cfg['embeddings']['query_prompt']
  )
  store = load_vector_store(embedding, rag_cfg)

  retriever = store.as_retriever(
    search_type=rag_cfg['retriever']['search_type'],
    search_kwargs={
        'k': rag_cfg['retriever']['top_k']
    }
  )

  contexts, retriever_ids = retriever_contexts(questions, retriever)

  store.client.close()

  llm = LLM(
    model=llm_cfg['model']['name'],
    dtype=llm_cfg['model']['dtype'],
    seed=cfg['seed']
  )

  sampling_params = SamplingParams(
    temperature=llm_cfg['generation']['temperature'],
    max_tokens=llm_cfg['generation']['max_tokens'],
    seed=cfg['seed']
  )

  messages_list = build_messages(contexts, questions, rag_cfg)

  outputs = llm.chat(
    messages_list,
    sampling_params 
  )

  predictions = [output.outputs[0].text.strip() for output in outputs]

  test_df['prediction'] = predictions
  test_df['context'] = contexts
  test_df['retrieved_ids'] = retriever_ids
    
  test_df.to_csv(rag_cfg['output_path'], index=False)


if __name__ == '__main__':
  main()





