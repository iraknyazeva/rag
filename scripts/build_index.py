import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import click

from src.data.load_data import load_articles
from src.rag.chunking import prepare_documents, split_documents
from src.rag.embeddings import load_embeddings
from src.rag.vector_store import vector_store

@click.command()
@click.option('--config', required=True)
def main(config):
  with open('configs/data.yaml') as f:
    cfg = yaml.safe_load(f)

  with open(config) as f:
    rag_cfg = yaml.safe_load(f)

  articles = load_articles(cfg['articles_path'])

  documents = prepare_documents(articles)

  chunks = split_documents(
    documents, 
    rag_cfg['chunking']['chunk_size'], 
    rag_cfg['chunking']['overlap']
  )
  
  embeddings = load_embeddings(
    rag_cfg['embeddings']['device'],
    rag_cfg['embeddings']['model'],
    rag_cfg['embeddings']['normalize_embeddings'],
    rag_cfg['embeddings']['query_prompt']
  )

  store = vector_store(
    chunks,
    embeddings,
    rag_cfg
  )

  store.client.close()

if __name__ == '__main__':
  main()

