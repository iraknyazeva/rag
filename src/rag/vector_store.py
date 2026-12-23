from langchain_qdrant import QdrantVectorStore

def load_vector_store(embedding, cfg):
  vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embedding,
    collection_name=cfg['vector_store']['collection_name'],
    path=cfg['vector_store']['path']
  )

  return vector_store

def vector_store(documents, embedding, cfg):
  vector_store = QdrantVectorStore.from_documents(
    documents=documents,
    embedding=embedding, 
    collection_name=cfg['vector_store']['collection_name'],
    path=cfg['vector_store']['path'],
    force_recreate=True
  )

  return vector_store