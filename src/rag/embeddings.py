from langchain_huggingface import HuggingFaceEmbeddings

def load_embeddings(device, model_name, normalize_embeddings, query_prompt):
  
  embeddings = HuggingFaceEmbeddings(
    model_name = model_name,
    model_kwargs = {
      'device': device
    },
    encode_kwargs = {
      'normalize_embeddings': normalize_embeddings
    },
    query_encode_kwargs = {
      'normalize_embeddings': normalize_embeddings,
      'query_prompt': query_prompt
    }
  )

  return embeddings