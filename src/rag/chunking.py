from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def prepare_documents(articles):
  documents = []

  for article in articles.to_dict('records'):
    document = Document(
      page_content=article['text'],
      metadata = {
        'title' : articles['title'], 
        'id' : articles['id']
      }
    )

    documents.append(document)

  return documents


def split_documents(documents, chunk_size, chunk_overlap):
  splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size, 
    chunk_overlap=chunk_overlap,
    add_start_index=True
  )

  chunks = splitter.split_documents(documents)

  return chunks
