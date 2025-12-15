# Week1 — Advanced Multi-Source RAG (ingest prototype)

## Setup
1. Create and activate venv:
   python -m venv .venv
   source .venv/bin/activate   # windows: .venv\Scripts\activate

2. Install:
   pip install -r requirements.txt

3. (Optional) If you want OpenAI embeddings:
   export OPENAI_API_KEY="sk-..."

## Run ingest
- Put PDFs in samples/pdfs/
- Run:
  python src/ingest.py --folder samples/pdfs/

This will create local chroma DB under ./chroma_db/

## Quick test query (python REPL)
from indexers.chroma_index import ChromaIndexer
from embeddings.emb_client import embed_texts
c = ChromaIndexer()
q = "what is the refund policy?"
emb = embed_texts([q])[0]
res = c.query(emb, n_results=5)
print(res)
