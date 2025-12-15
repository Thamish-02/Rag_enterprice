"""
Ingest pipeline:
- walk folder of PDFs
- load pages
- chunk pages
- batch embed chunks
- upsert to chroma
"""

import argparse
from tqdm import tqdm
from pathlib import Path
from connectors.pdf_loader import load_folder
from preprocessing.chunker import doc_to_chunks
from embeddings.emb_client import embed_texts
from indexers.chroma_index import ChromaIndexer

BATCH_CHUNKS = 16

def ingest_folder(folder: str, chunk_size: int = 2000, overlap: int = 200):
    chroma = ChromaIndexer()
    ids, metadatas, docs, texts = [], [], [], []
    total = 0
    for page_doc in load_folder(folder):
        for chunk in doc_to_chunks(page_doc, chunk_size=chunk_size, overlap=overlap):
            ids.append(chunk["chunk_id"])
            metadatas.append({
                "source": chunk["source"],
                "doc_id": chunk["doc_id"],
                "page_no": chunk["page_no"],
                "chunk_id": chunk["chunk_id"]
            })
            docs.append(chunk["text"])
            total += 1
            if len(docs) >= BATCH_CHUNKS:
                embeddings = embed_texts(docs)
                chroma.upsert(ids=ids, metadatas=metadatas, embeddings=embeddings, documents=docs)
                ids, metadatas, docs = [], [], []
    # final batch
    if docs:
        embeddings = embed_texts(docs)
        chroma.upsert(ids=ids, metadatas=metadatas, embeddings=embeddings, documents=docs)
    print(f"Ingested ~{total} chunks into Chroma (persist dir: chroma_db/)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", "-f", required=True, help="Folder with PDFs")
    parser.add_argument("--chunk_size", type=int, default=2000)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()
    p = Path(args.folder)
    if not p.exists():
        raise SystemExit(f"Folder not found: {args.folder}")
    ingest_folder(args.folder, chunk_size=args.chunk_size, overlap=args.overlap)
