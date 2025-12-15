import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from typing import List, Dict
import chromadb


class ChromaIndexer:
    def __init__(self, persist_directory: str = "chroma_db"):
        # NEW Chroma client (post-migration API)
        self.client = chromadb.Client(
            settings=chromadb.Settings(
                persist_directory=persist_directory,
                anonymized_telemetry=False
            )
        )

        self.collection = self.client.get_or_create_collection(
            name="enterprise_docs"
        )

    def upsert(
        self,
        ids: List[str],
        metadatas: List[Dict],
        embeddings: List[List[float]],
        documents: List[str],
    ):
        self.collection.upsert(
            ids=ids,
            metadatas=metadatas,
            embeddings=embeddings,
            documents=documents,
        )

    def query(self, query_embedding, n_results: int = 5):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances", "ids"],
        )
