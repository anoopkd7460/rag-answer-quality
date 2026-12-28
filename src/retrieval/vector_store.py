import chromadb
from pathlib import Path


class ChromaVectorStore:
    """Persistent ChromaDB storage for document chunks and embeddings."""

    def __init__(
        self,
        persist_directory: str = "data/vector_db",
        collection_name: str = "rag_document_chunks",
    ):
        self.persist_directory = str(Path(persist_directory))
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _clean_metadata(metadata: dict) -> dict:
        cleaned = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                cleaned[str(key)] = value
            else:
                cleaned[str(key)] = str(value)
        return cleaned

    def add_chunks(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict],
        embeddings,
    ) -> int:
        if not ids:
            raise ValueError("No chunk IDs supplied.")
        if not (len(ids) == len(documents) == len(metadatas) == len(embeddings)):
            raise ValueError("IDs, documents, metadata and embeddings must have equal lengths.")

        if any(not text or not text.strip() for text in documents):
            raise ValueError("Document chunks cannot contain empty text.")

        cleaned_metadata = [self._clean_metadata(item) for item in metadatas]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=cleaned_metadata,
            embeddings=embeddings.tolist(),
        )
        return len(ids)

    def search(self, query_embedding, top_k: int = 5) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        total = self.collection.count()
        if total == 0:
            return []

        result = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )

        matches = []
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "text": document,
                    "metadata": metadata or {},
                    "distance": float(distance),
                    "similarity": float(1.0 - distance),
                }
            )

        return matches

    def count(self) -> int:
        return self.collection.count()
