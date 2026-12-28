from src.embeddings.embedding_generator import EmbeddingGenerator
from src.retrieval.vector_store import ChromaVectorStore


class RetrievalEngine:
    """Create query embeddings and retrieve the most relevant document chunks."""

    def __init__(
        self,
        persist_directory: str = "data/vector_db",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.embedder = EmbeddingGenerator(model_name=model_name)
        self.vector_store = ChromaVectorStore(persist_directory=persist_directory)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        query_embedding = self.embedder.encode_query(query)
        return self.vector_store.search(query_embedding, top_k=top_k)
