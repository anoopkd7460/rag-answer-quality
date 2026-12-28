
import hashlib
import tiktoken


class TextChunker:
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100
    ):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.encoder = tiktoken.get_encoding("cl100k_base")

    def chunk_document(self, document: dict) -> list[dict]:
        """Split a document into overlapping token chunks."""

        text = document["text"]
        tokens = self.encoder.encode(text)

        chunks = []

        step = self.chunk_size - self.chunk_overlap

        for start in range(0, len(tokens), step):
            end = min(start + self.chunk_size, len(tokens))

            chunk_tokens = tokens[start:end]

            if not chunk_tokens:
                continue

            chunk_text = self.encoder.decode(chunk_tokens).strip()

            if not chunk_text:
                continue

            chunk_index = len(chunks) + 1

            unique_input = (
                f"{document['source_path']}|"
                f"{document['page_number']}|"
                f"{chunk_index}|{chunk_text}"
            )

            chunk_id = hashlib.sha256(
                unique_input.encode("utf-8")
            ).hexdigest()[:16]

            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "source": document["source"],
                "source_path": document["source_path"],
                "page_number": document["page_number"],
                "category": document["category"],
                "file_type": document["file_type"],
                "chunk_index": chunk_index,
                "token_count": len(chunk_tokens)
            })

            if end == len(tokens):
                break

        return chunks

    def chunk_documents(self, documents: list[dict]) -> list[dict]:
        """Chunk multiple document records."""

        all_chunks = []

        for document in documents:
            all_chunks.extend(self.chunk_document(document))

        return all_chunks
