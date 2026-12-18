from sentence_transformers import util

from job_rag_backend.services.embedding import EmbeddingService


class SemanticSearchService:
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

    def search(
        self, query: str, documents: list[str], top_k: int = 3
    ) -> list[dict[str, str | float]]:
        if not documents:
            return []

        if top_k < 1:
            raise ValueError("top_k must be greater than 0")

        query_vector = self.embedding_service.embed(query)

        document_vectors = self.embedding_service.embed_many(documents)

        similarities = util.cos_sim(query_vector, document_vectors)[0]

        results = []

        for index, document in enumerate(documents):
            results.append({"text": document, "score": similarities[index].item()})

        results.sort(key=lambda result: result["score"], reverse=True)

        return results[:top_k]
