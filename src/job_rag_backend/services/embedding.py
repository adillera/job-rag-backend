from sentence_transformers import SentenceTransformer, util


class EmbeddingService:
    def __init__(self):
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def embed(self, text: str) -> list[float]:
        vector = self.model.encode(text, normalize_embeddings=True)

        return vector.tolist()

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)

        return vectors.tolist()


service = EmbeddingService()

sentence = "I am currently boxing for health."

vector = service.embed(sentence)

print(len(vector))
print(vector[:5])
