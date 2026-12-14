
from sentence_transformers import SentenceTransformer


FALLBACK_MODEL = "all-MiniLM-L6-v2"


class EmbeddingModel:
    """
    Sentence embedding model wrapper.

    Encodes documents in one batched call (much faster
    than a per-chunk loop) and queries one at a time.

    bge models expect a short instruction prefix on
    queries (not documents); the wrapper applies it
    automatically. If the configured model cannot be
    loaded (e.g. offline on first run), it falls back
    to MiniLM so the app still works.
    """

    def __init__(self, model_name=FALLBACK_MODEL):

        try:
            self.model = SentenceTransformer(model_name)
            self.model_name = model_name
        except Exception:
            if model_name == FALLBACK_MODEL:
                raise
            self.model = SentenceTransformer(FALLBACK_MODEL)
            self.model_name = FALLBACK_MODEL

        self._is_bge = "bge" in self.model_name.lower()

    def create_embeddings(self, chunks):
        """
        Encode every chunk's text in a single batched
        call. Returns a list of per-chunk embeddings.
        """

        if not chunks:
            return []

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False
        )

        return list(embeddings)

    def create_query_embedding(self, query):

        if self._is_bge:
            query = (
                "Represent this sentence for searching "
                "relevant passages: " + query
            )

        query_embedding = self.model.encode(query)

        return query_embedding
