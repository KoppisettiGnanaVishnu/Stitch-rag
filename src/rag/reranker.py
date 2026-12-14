
import math


class Reranker:
    """
    Cross-encoder reranker.

    A bi-encoder (the embedding model) compares a query
    and a passage independently; a cross-encoder reads
    them together and is far better at deciding whether
    a passage actually answers the question. It is also
    slower, so it only reranks a small candidate pool
    returned by the first-stage retriever.

    The model is loaded lazily and failures are soft:
    if it cannot be loaded, the pipeline simply keeps
    the first-stage ordering.
    """

    def __init__(self, model_name, enabled=True):

        self.model_name = model_name
        self.enabled = enabled

        self._model = None
        self._failed = False

    def _load(self):

        if self._model is not None or self._failed:
            return

        try:

            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)

        except Exception:

            self._failed = True

    def rerank(self, query, results, top_n):

        if not results:
            return results

        if not self.enabled:

            return results[:top_n]

        self._load()

        if self._model is None:

            return results[:top_n]

        try:

            pairs = [(query, result["text"]) for result in results]

            raw_scores = self._model.predict(pairs)

            for result, raw in zip(results, raw_scores):

                # Squash the logit into 0..1 so the score
                # is a usable relevance probability.

                probability = 1.0 / (1.0 + math.exp(-float(raw)))

                result["rerank_score"] = probability

        except Exception:

            return results[:top_n]

        results.sort(
            key=lambda item: item.get("rerank_score", 0.0),
            reverse=True
        )

        return results[:top_n]
