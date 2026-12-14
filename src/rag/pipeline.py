
from pathlib import Path
import re

from rag.config import RAGConfig
from rag.document_loader import load_document_with_metadata
from rag.chunker import create_chunks
from rag.embeddings import EmbeddingModel
from rag.index_store import IndexStore, fingerprint_source
from rag.retriever import Retriever
from rag.reranker import Reranker
from rag.generator import Generator
from rag.evaluator import AnswerEvaluator


# Words that usually mean the question depends on the
# previous turn and needs to be rewritten into a
# standalone query before retrieval.

FOLLOWUP_CUES = {
    "it", "its", "this", "that", "these", "those",
    "they", "them", "their", "he", "she", "him",
    "her", "his", "what about", "how about",
    "and the", "same", "previous", "above",
    "earlier", "second", "third", "also",
}


# Patterns used to detect multi-part questions and pull
# out the anchors (years, months, quoted names, compared
# items) that each part needs.

MONTH_YEAR_PATTERN = re.compile(
    r"\b(?:January|February|March|April|May|June|July|"
    r"August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    r"\.?\s+\d{4}\b",
    re.IGNORECASE
)

YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")

QUOTED_PATTERN = re.compile(r'"([^"]{2,60})"')

COMPARISON_PATTERN = re.compile(
    r"\b(?:vs\.?|versus|compared\s+(?:to|with)|"
    r"difference\s+between|compare)\b",
    re.IGNORECASE
)


# Phrasings that mean "the document does not answer this".
# Models rarely use the exact canonical sentence, so these
# are normalised to one consistent refusal before the
# answer leaves the pipeline.

REFUSAL_PATTERNS = (
    r"\bno\s+(?:\w+\s+){0,4}"
    r"(?:mention|information|data|detail|figure|"
    r"amount|record|reference)\b",
    r"\bnot\s+(?:mentioned|provided|specified|available|"
    r"stated|found|included|listed)\b",
    r"\bdoes\s+not\s+(?:contain|provide|mention|specify|"
    r"include|state)\b",
    r"\bunavailable\b",
    r"\bcannot\s+(?:find|determine|locate)\b",
)


class RAGPipeline:

    def __init__(self, file_path, source_name=None, config=None):

        self.config = config or RAGConfig()

        # Step 1: Support single and multiple documents
        if isinstance(file_path, (str, Path)):
            self.file_paths = [file_path]
        else:
            self.file_paths = list(file_path)

        # Step 2: Validate document paths
        if not self.file_paths:
            raise ValueError(
                "Please provide at least one document."
            )

        for path in self.file_paths:
            if not Path(path).is_file():
                raise FileNotFoundError(
                    f"Document not found: {path}"
                )

        # Step 3: Normalize source names
        if source_name is None:
            source_names = [None] * len(self.file_paths)

        elif isinstance(source_name, str):
            source_names = [source_name]

        else:
            source_names = list(source_name)

        if len(source_names) != len(self.file_paths):
            raise ValueError(
                "The number of source names must match "
                "the number of files."
            )

        self.file_path = (
            self.file_paths[0]
            if len(self.file_paths) == 1
            else self.file_paths
        )

        # Step 4: Persistent index store + embedding model.
        # The model is created unconditionally: even a
        # fully cache-hit pipeline still needs it to embed
        # queries at answer time.

        self.index_store = IndexStore(
            self.config.index_dir
        )

        self.embedding_model = EmbeddingModel(
            self.config.embedding_model
        )

        # The embedding model is part of the cache identity:
        # switching models must not reuse vectors computed
        # by a different (possibly incompatible) model.

        self._index_extra = (
            f"chunker-v2:"
            f"{self.config.chunk_size}:"
            f"{self.config.chunk_overlap}:"
            f"{self.embedding_model.model_name}"
        ).encode("utf-8")

        # Step 5: Load, chunk and embed each document —
        # from the persistent index when this exact
        # document (name + bytes + chunk + model settings)
        # was indexed before, skipping loading and encoding.

        self.documents = []
        self.chunks = []
        chunk_embeddings = []

        self.fingerprints = []

        self.cache_hits = []

        for path, name in zip(self.file_paths, source_names):

            resolved_name = name or Path(path).name

            entry_hash = fingerprint_source(
                resolved_name,
                Path(path).read_bytes(),
                extra=self._index_extra
            )

            self.fingerprints.append(entry_hash)

            cached_entry = self.index_store.get(entry_hash)

            if cached_entry is not None:

                file_chunks, file_embeddings = cached_entry

                self.cache_hits.append(resolved_name)

            else:

                loaded_documents = load_document_with_metadata(path)

                # Preserve original filenames
                if name:
                    for document in loaded_documents:
                        document["source"] = name

                self.documents.extend(loaded_documents)

                file_chunks = create_chunks(
                    loaded_documents,
                    chunk_size=self.config.chunk_size,
                    chunk_overlap=self.config.chunk_overlap
                )

                if not file_chunks:
                    continue

                file_embeddings = (
                    self.embedding_model.create_embeddings(
                        file_chunks
                    )
                )

                # Persist for future instant re-use

                self.index_store.put(
                    entry_hash,
                    file_chunks,
                    file_embeddings
                )

            self.chunks.extend(file_chunks)
            chunk_embeddings.extend(file_embeddings)

        if not self.chunks:
            raise ValueError(
                "No readable text was found in the documents."
            )

        # Refresh recency for documents just indexed and
        # evict the oldest entries beyond the store cap.

        self.index_store.prune(set(self.fingerprints))

        self.chunk_embeddings = chunk_embeddings

        # Step 6: Initialize retriever
        self.retriever = Retriever(
            self.chunks,
            self.chunk_embeddings
        )

        # Step 7: Cross-encoder reranker (lazy-loaded)
        self.reranker = Reranker(
            model_name=self.config.rerank_model,
            enabled=self.config.rerank_enabled
        )

        # Step 8: Initialize answer generator. The provider
        # decides where answers come from: Ollama locally or
        # Gemini in a deployed app. Retrieval is unaffected.
        provider = self.config.llm_provider

        model = self.config.generator_model or (
            self.config.gemini_model
            if provider == "gemini"
            else self.config.ollama_model
        )

        api_url = (
            self.config.gemini_api_base if provider == "gemini" else self.config.ollama_url
        )

        self.generator = Generator(
            model=model,
            api_url=api_url,
            temperature=self.config.temperature,
            timeout=self.config.request_timeout,
            provider=provider,
            api_key=self.config.gemini_api_key,
            api_base=self.config.gemini_api_base,
            max_output_tokens=self.config.max_output_tokens,
        )

        # Step 9: Initialize answer evaluator
        self.evaluator = AnswerEvaluator()

    # ==========================================
    # RETRIEVAL: candidates -> rerank -> gate
    # ==========================================

    def _candidates(self, query, mode="normal"):

        query_embedding = (
            self.embedding_model.create_query_embedding(query)
        )

        if mode == "mmr":

            return self.retriever.search_mmr(
                query_embedding,
                top_k=self.config.candidate_k,
                candidate_k=self.config.candidate_k,
                lambda_param=self.config.lambda_param
            )

        if self.config.hybrid_enabled:

            return self.retriever.search_hybrid(
                query,
                query_embedding,
                top_k=self.config.top_k,
                candidate_k=self.config.candidate_k
            )

        return self.retriever.search(
            query_embedding,
            top_k=self.config.candidate_k
        )

    def _finalize(self, query, candidates, top_n=None):
        """
        Rerank the candidate pool, keep the best few,
        and drop passages whose signals are too weak.
        """

        if not candidates:
            return []

        if top_n is None:
            top_n = self.config.top_k

        if self.reranker.enabled:

            results = self.reranker.rerank(
                query,
                candidates,
                top_n=max(top_n, self.config.candidate_k)
            )

        else:

            results = list(candidates)

        kept = [
            result for result in results
            if self._is_relevant(result)
        ]

        return kept[:top_n]

    # ------------------------------------------
    # Multi-part questions
    # ------------------------------------------

    @staticmethod
    def _short_side(text):
        """
        Reduce a comparison side to its identifying phrase
        (a month/year, or the last few words) so coverage
        checks look for "June 2024", not the whole clause.
        """

        cleaned = re.sub(
            r"^(?:compare|what\s+is|what\s+are|the)\s+",
            "",
            text.strip(" ,.;:?"),
            flags=re.IGNORECASE
        )

        months = MONTH_YEAR_PATTERN.findall(cleaned)

        if months:
            return months[-1]

        return " ".join(cleaned.split()[-4:])

    def comparison_sides(self, query):
        """
        Return the two things being compared, or [].
        """

        match = re.search(
            r"\b(?:vs\.?|versus)\b",
            query,
            re.IGNORECASE
        )

        if match:

            left = query[:match.start()]
            right = query[match.end():]

            return [
                side for side in (
                    self._short_side(left),
                    self._short_side(right)
                ) if side
            ]

        match = re.search(
            r"\b(?:compared\s+(?:to|with)|difference\s+between)\b",
            query,
            re.IGNORECASE
        )

        if match:

            left = query[:match.start()]
            right = query[match.end():]

            if " and " in right.lower():
                right_a, right_b = re.split(
                    r"\band\b", right, maxsplit=1,
                    flags=re.IGNORECASE
                )
            else:
                right_a, right_b = right, ""

            sides = [
                self._short_side(left),
                self._short_side(right_a),
            ]

            if right_b.strip():
                sides.append(self._short_side(right_b))

            return [side for side in sides if side]

        match = re.search(
            r"\bcompare\b(.+)",
            query,
            re.IGNORECASE
        )

        if match and " and " in match.group(1).lower():

            left, right = re.split(
                r"\band\b",
                match.group(1),
                maxsplit=1,
                flags=re.IGNORECASE
            )

            return [
                side for side in (
                    self._short_side(left),
                    self._short_side(right)
                ) if side
            ]

        return []

    def is_compound(self, query):
        """
        Detect questions that ask for more than one thing.
        Used only to widen retrieval — never to refuse.
        """

        if COMPARISON_PATTERN.search(query):
            return True

        if ";" in query:
            return True

        if len(set(MONTH_YEAR_PATTERN.findall(query))) >= 2:
            return True

        if len(set(YEAR_PATTERN.findall(query))) >= 2:
            return True

        lowered = query.lower()

        if (
            re.search(r"\b(?:and|or)\b", lowered)
            and len(query.split()) >= 6
        ):
            return True

        return False

    def anchor_queries(self, query):
        """
        Extra retrieval queries built from the concrete
        anchors in a multi-part question (years, months,
        quoted names, compared items, capitalised names).
        """

        anchors = []

        anchors.extend(
            MONTH_YEAR_PATTERN.findall(query)
        )

        years = YEAR_PATTERN.findall(query)

        if len(set(years)) > 1:
            anchors.extend(years)

        anchors.extend(QUOTED_PATTERN.findall(query))

        anchors.extend(self.comparison_sides(query))

        anchors.extend(
            re.findall(
                r"\b[A-Z][A-Za-z0-9&.\-]+"
                r"(?:\s+[A-Z][A-Za-z0-9&.\-]+)+\b",
                query
            )
        )

        deduped = []
        seen = {query.strip().lower()}

        for anchor in anchors:

            anchor = anchor.strip()

            key = anchor.lower()

            if len(anchor) < 2 or key in seen:
                continue

            seen.add(key)
            deduped.append(anchor)

        return deduped[:self.config.max_subqueries]

    def _candidate_pool(self, query, mode="normal"):
        """
        Retrieve for the question and, when it has multiple
        parts, for each anchor as well. Results are merged
        by chunk so both sides of a comparison can surface
        even if one side scores lower.
        """

        queries = [query]

        if self.config.multi_query_enabled:
            queries.extend(self.anchor_queries(query))

        merged = {}

        for sub_query in queries:

            for result in self._candidates(sub_query, mode):

                index = result.get("index")

                key = (
                    index if index is not None
                    else (result.get("source"), result.get("text", "")[:120])
                )

                previous = merged.get(key)

                current_score = result.get(
                    "dense_score",
                    result.get("score", 0.0)
                )

                if previous is None:

                    merged[key] = result

                else:

                    previous_score = previous.get(
                        "dense_score",
                        previous.get("score", 0.0)
                    )

                    if current_score > previous_score:
                        merged[key] = result

        return list(merged.values())

    def retrieve(self, query, mode="normal"):

        candidates = self._candidate_pool(query, mode)

        top_n = (
            self.config.compound_top_k
            if self.is_compound(query)
            else self.config.top_k
        )

        return self._finalize(query, candidates, top_n=top_n)

    @staticmethod
    def _dense_score(result):

        if "dense_score" in result:
            return result["dense_score"]

        return result.get("score", 0.0)

    def _is_relevant(self, result):
        """
        Keep a passage when the cross-encoder OR the dense
        similarity considers it relevant. Requiring both
        would wrongly refuse paraphrases (e.g. "timings"
        vs "open from 8 AM to 8 PM").
        """

        rerank = result.get("rerank_score", 0.0)
        dense = self._dense_score(result)

        return (
            rerank >= self.config.min_relevance
            or dense >= self.config.min_dense_score
        )

    def retrieve(self, query, mode="normal"):

        candidates = self._candidates(query, mode)

        return self._finalize(query, candidates)

    def retrieve_mmr(self, query):

        return self.retrieve(query, mode="mmr")

    # ==========================================
    # NEIGHBOUR EXPANSION
    # ==========================================

    def _expand(self, results):
        """
        Add the chunks immediately before/after each hit
        from the same source, so the model sees the full
        section instead of a fragment.
        """

        neighbors = self.config.neighbor_expansion

        if not results or neighbors <= 0:
            return results

        if any("index" not in result for result in results):
            return results

        chosen = {}

        for result in results:

            base = result["index"]
            source = result["source"]

            for position in range(
                base - neighbors,
                base + neighbors + 1
            ):

                if not 0 <= position < len(self.chunks):
                    continue

                chunk = self.chunks[position]

                if chunk["source"] != source:
                    continue

                if position in chosen:
                    continue

                chosen[position] = {
                    **result,
                    "index": position,
                    "text": chunk["text"],
                    "page": chunk["page"],
                }

        return [chosen[position] for position in sorted(chosen)]

    # ==========================================
    # CREATE CONTEXT WITH SOURCE CITATIONS
    # ==========================================

    def create_context(self, results):
        """
        Build the grounded context.

        Passages are ordered by source then chunk position
        (not by score) so a table, list or section stays
        contiguous and rows remain next to their header.
        Exact duplicate text from overlapping chunks is
        included only once.
        """

        context_parts = []
        seen_text = set()

        def ordered_key(result):

            index = result.get("index")

            return (
                str(result.get("source", "")),
                index if index is not None else 0
            )

        for result in sorted(results, key=ordered_key):

            source = result["source"]
            page = result["page"]
            text = result.get("text", "").strip()

            if not text:
                continue

            fingerprint = text[:300]

            if fingerprint in seen_text:
                continue

            seen_text.add(fingerprint)

            if page is not None:
                citation = (
                    f"Source: {source}, Page: {page}"
                )
            else:
                citation = f"Source: {source}"

            context_part = (
                f"[{citation}]\n"
                f"{text}"
            )

            context_parts.append(context_part)

        return "\n\n".join(context_parts)

    # ==========================================
    # QUERY REWRITING (follow-up aware)
    # ==========================================

    @staticmethod
    def _needs_rewrite(query):

        words = query.split()

        if len(words) <= 8:
            return True

        lowered = query.lower()

        return any(cue in lowered for cue in FOLLOWUP_CUES)

    def standalone_query(self, query, history=None):
        """
        Turn a follow-up ("what about the fee?") into a
        standalone question using ONLY prior user
        questions. Prior answers are never fed back to
        the model, which is what caused cross-document
        contamination before.
        """

        if not history:
            return query

        prior_users = [
            turn for turn in history
            if turn.get("role") == "user"
            and turn.get("content")
            and not turn.get("error")
        ]

        if not prior_users:
            return query

        if not self._needs_rewrite(query):
            return query

        try:
            rewritten = self.generator.rewrite_query(
                query,
                prior_users
            )
        except Exception:
            return query

        return rewritten or query

    # ==========================================
    # RETRIEVE + BUILD CONTEXT (for streaming)
    # ==========================================

    def prepare(self, query, history=None, mode="normal"):

        standalone = self.standalone_query(query, history)

        results = self.retrieve(standalone, mode=mode)

        context = ""

        if results:
            context = self.create_context(
                self._expand(results)
            )

        return results, context, standalone

    # ==========================================
    # REFUSAL NORMALISATION
    # ==========================================

    def normalize_answer(self, answer):
        """
        Map the many ways a model says "not in the
        documents" onto one canonical refusal, so the
        evaluator and UI treat it consistently. Only short
        answers whose opening sentences are pure refusals
        are rewritten — an answer that also supplies a
        figure is left untouched.
        """

        if not answer:
            return answer

        lowered = answer.lower()

        if self.config.no_answer_message.lower() in lowered:
            return answer

        if len(answer) > 400:
            return answer

        opening = " ".join(
            re.split(r"(?<=[.!?])\s+", answer.strip())[:2]
        ).lower()

        if re.search(r"\d", opening):
            return answer

        for pattern in REFUSAL_PATTERNS:

            if re.search(pattern, opening):
                return self.config.no_answer_message

        return answer

    # ==========================================
    # COMPLETE QUESTION-ANSWERING PIPELINE
    # ==========================================

    def ask(self, query, history=None):

        results, context, standalone = self.prepare(
            query,
            history=history
        )

        if not results:
            return self.config.no_answer_message

        answer = self.generator.generate(standalone, context)

        return self.normalize_answer(answer)

    # ==========================================
    # QUESTION-ANSWERING WITH FULL DETAILS
    # ==========================================

    def ask_detailed(self, query, history=None, mode="normal"):

        results, context, standalone = self.prepare(
            query,
            history=history,
            mode=mode
        )

        if not results:
            answer = self.config.no_answer_message
        else:
            answer = self.generator.generate(standalone, context)
            answer = self.normalize_answer(answer)

        evaluation = self.evaluator.evaluate_answer(
            standalone,
            context,
            answer,
            results
        )

        return {
            "answer": answer,
            "results": results,
            "context": context,
            "query": standalone,
            "evaluation": evaluation
        }
