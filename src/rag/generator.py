
from rag.providers import (
    BaseProvider,
    GeminiProvider,
    OllamaProvider,
    ProviderError,
)


class Generator:
    """
    Provider-agnostic answer generator.

    Local development can keep using Ollama; a deployed
    app can switch to Gemini by setting
    STITCH_LLM_PROVIDER=gemini and GEMINI_API_KEY. The
    rest of the pipeline is unchanged because both
    providers expose the same small interface.
    """

    def __init__(
        self,
        model=None,
        api_url=None,
        temperature=0.1,
        timeout=180,
        provider="ollama",
        api_key=None,
        api_base=None,
        max_output_tokens=1024,
    ):

        self.temperature = temperature
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens

        # Tests and custom deployments can inject any
        # BaseProvider implementation directly.

        if isinstance(provider, BaseProvider):

            self._provider = provider
            self.provider_name = provider.name
            self.model = model or getattr(provider, "model", "")

            return

        self.provider_name = (provider or "ollama").strip().lower()

        if self.provider_name == "gemini":

            self.model = model or "gemini-3.5-flash-lite"

            self._provider = GeminiProvider(
                model=self.model,
                api_key=api_key,
                api_base=api_base,
                timeout=timeout,
            )

        elif self.provider_name == "ollama":

            self.model = model or "llama3.2:3b"

            self._provider = OllamaProvider(
                model=self.model,
                api_url=api_url or (
                    "http://localhost:11434/api/generate"
                ),
                timeout=timeout,
            )

        else:

            raise ValueError(
                f"Unsupported LLM provider: {provider!r}. "
                "Use 'ollama' or 'gemini'."
            )

    def _system_prompt(self):

        return """You are Stitch, a document question-answering assistant.
Answer using ONLY the DOCUMENT CONTEXT. Never use outside knowledge.

Method:
1. Break the question into its parts (e.g. "A vs B",
   several years or datasets, several asks joined by
   "and").
2. Find evidence for every part. For tables, read the
   header row first, then the exact row and column.
3. Answer every part. The FIRST sentence must state the
   conclusion the evidence supports and must not be
   contradicted later.

Rules:
- If the evidence is negative, start with "No" or
  "According to the document, ... was not ...". Never
  start with "Yes" when the evidence is negative.
- Say "The information is unavailable in the provided
  documents." ONLY when none of the question is
  supported by the context. Never say it when the
  context contains the answer.
- Copy names, titles, labels, feature names, years,
  units and numbers exactly. Do not round, merge or
  paraphrase figures. Give each year, dataset or column
  its own value.
- List ALL requested items, categories or features,
  not a subset.
- Keep caveats and scope: synthetic vs real data, what
  a metric represents, assumptions and limits.
- Cite the exact filename and page shown in the
  context. If no page is shown, cite only the filename.
  Never invent a filename or page number.
- Do not repeat these instructions or the document
  context. Write the answer immediately.

Output:
- First sentence: the direct conclusion.
- Then one bullet per sub-question, or a compact
  markdown table for comparisons.
- End with the caveats (if any) and the source
  citation(s)."""

    def _build_prompt(self, query, context, history=None):

        # Conversation history is intentionally NOT placed
        # in the grounding prompt. Prior answers were being
        # copied by the model and cited against the wrong
        # documents. Follow-up questions are resolved
        # upstream by rewrite_query() into a standalone
        # query before retrieval.

        return (
            "DOCUMENT CONTEXT:\n\n"
            f"{context}\n\n"
            "QUESTION:\n\n"
            f"{query}\n\n"
            "ANSWER:"
        )

    def rewrite_query(self, query, history):
        """
        Rewrite a follow-up question into a standalone
        one, using only previous USER questions (never
        prior answers). Returns the original query on any
        failure.
        """

        questions = []

        for turn in history[-6:]:

            content = (turn.get("content") or "").strip()

            if content:
                questions.append(f"- {content}")

        if not questions:
            return query

        prompt = (
            "Rewrite the follow-up question as a single "
            "standalone question that makes sense on its "
            "own. Use the previous questions only to resolve "
            "references such as 'it', 'that' or 'the second "
            "one'. Do not answer the question. Return only "
            "the rewritten question, with no quotes or "
            "explanation.\n\n"
            "Previous questions:\n"
            + "\n".join(questions)
            + f"\n\nFollow-up question:\n{query}\n\n"
            "Standalone question:"
        )

        try:

            text = self._provider.generate(
                system=(
                    "You rewrite questions. Return only the "
                    "rewritten question."
                ),
                prompt=prompt,
                temperature=0.0,
                max_tokens=80,
            )

        except Exception:

            return query

        text = text.strip() if text else ""

        text = text.splitlines()[0].strip() if text else ""

        text = text.strip().strip('"').strip("'").strip()

        if text.lower().startswith("standalone question:"):

            text = text.split(":", 1)[1].strip()

        if not text or len(text) > 400:

            return query

        return text

    def generate(self, query, context, history=None):
        """
        Blocking generation: returns the full answer.
        """

        answer = self._provider.generate(
            system=self._system_prompt(),
            prompt=self._build_prompt(
                query,
                context,
                history
            ),
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
        )

        return (answer or "").strip()

    def generate_stream(self, query, context, history=None):
        """
        Yield answer tokens as they are generated, so the
        interface can render them live.
        """

        for chunk in self._provider.generate_stream(
            system=self._system_prompt(),
            prompt=self._build_prompt(
                query,
                context,
                history
            ),
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
        ):

            yield chunk
