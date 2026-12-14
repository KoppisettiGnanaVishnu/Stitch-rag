from typing import List, Dict, Any, Tuple
import re


# Short words that carry no retrieval meaning; used by
# the false-unavailability check so that common words do
# not make an unrelated context look relevant.

STOPWORDS = {
    "what", "when", "where", "which", "who", "whom",
    "why", "how", "many", "much", "does", "did", "was",
    "were", "are", "is", "the", "and", "for", "with",
    "from", "that", "this", "these", "those", "there",
    "their", "them", "they", "you", "your", "about",
    "into", "over", "under", "between", "give", "list",
    "all", "each", "every", "per", "has", "have", "had",
    "can", "could", "would", "should", "tell", "show",
}

MONTH_YEAR = re.compile(
    r"\b(?:January|February|March|April|May|June|July|"
    r"August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    r"\.?\s+\d{4}\b",
    re.IGNORECASE
)

YEAR = re.compile(r"\b(?:19|20)\d{2}\b")

AFFIRMATIVE_OPENER = re.compile(
    r"^\s*(?:yes|correct|true|indeed|absolutely|definitely)\b",
    re.IGNORECASE
)

NEGATIVE_WORD = re.compile(
    r"\b(?:not|no|never|cannot|can't|unable|wasn't|"
    r"weren't|didn't|doesn't|isn't|aren't|none|without)\b",
    re.IGNORECASE
)

VAGUE_QUANTIFIER = re.compile(
    r"\b(?:several|some|many|various|a\s+few|"
    r"a\s+number\s+of|multiple|numerous)\b",
    re.IGNORECASE
)

QUANTITATIVE_QUESTION = re.compile(
    r"\b(?:how\s+many|how\s+much|number\s+of|count|total|"
    r"list\s+all|which\s+ones|name\s+all)\b",
    re.IGNORECASE
)

CAVEAT_TERMS = (
    "synthetic",
    "simulated",
    "real data",
    "real-world",
    "does not represent",
    "not real",
)


class AnswerEvaluator:
    """
    Evaluates answer quality and confidence based on retrieved documents
    and generated answer content.
    """

    def evaluate_answer(
        self,
        query: str,
        context: str,
        answer: str,
        results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Evaluate the answer for confidence, groundedness, and completeness.

        Returns:
            Dict with keys:
            - 'confidence': float between 0 and 1 (higher = more confident)
            - 'groundedness': float between 0 and 1 (proportion of answer supported by context)
            - 'completeness': float between 0 and 1 (1.0 if answer fully addresses query)
            - 'verdict': str - "confident", "partial", or "unconfident"
            - 'issues': List[str] - list of detected issues
        """

        answer = answer or ""
        answer_lower = answer.lower()

        is_refusal = (
            "the information is unavailable in the provided documents"
            in answer_lower
            or answer_lower.startswith("the information is unavailable")
        )

        if not answer:
            return self._create_evaluation(
                0.0, 0.0, 0.0, "unconfident",
                ["No answer provided"]
            )

        if is_refusal:

            # A refusal is only correct when the retrieved
            # passages really do not contain the answer.
            # If they do, the model contradicted its own
            # context — flag it instead of silently
            # accepting a false "unavailable".

            if results and self._context_may_answer(query, context):

                return self._create_evaluation(
                    0.2, 0.5, 0.2, "unconfident",
                    [
                        "Answer claims the information is "
                        "unavailable even though the retrieved "
                        "passages contain it"
                    ]
                )

            return self._create_evaluation(
                0.0, 0.0, 0.0, "unconfident",
                ["No answer provided or explicitly unavailable"]
            )

        issues = []

        # 1. Calculate retrieval confidence
        retrieval_confidence = self._calculate_retrieval_confidence(results)

        # 2. Calculate groundedness (proportion of answer supported by context)
        groundedness = self._calculate_groundedness(answer, context)

        # 3. Calculate completeness (address query coverage)
        completeness = self._calculate_completeness(answer, query, context)

        # 4. Determine overall confidence (weighted combination)
        overall_confidence = (
            0.5 * retrieval_confidence +
            0.3 * groundedness +
            0.2 * completeness
        )

        # 5. Check for potential hallucination or unsupported claims
        hallucination_issues = self._detect_potential_hallucinations(answer, context)
        if hallucination_issues:
            issues.extend(hallucination_issues)
            # Reduce confidence for hallucination risk
            overall_confidence *= 0.5

        # 6. Check citation compliance
        citation_issues = self._check_citation_compliance(answer, results)
        if citation_issues:
            issues.extend(citation_issues)

        # 7. Check answer structure: self-contradiction,
        # missing parts of multi-part questions, omitted
        # exact figures and omitted caveats.

        structural_issues = self._check_answer_structure(
            query,
            answer,
            context
        )

        if structural_issues:
            issues.extend(structural_issues)
            completeness = max(0.0, completeness * 0.6)
            overall_confidence = max(
                0.0, overall_confidence * 0.8
            )

        # 8. Determine verdict after every signal is known

        verdict = self._determine_verdict(
            overall_confidence,
            groundedness,
            issues
        )

        return self._create_evaluation(
            overall_confidence, groundedness, completeness, verdict, issues
        )

    # ------------------------------------------
    # Structural answer checks
    # ------------------------------------------

    def _context_may_answer(self, query: str, context: str) -> bool:
        """
        True when a reasonable share of the query's
        meaningful terms appear in the retrieved context.
        """

        if not context:
            return False

        terms = {
            word for word in re.findall(
                r"[a-zA-Z0-9]+", query.lower()
            )
            if len(word) >= 4 and word not in STOPWORDS
        }

        if not terms:
            return False

        context_lower = context.lower()

        hits = sum(1 for term in terms if term in context_lower)

        return hits >= max(1, len(terms) // 2)

    def _comparison_sides(self, query: str) -> List[str]:
        """
        Extract the two (or more) items being compared.
        """

        def short(text: str) -> str:

            text = re.sub(
                r"^(?:compare|what\s+is|what\s+are|the)\s+",
                "",
                text.strip(" ,.;:?"),
                flags=re.IGNORECASE
            )

            months = MONTH_YEAR.findall(text)

            if months:
                return months[-1]

            return " ".join(text.split()[-4:])

        match = re.search(
            r"\b(?:vs\.?|versus)\b", query, re.IGNORECASE
        )

        if match:
            return [
                side for side in (
                    short(query[:match.start()]),
                    short(query[match.end():])
                ) if side
            ]

        match = re.search(
            r"\bcompare\b(.+)", query, re.IGNORECASE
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
                    short(left), short(right)
                ) if side
            ]

        return []

    def _requested_anchors(self, query: str) -> List[str]:
        """
        Concrete details the question asks for: months,
        multiple years, quoted names, compared items and
        percentages.
        """

        anchors = list(MONTH_YEAR.findall(query))

        years = YEAR.findall(query)

        if len(set(years)) > 1:
            anchors.extend(years)

        anchors.extend(
            re.findall(r'"([^"]{2,60})"', query)
        )

        anchors.extend(self._comparison_sides(query))

        anchors.extend(
            re.findall(r"\b\d+(?:\.\d+)?\s*%", query)
        )

        deduped = []
        seen = set()

        for anchor in anchors:

            anchor = anchor.strip()
            key = anchor.lower()

            if len(anchor) < 2 or key in seen:
                continue

            seen.add(key)
            deduped.append(anchor)

        return deduped

    def _check_answer_structure(
        self,
        query: str,
        answer: str,
        context: str
    ) -> List[str]:
        """
        Heuristics for the four observed failure modes:
        self-contradiction, incomplete multi-part answers,
        vague/omitted exact figures and dropped caveats.
        """

        issues = []

        answer_lower = answer.lower()
        context_lower = context.lower()

        first_sentence = re.split(
            r"(?<=[.!?])\s+",
            answer.strip(),
            maxsplit=1
        )[0].lower()

        # 1. Affirmative opener that immediately
        # contradicts itself ("Yes, it was not possible").

        if (
            AFFIRMATIVE_OPENER.match(first_sentence)
            and NEGATIVE_WORD.search(first_sentence)
        ):
            issues.append(
                "Self-contradiction: the answer starts with "
                "an affirmative but states a negative in the "
                "same sentence"
            )

        # 2. Vague quantities for a quantitative question.

        if (
            QUANTITATIVE_QUESTION.search(query)
            and VAGUE_QUANTIFIER.search(answer_lower)
            and not re.search(r"\d", first_sentence)
        ):
            issues.append(
                "Quantitative question answered with vague "
                "quantifiers instead of exact figures"
            )

        # 3. Requested anchors that exist in the context
        # but are missing from the answer.

        missing = []

        for anchor in self._requested_anchors(query):

            if (
                anchor.lower() in context_lower
                and anchor.lower() not in answer_lower
            ):
                missing.append(anchor)

        if missing:

            issues.append(
                "Answer omits requested detail(s) present in "
                "the context: " + ", ".join(missing)
            )

        # 4. Comparison coverage: both sides exist in the
        # context, but the answer discusses only one.

        sides = self._comparison_sides(query)

        if sides:

            in_context = [
                side for side in sides
                if side.lower() in context_lower
            ]

            in_answer = [
                side for side in sides
                if side.lower() in answer_lower
            ]

            if (
                len(in_context) >= 2
                and len(in_answer) < len(in_context)
            ):
                missing_sides = [
                    side for side in in_context
                    if side not in in_answer
                ]

                issues.append(
                    "Comparison answer covers only one side; "
                    "missing: " + ", ".join(missing_sides)
                )

        # 5. Caveats stated in the context but dropped from
        # the answer (synthetic/simulated data, limits).

        caveats_in_context = [
            term for term in CAVEAT_TERMS
            if term in context_lower
        ]

        if caveats_in_context:

            caveats_in_answer = [
                term for term in caveats_in_context
                if term in answer_lower
            ]

            if not caveats_in_answer:
                issues.append(
                    "Answer omits important caveat(s) from the "
                    "context: " + ", ".join(caveats_in_context)
                )

        return issues

    def _calculate_retrieval_confidence(self, results: List[Dict[str, Any]]) -> float:
        """
        Calculate confidence based on the quality of retrieved passages.
        Higher confidence when the highest similarity score is high.
        """

        if not results:
            return 0.0

        highest_score = max(result.get("score", 0.0) for result in results)

        # Map similarity score to confidence (score range: 0-1)
        # Conservative: only confident when similarity > 0.7
        confidence = min(1.0, highest_score * 1.5)

        return max(0.0, min(1.0, confidence))

    def _calculate_groundedness(self, answer: str, context: str) -> float:
        """
        Calculate the proportion of answer content that is supported by context.
        This is a simple keyword overlap heuristic.
        """

        if not context:
            return 0.0

        # Normalize text for comparison
        answer_words = set(re.findall(r"\b\w+\b", answer.lower()))
        context_words = set(re.findall(r"\b\w+\b", context.lower()))

        if not answer_words:
            return 0.0

        # Calculate word overlap
        overlap = answer_words.intersection(context_words)
        groundedness = len(overlap) / len(answer_words)

        return groundedness

    def _calculate_completeness(self, answer: str, query: str, context: str) -> float:
        """
        Calculate how well the answer addresses the query.
        """

        # Simple heuristics for completeness

        # 1. Check if answer contains key terms from query
        query_terms = set(re.findall(r"\b\w+\b", query.lower()))
        answer_terms = set(re.findall(r"\b\w+\b", answer.lower()))

        if not query_terms:
            return 0.5

        # Calculate term overlap
        relevant_terms = query_terms.intersection(answer_terms)
        term_overlap = len(relevant_terms) / len(query_terms)

        # 2. Check if answer is too short (potential incompleteness)
        answer_length_factor = min(1.0, len(answer.split()) / 50.0)

        # 3. Check if answer contradicts or ignores context
        contradiction_risk = self._detect_contradiction(answer, context)

        # Combine factors
        completeness = (
            0.5 * term_overlap +
            0.3 * answer_length_factor +
            0.2 * (1.0 - contradiction_risk)
        )

        return max(0.0, min(1.0, completeness))

    def _detect_potential_hallucinations(self, answer: str, context: str) -> List[str]:
        """
        Detect potential hallucinations by checking for specific red flags.
        This is a heuristic approach that catches obvious unsupported claims.
        """

        issues = []
        answer_lower = answer.lower()

        # Check for unsupported temporal references
        unsupported_temporal = self._check_unsupported_temporal(answer_lower, context)
        if unsupported_temporal:
            issues.append(unsupported_temporal)

        # Check for unsupported specific claims (numbers, dates, names)
        unsupported_specific = self._check_unsupported_specifics(answer_lower, context)
        if unsupported_specific:
            issues.append(unsupported_specific)

        # Check for generic filler that doesn't add value
        generic_fillers = [
            "additionally, ", "moreover, ", "furthermore, ",
            "in conclusion, ", "to summarize, ", "in summary, "
        ]
        filler_count = sum(1 for filler in generic_fillers if filler in answer_lower)
        if filler_count > 1:
            issues.append(f"Excessive generic filler ({filler_count} instances)")

        return issues

    def _check_unsupported_temporal(self, answer: str, context: str) -> str:
        """
        Check for unsupported temporal references in the answer.
        """

        # Look for years, dates, time periods in answer
        year_pattern = r'\b(19|20)\d{2}\b'
        date_patterns = [r'\b\d{1,2}/\d{1,2}/\d{4}\b', r'\b\w+ \d{1,2}, \d{4}\b']

        years_found = re.findall(year_pattern, answer)
        dates_found = []
        for pattern in date_patterns:
            dates_found.extend(re.findall(pattern, answer))

        if years_found or dates_found:
            # Check if these temporal references appear in context
            context_years = re.findall(year_pattern, context)
            context_dates = []
            for pattern in date_patterns:
                context_dates.extend(re.findall(pattern, context))

            if not years_found or not context_years:
                return "Unsupported temporal reference found"
            else:
                # Check if there's at least some overlap
                overlapping_years = set(years_found).intersection(set(context_years))
                if len(overlapping_years) / len(years_found) < 0.5:
                    return "Most temporal references unsupported by context"

        return ""

    def _check_unsupported_specifics(self, answer: str, context: str) -> str:
        """
        Check for unsupported specific claims like numbers, statistics, names.
        """

        # Look for percentage patterns
        percentage_pattern = r'\b\d+(?:\.\d+)?\s*%'
        percentages = re.findall(percentage_pattern, answer)

        # Look for number patterns that could be statistics
        number_pattern = r'\b\d+(?:\.\d+)?\s*(?:people|students|workers|cases|items|documents)\b'
        numbers = re.findall(number_pattern, answer.lower())

        if percentages or numbers:
            # Check context for supporting information
            if percentages:
                # Look for the same percentages in context
                context_percentages = re.findall(percentage_pattern, context)
                if not any(p in context for p in percentages):
                    return "Percentage information unsupported by context"

            if numbers:
                # Simple check for number presence in context
                context_lower = context.lower()
                for num in numbers:
                    if num not in context_lower:
                        return "Statistical information unsupported by context"

        return ""

    def _detect_contradiction(self, answer: str, context: str) -> float:
        """
        Detect potential contradiction between answer and context.
        Returns a value between 0 and 1 indicating contradiction risk.
        """

        # Simple contradiction detection based on negative keywords
        contradiction_words = {
            "not", "never", "no", "none", "absence", "lack", "without"
        }

        answer_lower = answer.lower()

        # Check if answer contains negative statements
        contradiction_count = sum(
            1 for word in contradiction_words if word in answer_lower
        )

        if contradiction_count == 0:
            return 0.0

        # Check if context has supporting positive information
        context_lower = context.lower()
        supporting_positive = any(
            word for word in contradiction_words if word in context_lower
        )

        if not supporting_positive:
            return 1.0

        return 0.5

    def _check_citation_compliance(self, answer: str, results: List[Dict[str, Any]]) -> List[str]:
        """
        Check if the answer properly cites sources as per Stitch rules.

        Accepts the common citation shapes the model actually
        produces: "[Source: file.pdf, Page: 3]", "Source: file.pdf",
        and "Source citation: file.pdf, page 3".
        """

        issues = []

        lowered = answer.lower()

        if "information is unavailable in the provided documents" in lowered:
            return issues

        citation_patterns = [
            r'\[\s*Source:[^\]\n]+\]',
            r'(?i)\bSource(?:\s+citation)?:[^\n\]\[]+',
        ]

        citations = []

        for pattern in citation_patterns:
            citations.extend(re.findall(pattern, answer))

        citations = list(dict.fromkeys(
            citation.strip() for citation in citations if citation.strip()
        ))

        if not citations and results:
            issues.append("Answer contains information from documents but lacks source citations")
            return issues

        sources_in_results = {r["source"] for r in results}

        pages_by_source = {}

        for result in results:
            pages_by_source.setdefault(result["source"], set())
            if result.get("page") is not None:
                pages_by_source[result["source"]].add(int(result["page"]))

        for citation in citations:

            source_match = re.search(
                r'Source(?:\s+citation)?:\s*([^,\]\n]+)',
                citation,
                re.IGNORECASE
            )

            if not source_match:
                continue

            source_name = source_match.group(1).strip().strip("[]").strip()

            matched_source = None

            for known in sources_in_results:
                if source_name == known or source_name.endswith(known) or known.endswith(source_name):
                    matched_source = known
                    break

            if matched_source is None:
                issues.append(f"Citation references unsupported source: {source_name}")
                continue

            page_match = re.search(r'Page\s*:?\s*(\d+)', citation, re.IGNORECASE)

            if page_match:
                page = int(page_match.group(1))
                pages = pages_by_source.get(matched_source, set())
                if pages and page not in pages:
                    issues.append(
                        f"Citation references page {page} not among "
                        f"retrieved passages of {matched_source}"
                    )
                elif not pages:
                    issues.append(
                        f"Citation invents a page number for "
                        f"{matched_source}, which has no page metadata"
                    )

        return issues

    def _determine_verdict(self, confidence: float, groundedness: float, issues: List[str]) -> str:
        """
        Determine the overall verdict based on confidence and groundedness.
        """

        if confidence < 0.3 or groundedness < 0.2:
            return "unconfident"

        if confidence >= 0.7 and groundedness >= 0.7:
            return "confident"

        return "partial"

    def _create_evaluation(
        self,
        confidence: float,
        groundedness: float,
        completeness: float,
        verdict: str,
        issues: List[str]
    ) -> Dict[str, Any]:
        """
        Create a standardized evaluation dictionary.
        """

        return {
            "confidence": round(confidence, 4),
            "groundedness": round(groundedness, 4),
            "completeness": round(completeness, 4),
            "verdict": verdict,
            "issues": list(dict.fromkeys(issues))
        }