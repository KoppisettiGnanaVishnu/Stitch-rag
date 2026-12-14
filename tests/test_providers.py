
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.generator import Generator
from rag.providers import (
    BaseProvider,
    GeminiProvider,
    ProviderError,
)


class FakeProvider(BaseProvider):
    """
    In-memory provider so provider switching, prompt
    construction and query rewriting are testable without
    Ollama or a Gemini key.
    """

    name = "fake"
    model = "fake-model"

    def __init__(self, answer="CANNED ANSWER", error=None):

        self.answer = answer
        self.error = error
        self.calls = []

    def generate(
        self,
        system,
        prompt,
        temperature=0.1,
        max_tokens=1024
    ):

        self.calls.append({
            "system": system,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        })

        if self.error:
            raise self.error

        return self.answer

    def generate_stream(
        self,
        system,
        prompt,
        temperature=0.1,
        max_tokens=1024
    ):

        self.calls.append({
            "system": system,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        })

        if self.error:
            raise self.error

        for token in ("CANNED ", "STREAM"):
            yield token


# ----------------------------------------------
# Provider selection
# ----------------------------------------------

def test_ollama_is_the_default_provider():

    generator = Generator()

    assert generator.provider_name == "ollama"
    assert generator.model == "llama3.2:3b"


def test_gemini_provider_uses_gemini_default_model():

    generator = Generator(provider="gemini", api_key="test-key")

    assert generator.provider_name == "gemini"
    assert generator.model == "gemini-3.5-flash-lite"
    assert generator._provider.model == "gemini-3.5-flash-lite"


def test_unknown_provider_is_rejected():

    with pytest.raises(ValueError):

        Generator(provider="does-not-exist")


# ----------------------------------------------
# Injected provider / prompt plumbing
# ----------------------------------------------

def test_injected_provider_generates_an_answer():

    provider = FakeProvider(answer="  grounded answer  ")
    generator = Generator(provider=provider)

    answer = generator.generate(
        "What is the policy?",
        "[Source: notes.txt]\nThe policy is X."
    )

    assert answer == "grounded answer"
    assert generator.provider_name == "fake"

    call = provider.calls[0]

    assert "What is the policy?" in call["prompt"]
    assert "[Source: notes.txt]" in call["prompt"]
    assert "document question-answering" in call["system"].lower()


def test_streaming_uses_the_injected_provider():

    provider = FakeProvider()
    generator = Generator(provider=provider)

    chunks = list(
        generator.generate_stream("Question", "Context")
    )

    assert "".join(chunks) == "CANNED STREAM"
    assert provider.calls[0]["stream"] is True


def test_reasoning_temperature_is_passed_through():

    provider = FakeProvider()
    generator = Generator(provider=provider, temperature=0.2)

    generator.generate("Q", "C")

    assert provider.calls[0]["temperature"] == 0.2


# ----------------------------------------------
# Query rewriting
# ----------------------------------------------

def test_rewrite_query_uses_the_provider():

    provider = FakeProvider(
        answer='"What are the library timings?"'
    )
    generator = Generator(provider=provider)

    rewritten = generator.rewrite_query(
        "and the timings?",
        [{"role": "user", "content": "What is the library?"}]
    )

    assert rewritten == "What are the library timings?"


def test_rewrite_query_falls_back_to_the_original():

    provider = FakeProvider(error=ProviderError("boom"))
    generator = Generator(provider=provider)

    rewritten = generator.rewrite_query(
        "and the timings?",
        [{"role": "user", "content": "What is the library?"}]
    )

    assert rewritten == "and the timings?"


def test_rewrite_query_without_history_is_a_noop():

    provider = FakeProvider()
    generator = Generator(provider=provider)

    assert generator.rewrite_query("standalone?", []) == "standalone?"
    assert provider.calls == []


# ----------------------------------------------
# Gemini request/response shape (no network)
# ----------------------------------------------

def test_gemini_payload_carries_system_and_prompt():

    provider = GeminiProvider(
        model="gemini-2.5-flash",
        api_key="test-key"
    )

    payload = provider._payload(
        system="SYSTEM",
        prompt="PROMPT",
        temperature=0.1,
        max_tokens=256
    )

    assert payload["system_instruction"]["parts"][0]["text"] == "SYSTEM"
    assert payload["contents"][0]["parts"][0]["text"] == "PROMPT"
    assert payload["contents"][0]["role"] == "user"
    assert payload["generationConfig"]["maxOutputTokens"] == 256


def test_gemini_text_extraction_joins_parts():

    data = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Hello "},
                        {"text": "world"},
                    ]
                }
            }
        ]
    }

    assert GeminiProvider._text_from_response(data) == "Hello world"


def test_gemini_missing_key_raises_a_helpful_error():

    provider = GeminiProvider(
        model="gemini-2.5-flash",
        api_key=""
    )

    with pytest.raises(ProviderError) as error:

        provider.generate("system", "prompt")

    assert "GEMINI_API_KEY" in str(error.value)
