
import json
import os

from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class ProviderError(RuntimeError):
    """Raised when an LLM provider cannot produce an answer."""


class BaseProvider:
    """
    Minimal interface every generation backend implements.

    Keeping this tiny is deliberate: the RAG pipeline
    only needs a full answer, a token stream, and a short
    completion for query rewriting.
    """

    name = "base"

    model = ""

    timeout = 180

    def generate(
        self,
        system,
        prompt,
        temperature=0.1,
        max_tokens=1024
    ):
        raise NotImplementedError

    def generate_stream(
        self,
        system,
        prompt,
        temperature=0.1,
        max_tokens=1024
    ):
        raise NotImplementedError


class OllamaProvider(BaseProvider):
    """
    Local generation through Ollama's /api/generate.
    """

    name = "ollama"

    def __init__(
        self,
        model="llama3.2:3b",
        api_url="http://localhost:11434/api/generate",
        timeout=180
    ):

        self.model = model
        self.api_url = api_url
        self.timeout = timeout

    def _payload(
        self,
        system,
        prompt,
        stream,
        temperature,
        max_tokens
    ):

        return {
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "stream": stream,
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

    def _request(self, payload):

        return Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

    def generate(
        self,
        system,
        prompt,
        temperature=0.1,
        max_tokens=1024
    ):

        payload = self._payload(
            system,
            prompt,
            False,
            temperature,
            max_tokens
        )

        try:

            with urlopen(
                self._request(payload),
                timeout=self.timeout
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

        except HTTPError as error:

            raise ProviderError(
                f"Ollama returned HTTP {error.code}. "
                "Check that the model is available."
            ) from error

        except URLError as error:

            raise ProviderError(
                "Cannot connect to Ollama. Open the Ollama app "
                "and make sure its local service is running."
            ) from error

        return (result.get("response") or "").strip()

    def generate_stream(
        self,
        system,
        prompt,
        temperature=0.1,
        max_tokens=1024
    ):

        payload = self._payload(
            system,
            prompt,
            True,
            temperature,
            max_tokens
        )

        try:

            with urlopen(
                self._request(payload),
                timeout=self.timeout
            ) as response:

                for raw_line in response:

                    line = raw_line.decode("utf-8").strip()

                    if not line:
                        continue

                    data = json.loads(line)

                    chunk = data.get("response", "")

                    if chunk:
                        yield chunk

                    if data.get("done"):
                        break

        except HTTPError as error:

            raise ProviderError(
                f"Ollama returned HTTP {error.code}. "
                "Check that the model is available."
            ) from error

        except URLError as error:

            raise ProviderError(
                "Cannot connect to Ollama. Open the Ollama app "
                "and make sure its local service is running."
            ) from error


class GeminiProvider(BaseProvider):
    """
    Hosted generation through the Gemini REST API.

    No SDK is required, which keeps the deployment
    lightweight. The API key is read from the caller
    (which reads environment variables / Streamlit
    secrets) and is never exposed to the browser.
    """

    name = "gemini"

    DEFAULT_BASE = (
        "https://generativelanguage.googleapis.com/v1beta"
    )

    def __init__(
        self,
        model="gemini-3.5-flash-lite",
        api_key=None,
        api_base=None,
        timeout=180
    ):

        self.model = model
        self.api_key = (
            api_key
            if api_key is not None
            else (
                os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY", "")
            )
        )
        self.api_base = (api_base or self.DEFAULT_BASE).rstrip("/")
        self.timeout = timeout

    def _endpoint(self, stream):

        action = (
            "streamGenerateContent"
            if stream else "generateContent"
        )

        params = {"key": self.api_key}

        if stream:
            params["alt"] = "sse"

        return (
            f"{self.api_base}/models/{self.model}:{action}"
            f"?{urlencode(params)}"
        )

    def _payload(
        self,
        system,
        prompt,
        temperature,
        max_tokens
    ):

        return {
            "system_instruction": {
                "parts": [{"text": system}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens
            }
        }

    @staticmethod
    def _text_from_response(data):

        candidates = data.get("candidates") or []

        if not candidates:
            return ""

        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []

        return "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict)
        )

    @staticmethod
    def _error_detail(error):

        try:
            body = error.read().decode("utf-8", "replace")
        except Exception:
            return ""

        try:
            payload = json.loads(body)
            message = payload.get("error", {}).get("message")
            if message:
                return message
        except (ValueError, AttributeError):
            pass

        return body[:300]

    def _check_key(self):

        if not self.api_key:
            raise ProviderError(
                "GEMINI_API_KEY is not set. Add it to your "
                "environment or Streamlit secrets before "
                "using the gemini provider."
            )

    def generate(
        self,
        system,
        prompt,
        temperature=0.1,
        max_tokens=1024
    ):

        self._check_key()

        payload = self._payload(
            system,
            prompt,
            temperature,
            max_tokens
        )

        request = Request(
            self._endpoint(stream=False),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:

            with urlopen(
                request,
                timeout=self.timeout
            ) as response:

                data = json.loads(
                    response.read().decode("utf-8")
                )

        except HTTPError as error:

            detail = self._error_detail(error)

            if error.code == 429:
                raise ProviderError(
                    "Gemini rate limit or quota reached. "
                    "Wait a moment or upgrade the API plan. "
                    f"({detail})"
                ) from error

            raise ProviderError(
                f"Gemini API returned HTTP {error.code}: "
                f"{detail}"
            ) from error

        except URLError as error:

            raise ProviderError(
                "Cannot reach the Gemini API. Check the "
                "server's internet connection and the "
                "GEMINI_API_KEY value."
            ) from error

        text = self._text_from_response(data)

        if not text:

            feedback = data.get("promptFeedback") or {}
            reason = feedback.get("blockReason")

            if reason:
                raise ProviderError(
                    f"Gemini blocked the response ({reason}). "
                    "Try rephrasing the question."
                )

            raise ProviderError(
                "Gemini returned an empty response."
            )

        return text.strip()

    def generate_stream(
        self,
        system,
        prompt,
        temperature=0.1,
        max_tokens=1024
    ):

        self._check_key()

        payload = self._payload(
            system,
            prompt,
            temperature,
            max_tokens
        )

        request = Request(
            self._endpoint(stream=True),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream"
            },
            method="POST"
        )

        try:

            with urlopen(
                request,
                timeout=self.timeout
            ) as response:

                for raw_line in response:

                    line = raw_line.decode(
                        "utf-8", "replace"
                    ).strip()

                    if not line.startswith("data:"):
                        continue

                    data_text = line[len("data:"):].strip()

                    if not data_text or data_text == "[DONE]":
                        continue

                    try:
                        data = json.loads(data_text)
                    except ValueError:
                        continue

                    chunk = self._text_from_response(data)

                    if chunk:
                        yield chunk

        except HTTPError as error:

            detail = self._error_detail(error)

            if error.code == 429:
                raise ProviderError(
                    "Gemini rate limit or quota reached. "
                    "Wait a moment or upgrade the API plan. "
                    f"({detail})"
                ) from error

            raise ProviderError(
                f"Gemini API returned HTTP {error.code}: "
                f"{detail}"
            ) from error

        except URLError as error:

            raise ProviderError(
                "Cannot reach the Gemini API. Check the "
                "server's internet connection and the "
                "GEMINI_API_KEY value."
            ) from error
