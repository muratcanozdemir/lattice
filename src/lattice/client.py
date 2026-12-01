"""Async client for OpenAI-compatible chat completion and embedding endpoints.

Works unmodified against llama.cpp's llama-server, vLLM, OpenAI, or any
other server implementing POST /v1/chat/completions (and, for aembed,
POST /v1/embeddings) with the standard request/response shapes. No
provider-specific branching.

Rate limiting is two independent buckets (requests/min, tokens/min) rather
than a single combined limiter, because providers enforce both
independently and hitting either one returns a 429. Every HTTP attempt,
retries included, takes a request from the rpm bucket: the provider counts
each one.

Token-per-minute accounting is necessarily approximate before a response
arrives: prompt tokens are estimated from the prompt's length and reserved
up front, then the bucket is reconciled against actual usage once the
response lands. The estimate starts at 4 characters per token and learns
the real ratio from the prompt token counts the server reports for
prompts of 400 characters or more (shorter ones are dominated by the chat
template's own tokens), so it follows the model's tokenizer and the text
(code, non-English text and JSON run well under 4). It is not exact, and is not meant to be. A call
that fails without a completion gives its whole reservation back.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from lattice.metrics import MetricsCollector

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 30.0
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Seconds the server asked us to wait, from a Retry-After header in
    either form (delta-seconds or HTTP-date). None if absent or unparseable;
    a date in the past means 0."""
    value = response.headers.get("retry-after")
    if value is None:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - datetime.now(UTC)).total_seconds()
    if seconds != seconds:  # NaN
        return None
    return max(0.0, seconds)


def _describe(exc: BaseException | None) -> str:
    """Short reason for a failed attempt: the status code, or the error type."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__ if exc is not None else "unknown error"


# The token estimate's starting ratio, and the range it may learn within:
# outside it, a reported count is more likely wrong than the text unusual.
_DEFAULT_CHARS_PER_TOKEN = 4.0
_MIN_CHARS_PER_TOKEN = 0.5
_MAX_CHARS_PER_TOKEN = 10.0
# How far one response moves the learned ratio: enough to adapt within a
# few calls, little enough that one odd prompt doesn't swing it.
_LEARNING_RATE = 0.3
# Only prompts at least this long teach the ratio. prompt_tokens includes
# the chat template (Qwen2.5's adds 29 tokens to every call), which swamps
# a short prompt: 7 characters measured as 0.22 characters a token, and a
# run of short prompts would leave long ones reserving 10x their tokens.
_MIN_LEARNING_CHARS = 400


def _estimate_tokens(
    text: str, chars_per_token: float = _DEFAULT_CHARS_PER_TOKEN
) -> int:
    """Tokens a text is expected to take. Reserved capacity only, never billed."""
    return max(1, math.ceil(len(text) / chars_per_token))


class _TokenBucket:
    """Continuous-refill token bucket. capacity == per-minute limit."""

    def __init__(self, capacity: float, name: str = "bucket") -> None:
        self.name = name
        self.capacity = capacity
        self._tokens = capacity
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(
            self.capacity, self._tokens + elapsed * (self.capacity / 60.0)
        )
        self._last_refill = now

    async def acquire(self, amount: float) -> None:
        if amount > self.capacity:
            # Can't ever satisfy this from a bucket this size; don't deadlock,
            # just let it through. Caller's estimate was wrong or limit is too low.
            logger.warning(
                "request needs %.0f %s, more than the whole limit of %.0f per "
                "minute: sending it without throttling",
                amount,
                self.name,
                self.capacity,
            )
            return
        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= amount:
                    self._tokens -= amount
                    return
                deficit = amount - self._tokens
                wait = deficit / (self.capacity / 60.0)
            logger.debug("rate limit: waiting %.2fs for %s capacity", wait, self.name)
            await asyncio.sleep(wait)

    def new_lock(self) -> None:
        """A fresh lock for a new event loop; the level carries over."""
        self._lock = asyncio.Lock()

    def adjust(self, delta: float) -> None:
        """Reconcile a prior reservation against actual usage. delta can be negative."""
        self._tokens = max(0.0, min(self.capacity, self._tokens - delta))


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float | None = None


@dataclass
class ChatResult:
    text: str
    usage: Usage
    model: str
    raw: dict[str, Any] = field(repr=False)


@dataclass
class EmbeddingResult:
    """One vector per input text, in the order of the inputs."""

    vectors: list[list[float]]
    usage: Usage
    model: str
    raw: dict[str, Any] = field(repr=False)


class LLMError(Exception):
    """Raised when a request exhausts retries or fails non-retryably."""


@dataclass
class ClientConfig:
    base_url: str
    api_key: str | None = None
    model: str = ""
    rpm: float = 60.0
    tpm: float = 60_000.0
    max_concurrency: int = 8
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = 3
    backoff_base_seconds: float = 1.0
    # A retryable response's Retry-After header is honoured up to this many
    # seconds; asking for longer fails the call instead of waiting.
    max_retry_after_seconds: float = 60.0
    # USD per 1K tokens, (prompt, completion). None disables cost tracking.
    price_per_1k: tuple[float, float] | None = None
    # The model aembed() asks for; "" uses `model`.
    embedding_model: str = ""
    # USD per 1K input tokens for embeddings. None: no cost for them.
    embedding_price_per_1k: float | None = None

    def __post_init__(self) -> None:
        """Reject settings that would otherwise misbehave quietly:
        max_concurrency=0 blocks every call forever, and rpm/tpm <= 0
        would switch rate limiting off rather than mean "no requests"."""
        if not self.base_url:
            raise ValueError("base_url must not be empty")
        for name in ("rpm", "tpm", "timeout_seconds"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if self.max_concurrency < 1:
            raise ValueError(
                f"max_concurrency must be >= 1, got {self.max_concurrency}"
            )
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        for name in ("backoff_base_seconds", "max_retry_after_seconds"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.price_per_1k is not None and not all(
            price >= 0 for price in self.price_per_1k
        ):
            raise ValueError(f"price_per_1k must be >= 0, got {self.price_per_1k}")
        if self.embedding_price_per_1k is not None and not (
            self.embedding_price_per_1k >= 0
        ):
            raise ValueError(
                f"embedding_price_per_1k must be >= 0, "
                f"got {self.embedding_price_per_1k}"
            )


class LLMClient:
    """Async chat-completion and embedding client. One instance per provider.

    `aclose()` (or leaving `async with`) releases the client's connections;
    the client stays usable and reconnects on its next call. So one client
    can serve several event loops one after another - several sync
    semantic_extract() calls, say, each of which runs its own asyncio.run
    and releases the connections when it ends - keeping its rate-limit
    budgets across them. It can't be shared by two loops running at once.
    """

    def __init__(
        self, config: ClientConfig, *, metrics: MetricsCollector | None = None
    ) -> None:
        self.config = config
        self.metrics = metrics
        self._rpm_bucket = _TokenBucket(config.rpm, name="requests")
        self._tpm_bucket = _TokenBucket(config.tpm, name="tokens")
        self._semaphore = asyncio.Semaphore(config.max_concurrency)
        # The connection pool, opened on first use, and the loop it, the
        # semaphore and the bucket locks belong to.
        self._http: httpx.AsyncClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        # Learned from reported prompt token counts; see the module docstring.
        self._chars_per_token = _DEFAULT_CHARS_PER_TOKEN

    def _learn_chars_per_token(self, chars: int, prompt_tokens: int) -> None:
        """Move the estimate towards a prompt's actual characters per token."""
        if chars < _MIN_LEARNING_CHARS or prompt_tokens <= 0:
            return
        observed = min(
            _MAX_CHARS_PER_TOKEN, max(_MIN_CHARS_PER_TOKEN, chars / prompt_tokens)
        )
        self._chars_per_token += _LEARNING_RATE * (observed - self._chars_per_token)

    def _connection(self) -> httpx.AsyncClient:
        """The connection pool for the running loop, opening one if needed."""
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            if self._loop is not None and self._loop.is_running():
                raise RuntimeError(
                    "this LLMClient is in use by another event loop that is "
                    "still running; create one client per event loop"
                )
            if self._http is not None:
                logger.warning(
                    "the event loop this client last ran on ended without "
                    "aclose(): its connections could not be closed"
                )
                self._http = None
            # semaphores and locks are tied to the loop they are used on
            self._semaphore = asyncio.Semaphore(self.config.max_concurrency)
            self._rpm_bucket.new_lock()
            self._tpm_bucket.new_lock()
            self._loop = loop
        if self._http is None:
            headers = {"Content-Type": "application/json"}
            if self.config.api_key:
                headers["Authorization"] = f"Bearer {self.config.api_key}"
            self._http = httpx.AsyncClient(
                base_url=self.config.base_url.rstrip("/"),
                headers=headers,
                timeout=self.config.timeout_seconds,
            )
        return self._http

    async def aclose(self) -> None:
        """Close the client's connections. The client remains usable: its
        next call opens new ones."""
        if self._http is None:
            return
        if self._loop is not asyncio.get_running_loop():
            if self._loop is not None and self._loop.is_running():
                raise RuntimeError(
                    "this LLMClient's connections belong to another event "
                    "loop that is still running; close it from that loop"
                )
            # opened on a loop that has ended: nothing can close them now
            self._http = None
            return
        http, self._http = self._http, None
        await http.aclose()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def acomplete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResult:
        http = self._connection()
        # content may be None (an assistant turn with only tool calls) or a
        # list of parts; it only feeds the token estimate here.
        prompt_text = " ".join(str(m.get("content") or "") for m in messages)
        reserved = float(
            _estimate_tokens(prompt_text, self._chars_per_token) + (max_tokens or 512)
        )

        # rpm is taken per attempt, in _request_with_retry: every retry is
        # a request the provider counts.
        await self._tpm_bucket.acquire(reserved)

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [dict(m) for m in messages],
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        try:
            async with self._semaphore:
                data = await self._request_with_retry(
                    http, "/v1/chat/completions", payload
                )
        except asyncio.CancelledError:
            # Cancelled before a completion came back (waiting for a slot,
            # mid-request or mid-backoff): not a failed call, but the
            # reserved tokens were never used either.
            self._tpm_bucket.adjust(-reserved)
            raise
        except LLMError:
            # No completion came back, so none of the reserved tokens were
            # used: give them back for other calls.
            self._tpm_bucket.adjust(-reserved)
            if self.metrics is not None:
                await self.metrics.record_failure()
            raise

        try:
            text, model, usage = self._parse_response(data)
        except LLMError:
            if self.metrics is not None:
                await self.metrics.record_failure()
            raise

        if self.config.price_per_1k is not None:
            p_price, c_price = self.config.price_per_1k
            usage.cost_usd = (
                usage.prompt_tokens / 1000 * p_price
                + usage.completion_tokens / 1000 * c_price
            )

        if self.metrics is not None:
            await self.metrics.record_success(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                cost_usd=usage.cost_usd,
            )

        # Reconcile the tpm reservation against what actually happened.
        actual = float(usage.total_tokens) if usage.total_tokens else reserved
        self._tpm_bucket.adjust(actual - reserved)
        self._learn_chars_per_token(len(prompt_text), usage.prompt_tokens)

        return ChatResult(text=text, usage=usage, model=model, raw=data)

    async def aembed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> EmbeddingResult:
        """Embed texts with POST /v1/embeddings, in one request.

        Rate limits, retries, metrics and the event-loop rules are the
        same as for acomplete(). `model` defaults to config.embedding_model,
        else config.model. `dimensions` asks models that support it for
        shorter vectors. Raises LLMError if the endpoint fails or doesn't
        return one vector per text.
        """
        if isinstance(texts, str):
            raise TypeError("texts must be a sequence of strings, not one string")
        texts = list(texts)
        for text in texts:
            if not isinstance(text, str):
                raise TypeError(f"texts must be strings, got {type(text).__name__}")
        if dimensions is not None and dimensions < 1:
            raise ValueError(f"dimensions must be >= 1, got {dimensions}")
        model_name = model or self.config.embedding_model or self.config.model
        if not texts:
            cost = 0.0 if self.config.embedding_price_per_1k is not None else None
            return EmbeddingResult([], Usage(0, 0, 0, cost), model_name, {})

        http = self._connection()
        chars = sum(len(text) for text in texts)
        reserved = float(
            sum(_estimate_tokens(text, self._chars_per_token) for text in texts)
        )
        await self._tpm_bucket.acquire(reserved)

        payload: dict[str, Any] = {"model": model_name, "input": texts}
        if dimensions is not None:
            payload["dimensions"] = dimensions
        if extra_body:
            payload.update(extra_body)

        try:
            async with self._semaphore:
                data = await self._request_with_retry(http, "/v1/embeddings", payload)
            vectors, usage = self._parse_embeddings(data, len(texts))
        except asyncio.CancelledError:
            self._tpm_bucket.adjust(-reserved)
            raise
        except LLMError:
            self._tpm_bucket.adjust(-reserved)
            if self.metrics is not None:
                await self.metrics.record_failure()
            raise

        if self.config.embedding_price_per_1k is not None:
            usage.cost_usd = (
                usage.prompt_tokens / 1000 * self.config.embedding_price_per_1k
            )
        if self.metrics is not None:
            await self.metrics.record_success(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=0,
                total_tokens=usage.total_tokens,
                cost_usd=usage.cost_usd,
            )
        actual = float(usage.total_tokens) if usage.total_tokens else reserved
        self._tpm_bucket.adjust(actual - reserved)
        self._learn_chars_per_token(chars, usage.prompt_tokens)
        return EmbeddingResult(
            vectors=vectors,
            usage=usage,
            model=data.get("model") or model_name,
            raw=data,
        )

    @staticmethod
    def _parse_embeddings(
        data: dict[str, Any], count: int
    ) -> tuple[list[list[float]], Usage]:
        """Vectors in input order, and usage, from a 200 embeddings body."""
        try:
            items = data["data"]
            if not isinstance(items, list):
                raise TypeError("data is not a list")
            # Servers may return items out of order; `index` says whose each is.
            if all(isinstance(item.get("index"), int) for item in items):
                items = sorted(items, key=lambda item: item["index"])
            vectors = [[float(x) for x in item["embedding"]] for item in items]
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise LLMError(f"malformed embeddings response: {data!r:.200}") from exc
        if len(vectors) != count:
            raise LLMError(
                f"asked for {count} embeddings, got {len(vectors)}: {data!r:.200}"
            )
        if any(not vector for vector in vectors):
            raise LLMError("embeddings response contains an empty vector")
        usage_raw = data.get("usage") or {}
        prompt_tokens = usage_raw.get("prompt_tokens") or 0
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=usage_raw.get("total_tokens") or prompt_tokens,
        )
        return vectors, usage

    def _parse_response(self, data: dict[str, Any]) -> tuple[str, str, Usage]:
        """Pull text, model and usage out of a 200 response body.

        Raises LLMError when the body isn't a chat completion (no choices,
        no message, non-string content) rather than leaking KeyError or
        IndexError. Missing or null usage counts are 0: usage is
        informational, not a reason to fail the call.
        """
        try:
            message = data["choices"][0]["message"]
            # `or`, not a .get() default: servers send "content": null for
            # refusals, tool-call-only turns and some truncated replies.
            text = message.get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError(
                f"malformed chat completion response: {data!r:.200}"
            ) from exc
        if not isinstance(text, str):
            raise LLMError(f"message content is not a string: {text!r:.200}")
        usage_raw = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=usage_raw.get("prompt_tokens") or 0,
            completion_tokens=usage_raw.get("completion_tokens") or 0,
            total_tokens=usage_raw.get("total_tokens") or 0,
        )
        return text, data.get("model") or self.config.model, usage

    async def _request_with_retry(
        self, http: httpx.AsyncClient, path: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            retry_after: float | None = None
            await self._rpm_bucket.acquire(1.0)
            try:
                resp = await http.post(path, json=payload)
                if (
                    resp.status_code >= 400
                    and resp.status_code not in RETRYABLE_STATUS_CODES
                ):
                    # Non-retryable client/server error (4xx other than 429, etc).
                    # Fail immediately - retrying a 400 burns the budget for nothing.
                    resp.raise_for_status()
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        f"retryable status {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                try:
                    result = resp.json()
                except ValueError as exc:
                    raise LLMError(
                        f"response body is not JSON: {resp.text[:200]!r}"
                    ) from exc
                if not isinstance(result, dict):
                    raise LLMError(
                        f"response body is not a JSON object: {result!r:.200}"
                    )
                return result
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status is not None and status not in RETRYABLE_STATUS_CODES:
                    raise LLMError(f"non-retryable status {status}: {exc}") from exc
                last_exc = exc
                retry_after = _retry_after_seconds(exc.response)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
            else:
                continue
            if attempt >= self.config.max_retries:
                break
            sleep_for = self.config.backoff_base_seconds * (2**attempt)
            sleep_for += random.uniform(0, sleep_for * 0.1)  # jitter
            if retry_after is not None:
                # The server knows when it will take requests again: never
                # retry sooner than it asked, and don't wait beyond the cap.
                if retry_after > self.config.max_retry_after_seconds:
                    raise LLMError(
                        f"server asked to retry after {retry_after:.0f}s, more "
                        f"than max_retry_after_seconds="
                        f"{self.config.max_retry_after_seconds:g}: {last_exc}"
                    ) from last_exc
                sleep_for = max(sleep_for, retry_after)
            logger.warning(
                "attempt %d of %d failed (%s): retrying in %.1fs%s",
                attempt + 1,
                self.config.max_retries + 1,
                _describe(last_exc),
                sleep_for,
                " as the server asked" if retry_after is not None else "",
            )
            await asyncio.sleep(sleep_for)
        raise LLMError(
            f"request failed after {self.config.max_retries + 1} attempts: {last_exc}"
        ) from last_exc
