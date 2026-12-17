"""Token accounting that survives a provider change.

The trap this module exists for: providers disagree about whether the headline
input number already contains the cached tokens.

* OpenAI reports ``prompt_tokens`` **inclusive** of
  ``prompt_tokens_details.cached_tokens``. Cache writes are reported beside
  it as ``cache_write_tokens`` where the model prices them.
* Anthropic reports ``input_tokens`` **exclusive** of both
  ``cache_read_input_tokens`` and ``cache_creation_input_tokens``.
* Gemini reports ``promptTokenCount`` inclusive of ``cachedContentTokenCount``,
  and reports ``thoughtsTokenCount`` separately even though it bills at the
  output rate.

Add the cache columns to the headline number on OpenAI and you double count.
Fail to add them on Anthropic and you under-report, which is worse, because it
makes a cached run look cheaper than it was and the error only shows up on the
invoice.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Usage:
    """Normalised usage for one model call.

    ``input_tokens`` is always the fully inclusive count: everything the
    provider charged as input, cache reads and cache writes included.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    calls: int = 0
    raw: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def uncached_input_tokens(self) -> int:
        """Input the provider actually processed fresh this call.

        Cache *writes* are fresh work — the provider read those tokens for the
        first time and stored them — so they are inside this figure. Only the
        reads come out. See :attr:`base_rate_input_tokens` for the billing
        question, which is a different one.
        """
        return max(0, self.input_tokens - self.cache_read_tokens)

    @property
    def base_rate_input_tokens(self) -> int:
        """Input charged at the plain input rate, and at no other rate.

        Both cache columns come out of the headline figure here, because each
        carries its own line in :meth:`cost`. This is not the same number as
        :attr:`uncached_input_tokens`, and conflating them was a real bug: cost
        used the fresh-work figure, which still contains the cache writes, and
        then added the writes again at the write rate. On a cache-creating turn
        that over-reported by about 15% — in the module whose entire argument
        is that this accounting must not quietly lie to you.
        """
        return max(0, self.input_tokens - self.cache_read_tokens - self.cache_write_tokens)

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            calls=self.calls + other.calls,
        )

    def cost(self, pricing: Pricing) -> float:
        """Dollar cost for this usage under the given pricing.

        Reasoning tokens are not added separately because every provider that
        reports them already counts them inside the output total. Adding them
        again is the second most common billing bug after the cache one.
        """
        return (
            self.base_rate_input_tokens * pricing.input_per_token
            + self.cache_read_tokens * pricing.cache_read_per_token
            + self.cache_write_tokens * pricing.cache_write_per_token
            + self.output_tokens * pricing.output_per_token
        )


@dataclass(frozen=True)
class Pricing:
    """Per-token prices. Divide the usual per-million figure by 1e6."""

    input_per_token: float = 0.0
    output_per_token: float = 0.0
    cache_read_per_token: float = 0.0
    cache_write_per_token: float = 0.0

    @classmethod
    def per_million(
        cls,
        input_: float = 0.0,
        output: float = 0.0,
        cache_read: float = 0.0,
        cache_write: float = 0.0,
    ) -> Pricing:
        return cls(input_ / 1e6, output / 1e6, cache_read / 1e6, cache_write / 1e6)



def extract_usage(payload: dict, provider: str) -> Usage:
    """Pull a :class:`Usage` out of a raw provider response."""
    if provider in ("openai", "openrouter"):
        return _openai_like(payload)
    if provider == "anthropic":
        return _anthropic(payload)
    if provider == "gemini":
        return _gemini(payload)
    raise ValueError(f"no usage extractor for provider {provider!r}")


def _openai_like(payload: dict) -> Usage:
    u = payload.get("usage") or {}
    # Responses API uses input_tokens/output_tokens, chat completions uses
    # prompt_tokens/completion_tokens. OpenRouter passes through either.
    input_tokens = u.get("input_tokens", u.get("prompt_tokens", 0)) or 0
    output_tokens = u.get("output_tokens", u.get("completion_tokens", 0)) or 0
    details = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    out_details = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
    return Usage(
        # already inclusive of cached_tokens, so it is used as-is
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=details.get("cached_tokens", 0) or 0,
        # Reported only for models with a cache-write price. Without it a
        # cache-creating turn is costed at the plain input rate.
        cache_write_tokens=details.get("cache_write_tokens", 0) or 0,
        reasoning_tokens=out_details.get("reasoning_tokens", 0) or 0,
        calls=1,
        raw=u,
    )


def _anthropic(payload: dict) -> Usage:
    u = payload.get("usage") or {}
    base = u.get("input_tokens", 0) or 0
    read = u.get("cache_read_input_tokens", 0) or 0
    write = u.get("cache_creation_input_tokens", 0) or 0
    return Usage(
        # base excludes both cache columns, so they are added back in
        input_tokens=base + read + write,
        output_tokens=u.get("output_tokens", 0) or 0,
        cache_read_tokens=read,
        cache_write_tokens=write,
        calls=1,
        raw=u,
    )


def _gemini(payload: dict) -> Usage:
    u = payload.get("usageMetadata") or {}
    thoughts = u.get("thoughtsTokenCount", 0) or 0
    candidates = u.get("candidatesTokenCount", 0) or 0
    return Usage(
        input_tokens=u.get("promptTokenCount", 0) or 0,
        # thoughts bill at the output rate but are reported outside the
        # candidate count, so they are folded in here rather than lost
        output_tokens=candidates + thoughts,
        cache_read_tokens=u.get("cachedContentTokenCount", 0) or 0,
        reasoning_tokens=thoughts,
        calls=1,
        raw=u,
    )
