"""A thin OpenRouter client.

Deliberately thin. The value of this package is the normalisation, not the HTTP,
and a fat client is the part that rots when a provider changes a header.

The one opinion it does hold: a transport failure is never a model failure.
Anything that stops the request reaching a model, or stops a response being
parsed, raises :class:`TransportError`. Anything the model itself did wrong
comes back as an ordinary result the caller can score.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass

import httpx

from .schema import TransportError

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

FREE_ONLY = {"prompt": 0, "completion": 0, "request": 0, "image": 0}
"""A price ceiling of zero: the provider refuses rather than charges.

Not a preference among providers — a refusal. Every other guard against
spending is a check somebody wrote and could get wrong; this one is enforced on
the other side of the network by the party doing the billing.
"""

# Retried because they are worth retrying. 429 is included because OpenRouter's
# free pool throttles under load rather than failing outright, and a run
# abandoned on a transient 429 is a wasted attempt, not a model signal.
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


@dataclass
class OpenRouterClient:
    api_key: str | None = None
    base_url: str = OPENROUTER_URL
    timeout: float = 120.0
    max_retries: int = 3
    referer: str | None = None
    title: str | None = None

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise TransportError("OPENROUTER_API_KEY is not set")

    @property
    def headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        # OpenRouter attributes free-tier usage to these, and sending them
        # keeps a public demo from looking like an anonymous scraper.
        if self.referer:
            headers["HTTP-Referer"] = self.referer
        if self.title:
            headers["X-Title"] = self.title
        return headers

    async def complete(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        client: httpx.AsyncClient | None = None,
        max_price: dict | None = None,
    ) -> dict:
        """One completion.

        ``max_price`` is a hard ceiling the *provider* enforces, in dollars per
        million tokens — pass :data:`FREE_ONLY` to make a request that cannot
        cost anything. It is worth understanding why that is different from
        checking a model list: a ceiling is refused rather than billed, so it
        holds even when the caller's idea of which models are free is out of
        date, which it eventually always is. A model id ending in ``:free``
        today can be a paid endpoint next month and nothing announces it.
        """
        body: dict = {"model": model, "messages": messages, "temperature": temperature}
        if tools:
            body["tools"] = tools
        if max_tokens:
            body["max_tokens"] = max_tokens
        if max_price is not None:
            body["provider"] = {"max_price": max_price}

        owns_client = client is None
        client = client or httpx.AsyncClient(timeout=self.timeout)
        try:
            last: Exception | None = None
            for attempt in range(self.max_retries):
                try:
                    response = await client.post(
                        self.base_url, headers=self.headers, json=body
                    )
                except httpx.HTTPError as exc:
                    last = TransportError(f"request failed: {exc}")
                else:
                    if response.status_code in RETRY_STATUS:
                        last = TransportError(
                            f"{response.status_code} from provider: {response.text[:300]}"
                        )
                    elif response.status_code >= 400:
                        raise TransportError(
                            f"{response.status_code} from provider: {response.text[:300]}"
                        )
                    else:
                        try:
                            payload = response.json()
                        except json.JSONDecodeError as exc:
                            raise TransportError(f"non-JSON response: {exc}") from exc
                        # OpenRouter reports upstream provider failures inside a
                        # 200 body. Without this check they read as a model that
                        # simply said nothing.
                        if not isinstance(payload, dict):
                            # Valid JSON that is not a response object: a proxy's
                            # error list, a bare string. Still the transport's
                            # failure, and it must not surface as AttributeError.
                            raise TransportError(
                                f"response is not a JSON object: {str(payload)[:300]}"
                            )
                        if isinstance(payload.get("error"), dict):
                            raise TransportError(
                                f"upstream error: {payload['error'].get('message')}"
                            )
                        return payload

                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2**attempt)
            raise last or TransportError("exhausted retries")
        finally:
            if owns_client:
                await client.aclose()
