from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, Optional

import httpx

from schemalens.errors import ProviderError


def _retry_delay_seconds(response: httpx.Response, attempt: int) -> float:
    """Return provider-directed backoff with a bounded exponential fallback."""
    retry_after = response.headers.get("retry-after", "").strip()
    try:
        if retry_after:
            return min(max(float(retry_after) + 1.0, 0.5), 180.0)
    except ValueError:
        pass

    match = re.search(
        r"try\s+again\s+in\s+(?:(\d+)m)?\s*([0-9]+(?:\.[0-9]+)?)s",
        response.text,
        flags=re.IGNORECASE,
    )
    if match:
        minutes = float(match.group(1) or 0)
        seconds = minutes * 60 + float(match.group(2))
        return min(max(seconds + 1.0, 0.5), 180.0)
    return min(0.5 * (2 ** (attempt - 1)), 8.0)


async def post_json_with_retries(
    url: str,
    *,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: int,
    provider_name: str,
) -> Dict[str, Any]:
    last_error: Optional[Exception] = None
    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(1, 6):
            try:
                response = await client.post(url, headers=headers, json=payload)
                if response.status_code == 429 and attempt < 5:
                    await asyncio.sleep(_retry_delay_seconds(response, attempt))
                    continue
                if response.status_code >= 500 and attempt < 3:
                    await asyncio.sleep(_retry_delay_seconds(response, attempt))
                    continue
                response.raise_for_status()
                value = response.json()
                if not isinstance(value, dict):
                    raise ProviderError(
                        f"{provider_name} returned a non-object JSON response"
                    )
                return value
            except (httpx.HTTPError, ValueError, ProviderError) as exc:
                last_error = exc
                if attempt < 3 and isinstance(
                    exc, (httpx.TimeoutException, httpx.NetworkError)
                ):
                    await asyncio.sleep(0.5 * (2 ** (attempt - 1)))
                    continue
                break
    if isinstance(last_error, httpx.HTTPStatusError):
        status = last_error.response.status_code
        detail = last_error.response.text[:500]
        raise ProviderError(
            f"{provider_name} API returned HTTP {status}: {detail}"
        ) from last_error
    raise ProviderError(f"{provider_name} request failed: {last_error}") from last_error
