import httpx
import pytest

from schemalens.providers.http import _retry_delay_seconds


def test_retry_delay_uses_retry_after_header() -> None:
    response = httpx.Response(429, headers={"retry-after": "3"})

    assert _retry_delay_seconds(response, 1) == 4.0


def test_retry_delay_reads_provider_message() -> None:
    response = httpx.Response(
        429,
        text="Rate limit reached. Please try again in 7.88s.",
    )

    assert _retry_delay_seconds(response, 1) == pytest.approx(8.88)


def test_retry_delay_reads_minutes_and_seconds() -> None:
    response = httpx.Response(429, text="Please try again in 1m2.5s.")

    assert _retry_delay_seconds(response, 1) == pytest.approx(63.5)


def test_retry_delay_has_bounded_exponential_fallback() -> None:
    response = httpx.Response(503, text="Unavailable")

    assert _retry_delay_seconds(response, 10) == 8.0
