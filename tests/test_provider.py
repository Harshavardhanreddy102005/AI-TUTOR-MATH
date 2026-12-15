import httpx

from backend.app import ProviderClient, ZAIClient


def test_retry_after_seconds_is_honoured_and_bounded():
    provider = ProviderClient()
    provider.retry_max_seconds = 20.0
    assert provider._retry_delay(httpx.Response(429, headers={"Retry-After": "7"}), 0) == 7.0
    assert provider._retry_delay(httpx.Response(429, headers={"Retry-After": "100"}), 0) == 20.0


def test_exponential_backoff_is_bounded_without_retry_after():
    provider = ProviderClient()
    provider.retry_base_seconds = 1.0
    provider.retry_max_seconds = 20.0
    assert provider._retry_delay(httpx.Response(503), 0) == 1.0
    assert provider._retry_delay(httpx.Response(503), 1) == 2.0
    assert provider._retry_delay(httpx.Response(503), 8) == 20.0


def test_zai_safe_rate_limit_error_is_bounded():
    class RateLimitError(Exception):
        status_code = 429
        response = httpx.Response(429, headers={"Retry-After": "1"})

    class Completions:
        def __init__(self):
            self.calls = 0

        async def create(self, **kwargs):
            self.calls += 1
            raise RateLimitError("rate limited")

    class Chat:
        def __init__(self, completions):
            self.completions = completions

    class FakeClient:
        def __init__(self, completions):
            self.chat = Chat(completions)

    import asyncio

    client = ZAIClient()
    client.api_key = "test-only-key"
    client.max_retries = 2
    client.retry_base_seconds = 0
    client.retry_max_seconds = 0
    completions = Completions()
    client._client = lambda: FakeClient(completions)
    try:
        asyncio.run(client.chat([{"role": "user", "content": "test"}]))
    except RateLimitError:
        pass
    assert completions.calls == 3
    assert client.last_request_error == "HTTP 429 from Z.AI after 3 attempt(s)"
