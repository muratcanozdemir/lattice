"""One LLMClient across event loops, against a real local HTTP server:
respx replaces the transport, which would hide connection-pool problems."""

import asyncio
import gc
import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import polars as pl
import pytest
from pydantic import BaseModel

from lattice import ClientConfig, FailureMode, LLMClient, semantic_extract


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, so connections are pooled

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps(
            {
                "choices": [
                    {"message": {"role": "assistant", "content": '{"label": "x"}'}}
                ]
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


class Label(BaseModel):
    label: str


def _client(url: str) -> LLMClient:
    return LLMClient(ClientConfig(base_url=url, max_retries=0, rpm=600))


def test_one_client_serves_several_sync_semantic_extract_calls(server_url, caplog):
    client = _client(server_url)
    df = pl.DataFrame({"text": ["a", "b", "c"]})
    for _ in range(3):
        out = semantic_extract(
            df,
            text_column="text",
            output_column="out",
            client=client,
            schema=Label,
            prompt_template="{text}",
            failure_mode=FailureMode.RAISE,
        )
        assert out["out"].struct.field("label").to_list() == ["x", "x", "x"]
        # each call released its loop's connections
        assert client._http is None
    assert "could not be closed" not in caplog.text


def test_one_client_across_successive_asyncio_runs(server_url, caplog):
    client = _client(server_url)

    async def ask() -> str:
        async with client:  # releases the connections before the loop ends
            result = await client.acomplete([{"role": "user", "content": "hi"}])
        return result.text

    assert [asyncio.run(ask()) for _ in range(3)] == ['{"label": "x"}'] * 3
    assert "could not be closed" not in caplog.text


def test_rate_limit_budget_carries_over_to_the_next_loop(server_url):
    client = _client(server_url)

    async def ask() -> None:
        async with client:
            await client.acomplete([{"role": "user", "content": "hi"}])

    asyncio.run(ask())
    asyncio.run(ask())
    # rpm=600: two requests taken; a fresh bucket per loop would show 599
    assert client._rpm_bucket._tokens == pytest.approx(598, abs=0.5)


def test_two_running_loops_cannot_share_a_client(server_url):
    client = _client(server_url)
    other = asyncio.new_event_loop()
    thread = threading.Thread(target=other.run_forever, daemon=True)
    thread.start()
    try:

        async def ask() -> None:
            await client.acomplete([{"role": "user", "content": "hi"}])

        asyncio.run_coroutine_threadsafe(ask(), other).result(timeout=10)
        with pytest.raises(RuntimeError, match="another event loop"):
            asyncio.run(ask())
    finally:
        asyncio.run_coroutine_threadsafe(client.aclose(), other).result(timeout=10)
        other.call_soon_threadsafe(other.stop)
        thread.join(timeout=10)
        other.close()


@pytest.mark.filterwarnings("ignore::ResourceWarning")
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_a_loop_that_ends_without_aclose_is_warned_about(server_url, caplog):
    client = _client(server_url)

    async def ask_and_forget() -> None:
        await client.acomplete([{"role": "user", "content": "hi"}])

    asyncio.run(ask_and_forget())
    with caplog.at_level(logging.WARNING, logger="lattice"):
        asyncio.run(ask_and_forget())  # still works, on new connections
    assert "ended without aclose(): its connections could not be closed" in caplog.text

    async def close() -> None:
        await client.aclose()

    asyncio.run(close())
    gc.collect()  # the abandoned sockets are reclaimed here, warnings ignored


def test_aclose_from_another_running_loop_is_refused(server_url):
    client = _client(server_url)
    other = asyncio.new_event_loop()
    thread = threading.Thread(target=other.run_forever, daemon=True)
    thread.start()
    try:

        async def ask() -> None:
            await client.acomplete([{"role": "user", "content": "hi"}])

        asyncio.run_coroutine_threadsafe(ask(), other).result(timeout=10)
        with pytest.raises(RuntimeError, match="close it from that loop"):
            asyncio.run(client.aclose())
    finally:
        asyncio.run_coroutine_threadsafe(client.aclose(), other).result(timeout=10)
        other.call_soon_threadsafe(other.stop)
        thread.join(timeout=10)
        other.close()
