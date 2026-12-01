# Getting started

## Install

lattice needs Python 3.11 or newer.

<!-- docs-test: skip -->
```bash
pip install lattice-polars        # or: uv add lattice-polars
```

The distribution is called `lattice-polars` (`lattice` was taken on PyPI);
the package you import is `lattice`. It brings five dependencies:
`polars`, `pydantic` and `httpx` for the core, `numpy` and `usearch` for
[similarity joins](guides/similarity-joins.md).

From a checkout, for development:

<!-- docs-test: skip -->
```bash
git clone https://github.com/muratcanozdemir/lattice && cd lattice
uv sync --group dev
```

## Get an endpoint

lattice talks to anything that serves the OpenAI chat completions API,
`POST /v1/chat/completions`. Two common setups:

**A local model with llama.cpp.** CPU-only works; no GPU or API key needed.

<!-- docs-test: skip -->
```bash
llama-server -m ./models/your-model.gguf --host 0.0.0.0 --port 8080
```

**A hosted provider.** Use its base URL and key, for example
`https://api.openai.com` with `sk-...`. vLLM, Ollama
(`http://localhost:11434`) and LiteLLM work the same way.

[Structured extraction](guides/extraction.md) asks for JSON with a
`json_schema` `response_format`. OpenAI supports it, and llama.cpp and
vLLM do with grammar-constrained decoding; on a server that ignores it,
validation retries still catch malformed answers, just less often
avoided.

## A first call

```python
import asyncio
from lattice import ClientConfig, LLMClient

async def main():
    config = ClientConfig(
        base_url="http://localhost:8080",
        model="local",          # llama.cpp ignores the model name; hosted providers need it
        api_key=None,           # no key for a local server
        rpm=600,                # your own server: limits only protect it from overload
        tpm=1_000_000,
        max_concurrency=4,      # about the number of requests your server runs in parallel
        timeout_seconds=120,    # CPU inference is slower than a hosted GPU endpoint
    )
    async with LLMClient(config) as client:
        result = await client.acomplete(
            [{"role": "user", "content": "Summarize: the quick brown fox jumps over the lazy dog."}]
        )
        print(result.text)
        print(result.usage)   # tokens as reported by the server

asyncio.run(main())
```

For a hosted provider, change the configuration:

```python
from lattice import ClientConfig

config = ClientConfig(
    base_url="https://api.openai.com",
    api_key="sk-...",
    model="gpt-4o-mini",
    rpm=500,                    # your account's limits
    tpm=200_000,
    # USD per 1K prompt / completion tokens, for cost tracking:
    # gpt-4o-mini's $0.15 / $0.60 per million
    price_per_1k=(0.00015, 0.0006),
)
```

## A first extraction over a DataFrame

```python
import polars as pl
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, semantic_extract

class Contact(BaseModel):
    name: str
    email: str | None

emails = pl.DataFrame({"body": [
    "Hi, it's Ana Silva (ana@example.com), following up on the quote.",
    "Thanks! - Ben",
]})

client = LLMClient(ClientConfig(base_url="http://localhost:8080", model="local"))
contacts = semantic_extract(
    emails,
    text_column="body",
    output_column="contact",
    client=client,
    schema=Contact,
    prompt_template="Who wrote this email, and what is their address if given?\n\n{text}",
    failure_mode=FailureMode.NONE,   # a row without a valid answer gets nulls
)
print(contacts.unnest("contact"))
```

`failure_mode` has no default on purpose: decide whether a row the model
can't answer should stop the run (`FailureMode.RAISE`) or come back as
nulls (`FailureMode.NONE`). See [Structured extraction](guides/extraction.md).

## Next

- [The client](guides/client.md): rate limits, retries, cost, reusing a client.
- [Examples](examples.md): complete scripts to copy.
