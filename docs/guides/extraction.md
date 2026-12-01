# Structured extraction

`extract` turns one prompt into one validated instance of a
[Pydantic](https://docs.pydantic.dev) model.

```python
import asyncio
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, extract

class Preference(BaseModel):
    category: str
    value: str

async def main():
    async with LLMClient(ClientConfig(base_url="http://localhost:8080", model="local")) as client:
        preference = await extract(
            client,
            prompt="Extract the dietary preference from: I haven't eaten meat in years.",
            schema=Preference,
            failure_mode=FailureMode.RAISE,
        )
    print(preference)
    assert isinstance(preference, Preference)

asyncio.run(main())
```

## How it works

1. The request carries the schema as an OpenAI structured-outputs
   `response_format` (`{"type": "json_schema", …, "strict": true}`).
   Servers with schema-constrained decoding (OpenAI; llama.cpp and vLLM
   with grammars) can then only produce matching JSON; others usually
   ignore the field.
2. The answer is parsed as JSON — after stripping a Markdown code fence
   (```` ```json ````, any case, or none) that some models add anyway — and
   validated with the model's `model_validate`. Pydantic's usual coercion
   applies: `"3"` is accepted for an `int`.
3. If parsing or validation fails, the model is asked again: the
   conversation gets its previous answer and the validation error, with a
   request for valid JSON only. This repeats up to
   `max_validation_retries` times (default 2, so 3 attempts in all).

Validation retries are separate from the [client's retries](client.md#retries-and-retry-after):
those handle the endpoint failing, these the model answering badly.

## When the model never gets it right: `FailureMode`

There is no default. Every call says what should happen once the
validation retries are spent:

| | returns | use it when |
|---|---|---|
| `FailureMode.RAISE` | the instance, or raises `ExtractionError` | the result feeds a decision: fail closed |
| `FailureMode.NONE` | the instance or `None` | best-effort enrichment over noisy data, where a gap is acceptable and you check for it |

`ExtractionError` carries the last answer and the last validation error,
so you can see what the model was doing:

```python
import asyncio
from pydantic import BaseModel
from lattice import ClientConfig, ExtractionError, FailureMode, LLMClient, extract

class Total(BaseModel):
    amount: float
    currency: str

async def main():
    async with LLMClient(ClientConfig(base_url="http://localhost:8080", model="local")) as client:
        try:
            return await extract(
                client,
                prompt="Total due: EUR 308.50",
                schema=Total,
                failure_mode=FailureMode.RAISE,
            )
        except ExtractionError as exc:
            print(exc)                   # "extraction failed validation after 3 attempts"
            print(exc.last_response)     # what the model said last
            print(exc.last_error)        # why it didn't validate
            raise

print(asyncio.run(main()))
```

`FailureMode` only covers bad answers. If the endpoint itself fails, the
client's `LLMError` propagates in either mode — it is never turned into
`None`, since the client has already retried it.

## Options

| Parameter | Default | |
|---|---|---|
| `prompt` | *(required)* | the user message |
| `schema` | *(required)* | a Pydantic `BaseModel` subclass |
| `failure_mode` | *(required)* | `FailureMode.RAISE` or `FailureMode.NONE` |
| `max_validation_retries` | `2` | extra attempts after a bad answer; 0 for one attempt only. Negative raises `ValueError`. |
| `temperature` | `0.0` | sampling temperature, for every attempt |
| `system_prompt` | `None` | a system message before the prompt |

## Writing schemas and prompts

- Name fields for what they mean and add a comment or `Field(description=…)`:
  the schema is all the model sees of your intent besides the prompt.
- Make a field optional (`str | None`) when the source may not contain it,
  rather than forcing the model to invent a value.
- For a choice from a fixed set, `Literal["low", "medium", "high"]`
  constrains the answer and fails validation otherwise.
- Keep the prompt about the task and the input; the JSON format is
  already requested by the `response_format`. A `system_prompt` such as
  "Answer with JSON only" helps servers that ignore it.

To run extraction over a column of a DataFrame, see [DataFrames](dataframes.md).
