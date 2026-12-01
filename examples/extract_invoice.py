"""Pull structured fields out of one document, failing loudly.

    LATTICE_BASE_URL=http://localhost:8080 python examples/extract_invoice.py

`extract` with FailureMode.RAISE: the result is either a validated
`Invoice` or an exception - never a silent None. The two failures are
handled separately: the model never produced valid JSON for the schema
(ExtractionError, with its last answer), or the endpoint itself failed
after the client's retries (LLMError).
"""

import asyncio
import os
import sys

from pydantic import BaseModel

from lattice import (
    ClientConfig,
    ExtractionError,
    FailureMode,
    LLMClient,
    LLMError,
    extract,
)


class Invoice(BaseModel):
    vendor: str
    total: float
    currency: str
    due_date: str | None  # ISO date, if the invoice states one


DOCUMENT = """
ACME Office Supplies Ltd.            Invoice #2024-0117
Bill to: Example GmbH
3 x Toner cartridge   EUR 89.00
1 x Paper, 5 boxes    EUR 41.50
Total due: EUR 308.50 by 15 February 2025
"""


async def main() -> int:
    config = ClientConfig(
        base_url=os.environ.get("LATTICE_BASE_URL", "http://localhost:8080"),
        model=os.environ.get("LATTICE_MODEL", "local"),
        api_key=os.environ.get("LATTICE_API_KEY"),
    )
    async with LLMClient(config) as client:
        try:
            invoice = await extract(
                client,
                system_prompt="You extract invoice data. Answer with JSON only.",
                prompt=f"Extract the invoice fields from:\n{DOCUMENT}",
                schema=Invoice,
                failure_mode=FailureMode.RAISE,
                max_validation_retries=2,
            )
        except ExtractionError as exc:
            print(
                f"no valid invoice: {exc}\nlast answer: {exc.last_response!r}",
                file=sys.stderr,
            )
            return 1
        except LLMError as exc:
            print(f"endpoint failed: {exc}", file=sys.stderr)
            return 2
    print(invoice.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
