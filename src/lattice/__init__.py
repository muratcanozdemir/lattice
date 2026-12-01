import logging

from lattice.client import (
    ChatResult,
    ClientConfig,
    EmbeddingResult,
    LLMClient,
    LLMError,
    Usage,
)
from lattice.extract import ExtractionError, FailureMode, extract
from lattice.metrics import MetricsCollector, PipelineMetrics
from lattice.polars_ext import (
    semantic_embed,
    semantic_embed_async,
    semantic_extract,
    semantic_extract_async,
)
from lattice.sim_join import sim_join
from lattice.snapshot import list_snapshots, read_latest, rollback, write_snapshot

__all__ = [
    "ChatResult",
    "ClientConfig",
    "EmbeddingResult",
    "ExtractionError",
    "FailureMode",
    "LLMClient",
    "LLMError",
    "MetricsCollector",
    "PipelineMetrics",
    "Usage",
    "extract",
    "list_snapshots",
    "read_latest",
    "rollback",
    "semantic_embed",
    "semantic_embed_async",
    "semantic_extract",
    "semantic_extract_async",
    "sim_join",
    "write_snapshot",
]

# A library logs, the application decides where it goes: without logging
# configured, lattice prints nothing.
logging.getLogger(__name__).addHandler(logging.NullHandler())
