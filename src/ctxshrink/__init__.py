"""Shrink LLM prompts and conversation logs offline.

Token counts use a bundled cl100k_base table through tiktoken. The default
path does not call the network and does not call a model.
"""

from ctxshrink.errors import InputError, UsageError
from ctxshrink.loaders import load_path, load_string
from ctxshrink.pipeline import ShrinkConfig, ShrinkResult, shrink, shrink_loaded
from ctxshrink.tokens import count_tokens
from ctxshrink.version import __version__

__all__ = [
    "InputError",
    "ShrinkConfig",
    "ShrinkResult",
    "UsageError",
    "__version__",
    "count_tokens",
    "load_path",
    "load_string",
    "shrink",
    "shrink_loaded",
]
