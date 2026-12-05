"""Errors callers can catch. The CLI maps them to exit codes."""

from __future__ import annotations


class InputError(ValueError):
    """The input could not be read or parsed."""


class UsageError(ValueError):
    """A flag or configuration value is invalid."""
