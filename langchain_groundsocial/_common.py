"""Shared helpers for the Groundsocial tools."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional, Union

from groundsocial import AsyncGroundsocial, Groundsocial, GroundsocialError
from langchain_core.tools import ToolException
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr

DEFAULT_MAX_RESPONSE_CHARS = 40_000


class GroundsocialBase(BaseModel):
    """Connection settings shared by every Groundsocial tool."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_key: Optional[SecretStr] = Field(default_factory=secret_from_env("GROUNDSOCIAL_API_KEY", default=None))
    """Groundsocial API key. Read from ``GROUNDSOCIAL_API_KEY`` when not given."""

    base_url: Optional[str] = None
    """Override the API base URL (defaults to https://api.groundsocial.dev)."""

    max_response_chars: int = DEFAULT_MAX_RESPONSE_CHARS
    """Responses longer than this are cut so they fit in a model's context."""

    _client: Optional[Groundsocial] = PrivateAttr(default=None)
    _aclient: Optional[AsyncGroundsocial] = PrivateAttr(default=None)

    def _key(self) -> Optional[str]:
        return self.api_key.get_secret_value() if self.api_key else None

    @property
    def client(self) -> Groundsocial:
        if self._client is None:
            self._client = Groundsocial(self._key(), base_url=self.base_url)
        return self._client

    @property
    def aclient(self) -> AsyncGroundsocial:
        if self._aclient is None:
            self._aclient = AsyncGroundsocial(self._key(), base_url=self.base_url)
        return self._aclient


def to_text(data: Any, max_chars: int) -> str:
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(text) > max_chars:
        return text[:max_chars] + f"\n...[truncated {len(text) - max_chars} characters]"
    return text


def tool_error(err: GroundsocialError) -> ToolException:
    return ToolException(json.dumps({"error": err.to_dict()}, ensure_ascii=False))


_TYPES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "object": dict[str, Any],
}


def _map(raw: str) -> Any:
    raw = raw.strip()
    if raw == "array":
        return list[Any]
    if raw.startswith("array of "):
        return list[_map(raw[len("array of ") :])]  # type: ignore[misc]
    if "|" in raw:
        return Union[tuple(_map(p) for p in raw.split("|", 1))]  # type: ignore[valid-type]
    return _TYPES.get(raw, Any)


def python_type(spec: dict[str, Any]) -> Any:
    """Map a Groundsocial input spec (from /v1/utility/endpoint) to a Python type."""
    enum = spec.get("enum")
    if enum:
        return Literal[tuple(enum)]  # type: ignore[valid-type]
    return _map(str(spec.get("type") or "string").lower())
