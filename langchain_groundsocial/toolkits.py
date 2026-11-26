"""Groundsocial toolkit."""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import Field, SecretStr

from .tools import GroundsocialCall, GroundsocialEndpointTool, GroundsocialFindEndpoints


class GroundsocialToolkit(BaseToolkit):
    """Groundsocial tools for an agent.

    With no ``endpoints`` you get two tools that reach every endpoint: ``groundsocial_find`` (free) and
    ``groundsocial_call``. Pass endpoint ids to get one typed tool per endpoint instead.

    Instantiate:
        .. code-block:: python

            from langchain_groundsocial import GroundsocialToolkit

            tools = GroundsocialToolkit().get_tools()
            # or a fixed set of typed tools
            tools = GroundsocialToolkit(endpoints=["reddit.search.posts", "youtube.video.transcript"]).get_tools()
    """

    endpoints: Optional[list[str]] = None
    api_key: Optional[SecretStr] = None
    base_url: Optional[str] = None
    max_response_chars: int = Field(default=40_000)

    def get_tools(self) -> list[BaseTool]:
        kw: dict = {"max_response_chars": self.max_response_chars}
        if self.api_key is not None:
            kw["api_key"] = self.api_key
        if self.base_url is not None:
            kw["base_url"] = self.base_url
        if self.endpoints:
            return [GroundsocialEndpointTool.from_endpoint(e, **kw) for e in self.endpoints]
        return [GroundsocialFindEndpoints(**kw), GroundsocialCall(**kw)]
