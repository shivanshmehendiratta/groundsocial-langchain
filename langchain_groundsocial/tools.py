"""LangChain tools for the Groundsocial API."""

from __future__ import annotations

from typing import Any, Optional

from groundsocial import GroundsocialError
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, create_model

from ._common import GroundsocialBase, python_type, to_text, tool_error


def _compact_find(data: Any, limit: int) -> list[dict[str, Any]]:
    keep = ("id", "title", "summary", "credits", "inputs", "guidance")
    return [{k: r.get(k) for k in keep if r.get(k) is not None} for r in data.get("results", [])[:limit]]


class GroundsocialFindInput(BaseModel):
    """Input for GroundsocialFindEndpoints."""

    task: str = Field(description="What you want to do, in plain words, e.g. 'top reddit posts about rust this week'.")
    platform: Optional[str] = Field(
        default=None, description="Only endpoints for this platform, e.g. 'reddit', 'x', 'tiktok', 'youtube'."
    )


class GroundsocialFindEndpoints(GroundsocialBase, BaseTool):  # type: ignore[override]
    """Find the Groundsocial endpoints that fit a task. Free: costs no credits.

    Setup:
        .. code-block:: bash

            pip install -U langchain-groundsocial
            export GROUNDSOCIAL_API_KEY="gs_live_..."

    Instantiate:
        .. code-block:: python

            from langchain_groundsocial import GroundsocialFindEndpoints

            tool = GroundsocialFindEndpoints()

    Invoke:
        .. code-block:: python

            tool.invoke({"task": "comments on a tiktok video"})
    """

    name: str = "groundsocial_find"
    description: str = (
        "Find which Groundsocial endpoint reads the public social or web data you need (Reddit, X, TikTok, "
        "Instagram, YouTube, LinkedIn, Hacker News, GitHub, Google, Amazon and 70+ more). Returns ranked endpoint "
        "ids with their inputs (* = required) and credit cost. Free. Then call one with groundsocial_call."
    )
    args_schema: type[BaseModel] = GroundsocialFindInput
    handle_tool_error: bool = True
    max_results: int = 8

    def _run(
        self, task: str, platform: Optional[str] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> list[dict[str, Any]]:
        try:
            return _compact_find(self.client.find(task, platform=platform), self.max_results)
        except GroundsocialError as e:
            raise tool_error(e) from e

    async def _arun(
        self,
        task: str,
        platform: Optional[str] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> list[dict[str, Any]]:
        try:
            return _compact_find(await self.aclient.find(task, platform=platform), self.max_results)
        except GroundsocialError as e:
            raise tool_error(e) from e


class GroundsocialCallInput(BaseModel):
    """Input for GroundsocialCall."""

    endpoint: str = Field(description="Endpoint id from groundsocial_find, e.g. 'reddit.search.posts'.")
    params: dict[str, Any] = Field(
        default_factory=dict, description="The endpoint's inputs, e.g. {'q': 'langgraph', 'sort': 'top'}."
    )


class GroundsocialCall(GroundsocialBase, BaseTool):  # type: ignore[override]
    """Call any Groundsocial endpoint by id and get its JSON back.

    Setup:
        .. code-block:: bash

            pip install -U langchain-groundsocial
            export GROUNDSOCIAL_API_KEY="gs_live_..."

    Instantiate:
        .. code-block:: python

            from langchain_groundsocial import GroundsocialCall

            tool = GroundsocialCall()

    Invoke:
        .. code-block:: python

            tool.invoke({"endpoint": "hackernews.stories.get", "params": {"feed": "top", "limit": 5}})
    """

    name: str = "groundsocial_call"
    description: str = (
        "Call a Groundsocial endpoint by id with its inputs and get the platform's own JSON back (posts, "
        "comments, profiles, search results, transcripts). Use groundsocial_find first if you don't know the "
        "endpoint id or its inputs. Errors come back with a code and a hint saying what to change."
    )
    args_schema: type[BaseModel] = GroundsocialCallInput
    handle_tool_error: bool = True

    def _run(
        self,
        endpoint: str,
        params: Optional[dict[str, Any]] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        try:
            return to_text(self.client.call(endpoint, **(params or {})), self.max_response_chars)
        except GroundsocialError as e:
            raise tool_error(e) from e

    async def _arun(
        self,
        endpoint: str,
        params: Optional[dict[str, Any]] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        try:
            return to_text(await self.aclient.call(endpoint, **(params or {})), self.max_response_chars)
        except GroundsocialError as e:
            raise tool_error(e) from e


class GroundsocialEndpointTool(GroundsocialBase, BaseTool):  # type: ignore[override]
    """One Groundsocial endpoint as a typed tool. Build it with :meth:`from_endpoint`.

    Instantiate:
        .. code-block:: python

            from langchain_groundsocial import GroundsocialEndpointTool

            tool = GroundsocialEndpointTool.from_endpoint("reddit.search.posts")
            tool.invoke({"q": "langgraph", "sort": "top", "t": "week", "limit": 5})
    """

    endpoint_id: str
    handle_tool_error: bool = True

    @classmethod
    def from_endpoint(cls, endpoint_id: str, **kwargs: Any) -> "GroundsocialEndpointTool":
        """Read the endpoint's inputs from the API (free) and build a tool with a matching schema."""
        probe = GroundsocialBase(**{k: v for k, v in kwargs.items() if k in GroundsocialBase.model_fields})
        spec = probe.client.get("/v1/utility/endpoint", id=endpoint_id)["endpoint"]
        return cls.from_spec(spec, **kwargs)

    @classmethod
    def from_spec(cls, spec: dict[str, Any], **kwargs: Any) -> "GroundsocialEndpointTool":
        """Build the tool from an endpoint spec as returned by ``GET /v1/utility/endpoint``."""
        fields: dict[str, Any] = {}
        for inp in spec.get("inputs", []):
            desc = inp.get("description") or ""
            if inp.get("examples"):
                desc += f" Example: {inp['examples'][0]!r}."
            if inp.get("required"):
                fields[inp["name"]] = (python_type(inp), Field(description=desc))
            else:
                fields[inp["name"]] = (Optional[python_type(inp)], Field(default=None, description=desc))
        schema = create_model(f"{spec['tool']}_input", **fields)
        description = " ".join(
            x for x in [spec.get("title", "") + ".", spec.get("summary", ""), spec.get("guidance", "")] if x
        )
        if spec.get("credits") is not None:
            description += f" Costs {spec['credits']} credit(s); failed calls are free."
        return cls(
            name=spec["tool"], description=description[:1024], args_schema=schema, endpoint_id=spec["id"], **kwargs
        )

    def _run(self, run_manager: Optional[CallbackManagerForToolRun] = None, **params: Any) -> str:
        try:
            return to_text(self.client.call(self.endpoint_id, **params), self.max_response_chars)
        except GroundsocialError as e:
            raise tool_error(e) from e

    async def _arun(self, run_manager: Optional[AsyncCallbackManagerForToolRun] = None, **params: Any) -> str:
        try:
            return to_text(await self.aclient.call(self.endpoint_id, **params), self.max_response_chars)
        except GroundsocialError as e:
            raise tool_error(e) from e
