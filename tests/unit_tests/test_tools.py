import json

import pytest
from langchain_core.tools import ToolException
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_groundsocial import (
    GroundsocialCall,
    GroundsocialEndpointTool,
    GroundsocialFindEndpoints,
    GroundsocialToolkit,
)
from langchain_groundsocial._common import python_type, to_text

SPEC = {
    "id": "reddit.search.posts",
    "tool": "reddit_search_posts",
    "title": "Search posts",
    "summary": "Search posts across Reddit or in one subreddit.",
    "credits": 2,
    "inputs": [
        {"name": "q", "in": "query", "required": True, "type": "string", "description": "Search query."},
        {"name": "sort", "in": "query", "required": False, "type": "string", "enum": ["relevance", "top"]},
        {"name": "limit", "in": "query", "required": False, "type": "integer", "description": "1 to 100."},
    ],
}


class TestFindUnit(ToolsUnitTests):
    @property
    def tool_constructor(self):
        return GroundsocialFindEndpoints

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": "gs_live_test"}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"task": "search reddit posts", "platform": "reddit"}

    @property
    def init_from_env_params(self):
        return {"GROUNDSOCIAL_API_KEY": "gs_live_env"}, {}, {"api_key": "gs_live_env"}


class TestCallUnit(ToolsUnitTests):
    @property
    def tool_constructor(self):
        return GroundsocialCall

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": "gs_live_test"}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"endpoint": "hackernews.stories.get", "params": {"feed": "top", "limit": 3}}

    @property
    def init_from_env_params(self):
        return {"GROUNDSOCIAL_API_KEY": "gs_live_env"}, {}, {"api_key": "gs_live_env"}


class TestEndpointToolUnit(ToolsUnitTests):
    @property
    def tool_constructor(self):
        return GroundsocialEndpointTool.from_spec(SPEC, api_key="gs_live_test")

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"q": "langgraph", "sort": "top", "limit": 5}


def test_endpoint_tool_schema():
    tool = GroundsocialEndpointTool.from_spec(SPEC, api_key="k")
    schema = tool.get_input_schema().model_json_schema()
    assert tool.name == "reddit_search_posts"
    assert schema["required"] == ["q"]
    assert "2 credit" in tool.description


def test_python_type():
    assert python_type({"type": "array of string"}) == list[str]
    assert python_type({"type": "integer"}) is int


def test_truncation():
    out = to_text({"a": "x" * 100}, 20)
    assert out.startswith('{"a":"') and "truncated" in out


def test_default_toolkit():
    names = [t.name for t in GroundsocialToolkit(api_key="k").get_tools()]
    assert names == ["groundsocial_find", "groundsocial_call"]


def test_error_becomes_tool_message(monkeypatch):
    from groundsocial import GroundsocialError

    tool = GroundsocialCall(api_key="k")

    def boom(*a, **k):
        raise GroundsocialError("insufficient_credits", "Out of credits.", hint="Top up.", status=402)

    monkeypatch.setattr(tool.client, "call", boom)
    out = tool.invoke({"endpoint": "x.user.get", "params": {"username": "jack"}})
    assert json.loads(out)["error"]["code"] == "insufficient_credits"
    tool.handle_tool_error = False
    with pytest.raises(ToolException):
        tool.invoke({"endpoint": "x.user.get", "params": {"username": "jack"}})
