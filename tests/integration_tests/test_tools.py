"""Run against the real API. Needs GROUNDSOCIAL_API_KEY; spends a few credits."""

import json
import os

import pytest
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_groundsocial import GroundsocialCall, GroundsocialFindEndpoints, GroundsocialToolkit

pytestmark = pytest.mark.skipif(not os.environ.get("GROUNDSOCIAL_API_KEY"), reason="GROUNDSOCIAL_API_KEY not set")


class TestFindIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self):
        return GroundsocialFindEndpoints

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"task": "search reddit posts"}


class TestCallIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self):
        return GroundsocialCall

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"endpoint": "hackernews.stories.get", "params": {"feed": "top", "limit": 2}}


def test_find_returns_ids():
    results = GroundsocialFindEndpoints().invoke({"task": "youtube video transcript"})
    assert any(r["id"].startswith("youtube.") for r in results)


def test_call_returns_json():
    out = GroundsocialCall().invoke({"endpoint": "reddit.subreddit.get", "params": {"name": "LangChain"}})
    assert "langchain" in out.lower()


def test_bad_input_is_explained():
    out = GroundsocialCall().invoke({"endpoint": "reddit.subreddit.get", "params": {}})
    assert "name" in out


async def test_typed_toolkit_async():
    (tool,) = GroundsocialToolkit(endpoints=["hackernews.stories.get"]).get_tools()
    assert tool.name == "hackernews_stories_get"
    out = await tool.ainvoke({"feed": "new", "limit": 2})
    assert len(json.loads(out)["items"]) == 2
