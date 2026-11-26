# langchain-groundsocial

LangChain tools for [Groundsocial](https://groundsocial.dev): public posts, comments, profiles, transcripts and
search results from 80+ platforms (Reddit, X, TikTok, Instagram, YouTube, LinkedIn, Hacker News, GitHub, Google,
Amazon and more), returned as each platform's own JSON.

## Install

```bash
pip install -U langchain-groundsocial
export GROUNDSOCIAL_API_KEY=gs_live_...
```

Get a key at [groundsocial.dev](https://groundsocial.dev/app/sign-in?new=1). New accounts get 100 free credits, no
card. One credit is one standard read and failed calls are refunded.

## Tools

| Tool | Name the model sees | What it does |
|---|---|---|
| `GroundsocialFindEndpoints` | `groundsocial_find` | Finds the endpoints that fit a task, with their inputs and cost. Free. |
| `GroundsocialCall` | `groundsocial_call` | Calls any endpoint by id with a dict of inputs. |
| `GroundsocialEndpointTool` | e.g. `reddit_search_posts` | One endpoint as a typed tool, with its real input schema. |
| `GroundsocialToolkit` | | The two general tools, or a typed tool per endpoint id you pass. |

The two general tools reach all ~590 endpoints with only two tool definitions in the prompt. If your agent only needs
a few endpoints, typed tools give the model exact parameter names and enums.

## Use with an agent

```python
from langchain.agents import create_agent
from langchain_groundsocial import GroundsocialToolkit

tools = GroundsocialToolkit().get_tools()
agent = create_agent("openai:gpt-5-mini", tools)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What are people on r/LocalLLaMA saying about MCP this week?"}]}
)
print(result["messages"][-1].content)
```

A fixed set of typed tools:

```python
tools = GroundsocialToolkit(
    endpoints=["reddit.search.posts", "youtube.video.transcript", "x.user.get", "hackernews.stories.get"]
).get_tools()
```

## Use a tool directly

```python
from langchain_groundsocial import GroundsocialCall, GroundsocialEndpointTool, GroundsocialFindEndpoints

GroundsocialFindEndpoints().invoke({"task": "comments on a tiktok video"})

GroundsocialCall().invoke({"endpoint": "hackernews.stories.get", "params": {"feed": "top", "limit": 5}})

search = GroundsocialEndpointTool.from_endpoint("reddit.search.posts")
search.invoke({"q": "langgraph", "sort": "top", "t": "week", "limit": 5})
```

Results come back as compact JSON. Responses longer than `max_response_chars` (default 40,000) are cut with a note,
so one big thread can't fill the context window. API errors come back to the model as a tool message with the
error `code` and a `hint` saying what to change, so the agent can fix its call.

Async (`ainvoke`) is supported by every tool.

## Development

```bash
pip install -e '.[test]'
pytest tests/unit_tests
GROUNDSOCIAL_API_KEY=... pytest tests/integration_tests   # calls the real API, a few credits
```

The tests use LangChain's standard `ToolsUnitTests` and `ToolsIntegrationTests`.

## Links

- Groundsocial docs: https://groundsocial.dev/docs
- Python client: https://github.com/shivanshmehendiratta/groundsocial-python
- MCP server (for MCP clients instead of LangChain): `https://api.groundsocial.dev/mcp`

MIT licensed.
