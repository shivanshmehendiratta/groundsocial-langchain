"""LangChain integration for Groundsocial: public social and web data from 80+ platforms."""

from importlib import metadata

from langchain_groundsocial.toolkits import GroundsocialToolkit
from langchain_groundsocial.tools import GroundsocialCall, GroundsocialEndpointTool, GroundsocialFindEndpoints

try:
    __version__ = metadata.version(__package__)
except metadata.PackageNotFoundError:
    __version__ = ""

__all__ = [
    "GroundsocialCall",
    "GroundsocialEndpointTool",
    "GroundsocialFindEndpoints",
    "GroundsocialToolkit",
    "__version__",
]
