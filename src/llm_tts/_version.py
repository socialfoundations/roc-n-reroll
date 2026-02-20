"""Module to expose version information."""
from importlib import metadata

__version__ = metadata.version("llm_tts")
__version_info__ = tuple(__version__.split("."))
