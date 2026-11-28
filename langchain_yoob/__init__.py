"""LangChain integration for Yoob speech-to-text and text-to-speech."""

from importlib import metadata

from langchain_yoob._client import YoobAPIError, YoobClient
from langchain_yoob.document_loaders import YoobAudioLoader
from langchain_yoob.tools import YoobSpeechToTextTool, YoobTextToSpeechTool

try:
    __version__ = metadata.version(__package__ or "langchain-yoob")
except metadata.PackageNotFoundError:
    __version__ = ""

__all__ = [
    "YoobAPIError",
    "YoobAudioLoader",
    "YoobClient",
    "YoobSpeechToTextTool",
    "YoobTextToSpeechTool",
    "__version__",
]
