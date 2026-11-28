"""LangChain standard unit tests for the Yoob tools."""

from langchain_tests.unit_tests import ToolsUnitTests

from langchain_yoob import YoobSpeechToTextTool, YoobTextToSpeechTool


class TestYoobSpeechToTextToolUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[YoobSpeechToTextTool]:
        return YoobSpeechToTextTool

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": "test-key"}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"audio_path": "clip.wav", "language": "en"}


class TestYoobTextToSpeechToolUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[YoobTextToSpeechTool]:
        return YoobTextToSpeechTool

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": "test-key", "voice": "w1243"}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"text": "Hello from Yoob."}
