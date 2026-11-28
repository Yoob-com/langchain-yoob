"""LangChain standard integration tests for the Yoob text-to-speech tool (live)."""

from __future__ import annotations

import os

import pytest
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_yoob import YoobTextToSpeechTool

pytestmark = pytest.mark.skipif(not os.environ.get("YOOB_API_KEY"), reason="YOOB_API_KEY not set")


class TestYoobTextToSpeechToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[YoobTextToSpeechTool]:
        return YoobTextToSpeechTool

    @property
    def tool_constructor_params(self) -> dict:
        return {"voice": "w1243"}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"text": "Hello from Yoob."}
