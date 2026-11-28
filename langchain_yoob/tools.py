"""Yoob speech tools for LangChain agents."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from langchain_yoob._client import YoobClient


class SpeechToTextInput(BaseModel):
    """Input for the Yoob speech-to-text tool."""

    audio_path: str = Field(description="Path to the audio file to transcribe.")
    language: str | None = Field(
        default=None,
        description="Spoken language as a code such as 'en' or 'de'. Leave empty to detect it.",
    )


class YoobSpeechToTextTool(BaseTool):
    """Transcribe an audio file with Yoob.

    Setup:
        Install ``langchain-yoob`` and set ``YOOB_API_KEY``.

    Instantiate:
        .. code-block:: python

            from langchain_yoob import YoobSpeechToTextTool

            tool = YoobSpeechToTextTool(model="yoob-asr-pro-v1")

    Invoke:
        .. code-block:: python

            tool.invoke({"audio_path": "call.mp3"})
    """

    name: str = "yoob_speech_to_text"
    description: str = (
        "Transcribes speech in an audio file to text. "
        "Input is the path to the audio file and, optionally, its language code."
    )
    args_schema: type[BaseModel] = SpeechToTextInput

    model: str = "yoob-asr-pro-v1"
    """``yoob-asr-pro-v1`` (most accurate) or ``yoob-asr-turbo-v1`` (fastest)."""
    vocabulary: str | None = None
    """Words and names to favour, comma separated."""
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    base_url: str | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)
    _client: YoobClient | None = PrivateAttr(default=None)

    def __init__(self, *, client: YoobClient | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client = client

    @property
    def client(self) -> YoobClient:
        if self._client is None:
            self._client = YoobClient(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _run(
        self,
        audio_path: str,
        language: str | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> str:
        result = self.client.transcribe(
            audio_path, model=self.model, language=language, vocabulary=self.vocabulary
        )
        return str(result.get("text", ""))

    async def _arun(
        self,
        audio_path: str,
        language: str | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> str:
        result = await self.client.atranscribe(
            audio_path, model=self.model, language=language, vocabulary=self.vocabulary
        )
        return str(result.get("text", ""))


class TextToSpeechInput(BaseModel):
    """Input for the Yoob text-to-speech tool."""

    text: str = Field(
        description=(
            "Text to speak. Inline tags such as [laughing], [sigh] or "
            "[whisper] ... [/whisper] are performed, not read out."
        )
    )


class YoobTextToSpeechTool(BaseTool):
    """Turn text into expressive speech with Yoob and save it to a file.

    Returns the path of the audio file.

    Instantiate:
        .. code-block:: python

            from langchain_yoob import YoobTextToSpeechTool

            tool = YoobTextToSpeechTool(voice="w1243", audio_format="mp3")

    Invoke:
        .. code-block:: python

            path = tool.invoke({"text": "[laughing] That's brilliant."})
    """

    name: str = "yoob_text_to_speech"
    description: str = (
        "Turns text into natural, expressive speech and returns the path of the audio file."
    )
    args_schema: type[BaseModel] = TextToSpeechInput

    model: str = "yoob-tts-1"
    voice: str = "w1243"
    """A voice id from ``GET https://tts-api.yoob.com/v1/voices``, including cloned voices."""
    audio_format: str = "mp3"
    """mp3, wav, pcm, flac, opus or aac."""
    instructions: str | None = None
    """Delivery notes, such as 'warm, softly spoken'."""
    speed: float | None = None
    output_dir: str | None = None
    """Folder for the audio files. Defaults to the system temp folder."""
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    base_url: str | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)
    _client: YoobClient | None = PrivateAttr(default=None)

    def __init__(self, *, client: YoobClient | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client = client

    @property
    def client(self) -> YoobClient:
        if self._client is None:
            self._client = YoobClient(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _save(self, audio: bytes) -> str:
        folder = Path(self.output_dir) if self.output_dir else Path(tempfile.gettempdir())
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=folder, prefix="yoob-", suffix=f".{self.audio_format}", delete=False
        ) as f:
            f.write(audio)
            return f.name

    def _kwargs(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "voice": self.voice,
            "response_format": self.audio_format,
            "instructions": self.instructions,
            "speed": self.speed,
        }

    def _run(self, text: str, run_manager: CallbackManagerForToolRun | None = None) -> str:
        return self._save(self.client.speak(text, **self._kwargs()))

    async def _arun(
        self, text: str, run_manager: AsyncCallbackManagerForToolRun | None = None
    ) -> str:
        return self._save(await self.client.aspeak(text, **self._kwargs()))
