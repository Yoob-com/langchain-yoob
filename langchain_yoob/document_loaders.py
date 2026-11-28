"""Load audio files as LangChain documents with Yoob speech-to-text."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, Literal

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from langchain_yoob._client import YoobClient


class YoobAudioLoader(BaseLoader):
    """Transcribe an audio file with Yoob and load it as documents.

    Setup:
        Install ``langchain-yoob`` and set ``YOOB_API_KEY``
        (keys at https://app.yoob.com).

    Instantiate:
        .. code-block:: python

            from langchain_yoob import YoobAudioLoader

            loader = YoobAudioLoader(
                "meeting.mp3",
                model="yoob-asr-pro-v1",  # or "yoob-asr-turbo-v1"
                language="en",
            )
            docs = loader.load()

    Modes:
        ``"text"`` (default) returns one document with the whole transcript.
        ``"segments"`` returns one document per segment, with ``start`` and
        ``end`` seconds and the segment's ``emotion`` and ``tags`` (such as
        laughter) in its metadata.
    """

    def __init__(
        self,
        file_path: str | Path,
        *,
        model: str = "yoob-asr-pro-v1",
        language: str | None = None,
        vocabulary: str | None = None,
        emotion: bool | None = None,
        mode: Literal["text", "segments"] = "text",
        api_key: str | None = None,
        base_url: str | None = None,
        client: YoobClient | None = None,
    ) -> None:
        """
        Args:
            file_path: Path to the audio file (wav, mp3, m4a, flac, ogg, webm and more).
            model: ``yoob-asr-pro-v1`` (most accurate) or ``yoob-asr-turbo-v1`` (fastest).
            language: Spoken language as a code (``de``), a regional tag (``de-DE``)
                or an English name. Detected when left out.
            vocabulary: Words and names to favour, comma separated.
            emotion: Return emotion, sound and speaker tags per segment (API default: on).
            mode: ``"text"`` for one document, ``"segments"`` for one per segment.
            api_key: Yoob API key. Defaults to ``YOOB_API_KEY``.
            base_url: API base URL. Defaults to ``https://tts-api.yoob.com/v1``.
            client: A preconfigured client (mainly for tests).
        """
        if mode not in ("text", "segments"):
            raise ValueError("mode must be 'text' or 'segments'")
        self.file_path = str(file_path)
        self.model = model
        self.language = language
        self.vocabulary = vocabulary
        self.emotion = emotion
        self.mode = mode
        self._client = client or YoobClient(api_key=api_key, base_url=base_url)

    def _to_documents(self, result: dict[str, Any]) -> list[Document]:
        base: dict[str, Any] = {"source": self.file_path, "model": self.model}
        if result.get("language"):
            base["language"] = result["language"]
        if result.get("duration") is not None:
            base["duration"] = result["duration"]

        if self.mode == "text":
            return [Document(page_content=result.get("text", ""), metadata=base)]

        docs = []
        for seg in result.get("segments") or []:
            meta = dict(base, start=seg.get("start"), end=seg.get("end"))
            if seg.get("emotion"):
                meta["emotion"] = seg["emotion"]
            if seg.get("tags"):
                meta["tags"] = list(seg["tags"])
            docs.append(Document(page_content=seg.get("text", ""), metadata=meta))
        return docs

    def _kwargs(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "language": self.language,
            "vocabulary": self.vocabulary,
            "emotion": self.emotion,
        }

    def lazy_load(self) -> Iterator[Document]:
        result = self._client.transcribe(self.file_path, **self._kwargs())
        yield from self._to_documents(result)

    async def alazy_load(self) -> AsyncIterator[Document]:
        result = await self._client.atranscribe(self.file_path, **self._kwargs())
        for doc in self._to_documents(result):
            yield doc
