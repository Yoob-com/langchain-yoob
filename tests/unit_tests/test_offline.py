"""Offline tests: the Yoob API is replaced by an in-process mock."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from langchain_yoob import (
    YoobAPIError,
    YoobAudioLoader,
    YoobClient,
    YoobSpeechToTextTool,
    YoobTextToSpeechTool,
)

TRANSCRIPT = {
    "text": "Hello there. How are you?",
    "language": "english",
    "duration": 2.5,
    "segments": [
        {
            "start": 0.0,
            "end": 1.0,
            "text": "Hello there.",
            "emotion": "happy",
            "tags": ["laughing"],
        },
        {"start": 1.2, "end": 2.5, "text": "How are you?"},
    ],
}


def _handler(seen: list[httpx.Request]):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.headers["authorization"] == "Bearer test-key"
        if request.url.path.endswith("/audio/transcriptions"):
            return httpx.Response(200, json=TRANSCRIPT)
        if request.url.path.endswith("/audio/speech"):
            return httpx.Response(200, content=b"ID3fake-mp3")
        return httpx.Response(404, json={"error": {"message": "not found", "code": "not_found"}})

    return handle


@pytest.fixture
def seen() -> list[httpx.Request]:
    return []


@pytest.fixture
def client(seen: list[httpx.Request]) -> YoobClient:
    return YoobClient(
        api_key="test-key",
        transport=httpx.MockTransport(_handler(seen)),
        async_transport=httpx.MockTransport(_handler(seen)),
    )


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    path = tmp_path / "clip.wav"
    path.write_bytes(b"RIFF....WAVEfmt ")
    return path


def test_loader_text_mode(client: YoobClient, wav: Path, seen: list[httpx.Request]) -> None:
    docs = YoobAudioLoader(wav, language="en", vocabulary="Yoob", client=client).load()
    assert len(docs) == 1
    assert docs[0].page_content == TRANSCRIPT["text"]
    assert docs[0].metadata == {
        "source": str(wav),
        "model": "yoob-asr-pro-v1",
        "language": "english",
        "duration": 2.5,
    }
    body = seen[0].content
    assert b'name="model"\r\n\r\nyoob-asr-pro-v1' in body
    assert b'name="response_format"\r\n\r\nverbose_json' in body
    assert b'name="language"\r\n\r\nen' in body
    assert b'name="vocabulary"\r\n\r\nYoob' in body
    assert b'filename="clip.wav"' in body


def test_loader_segments_mode(client: YoobClient, wav: Path) -> None:
    docs = YoobAudioLoader(wav, model="yoob-asr-turbo-v1", mode="segments", client=client).load()
    assert [d.page_content for d in docs] == ["Hello there.", "How are you?"]
    assert docs[0].metadata["start"] == 0.0 and docs[0].metadata["end"] == 1.0
    assert docs[0].metadata["emotion"] == "happy"
    assert docs[0].metadata["tags"] == ["laughing"]
    assert "emotion" not in docs[1].metadata
    assert docs[1].metadata["model"] == "yoob-asr-turbo-v1"


async def test_loader_async(client: YoobClient, wav: Path) -> None:
    docs = [d async for d in YoobAudioLoader(wav, client=client).alazy_load()]
    assert docs[0].page_content == TRANSCRIPT["text"]


def test_loader_rejects_bad_mode(client: YoobClient, wav: Path) -> None:
    with pytest.raises(ValueError):
        YoobAudioLoader(wav, mode="words", client=client)  # type: ignore[arg-type]


def test_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("YOOB_API_KEY", raising=False)
    with pytest.raises(ValueError, match="YOOB_API_KEY"):
        YoobClient()


def test_api_error_is_raised(wav: Path) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401, json={"error": {"message": "Invalid API key", "code": "invalid_api_key"}}
        )

    client = YoobClient(api_key="bad", transport=httpx.MockTransport(handle))
    with pytest.raises(YoobAPIError) as info:
        YoobAudioLoader(wav, client=client).load()
    assert info.value.status_code == 401
    assert info.value.code == "invalid_api_key"
    assert "Invalid API key" in str(info.value)


def test_speech_to_text_tool(client: YoobClient, wav: Path, seen: list[httpx.Request]) -> None:
    tool = YoobSpeechToTextTool(model="yoob-asr-turbo-v1", client=client)
    assert tool.invoke({"audio_path": str(wav), "language": "en"}) == TRANSCRIPT["text"]
    assert b"yoob-asr-turbo-v1" in seen[0].content


async def test_speech_to_text_tool_async(client: YoobClient, wav: Path) -> None:
    tool = YoobSpeechToTextTool(client=client)
    assert await tool.ainvoke({"audio_path": str(wav)}) == TRANSCRIPT["text"]


def test_text_to_speech_tool(client: YoobClient, tmp_path: Path, seen: list[httpx.Request]) -> None:
    tool = YoobTextToSpeechTool(
        voice="w1243", instructions="warm", output_dir=str(tmp_path), client=client
    )
    path = Path(tool.invoke({"text": "[laughing] Hi!"}))
    assert path.parent == tmp_path and path.suffix == ".mp3"
    assert path.read_bytes() == b"ID3fake-mp3"
    assert json.loads(seen[0].content) == {
        "model": "yoob-tts-1",
        "voice": "w1243",
        "input": "[laughing] Hi!",
        "response_format": "mp3",
        "instructions": "warm",
    }


async def test_text_to_speech_tool_async(client: YoobClient, tmp_path: Path) -> None:
    tool = YoobTextToSpeechTool(audio_format="wav", output_dir=str(tmp_path), client=client)
    path = Path(await tool.ainvoke({"text": "Hello"}))
    assert path.suffix == ".wav"


def test_api_key_not_serialized() -> None:
    tool = YoobSpeechToTextTool(api_key="secret-key")
    assert "secret-key" not in repr(tool)
    assert "api_key" not in tool.model_dump()
