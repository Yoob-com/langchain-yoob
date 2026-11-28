"""Live tests against the Yoob API. Skipped unless YOOB_API_KEY is set."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from langchain_yoob import YoobAudioLoader, YoobSpeechToTextTool, YoobTextToSpeechTool

pytestmark = pytest.mark.skipif(not os.environ.get("YOOB_API_KEY"), reason="YOOB_API_KEY not set")

SENTENCE = "The quick brown fox jumps over the lazy dog."


@pytest.fixture(scope="module")
def spoken(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("yoob")
    return Path(
        YoobTextToSpeechTool(audio_format="wav", output_dir=str(out)).invoke({"text": SENTENCE})
    )


def _words(text: str) -> set[str]:
    return {w.strip(".,!?").lower() for w in text.split()}


def test_text_to_speech_writes_audio(spoken: Path) -> None:
    assert spoken.read_bytes()[:4] == b"RIFF"


@pytest.mark.parametrize("model", ["yoob-asr-turbo-v1", "yoob-asr-pro-v1"])
def test_loader_round_trip(spoken: Path, model: str) -> None:
    docs = YoobAudioLoader(spoken, model=model, language="en").load()
    assert {"quick", "brown", "fox", "lazy", "dog"} <= _words(docs[0].page_content)


def test_loader_segments(spoken: Path) -> None:
    docs = YoobAudioLoader(spoken, language="en", mode="segments").load()
    assert docs and all("start" in d.metadata and "end" in d.metadata for d in docs)


async def test_speech_to_text_tool(spoken: Path) -> None:
    text = await YoobSpeechToTextTool(model="yoob-asr-turbo-v1").ainvoke(
        {"audio_path": str(spoken), "language": "en"}
    )
    assert "fox" in _words(text)
