# langchain-yoob

[Yoob](https://yoob.com) speech-to-text and expressive text-to-speech for [LangChain](https://www.langchain.com).

- **`YoobAudioLoader`**: transcribe audio files into LangChain documents, as one document or one per segment with timestamps, emotion and sound tags.
- **`YoobSpeechToTextTool`**: let an agent transcribe an audio file.
- **`YoobTextToSpeechTool`**: let an agent speak. Inline tags such as `[laughing]`, `[sigh]` or `[whisper] ... [/whisper]` are performed, not read out.

Transcription models: `yoob-asr-pro-v1` (most accurate, the default) and `yoob-asr-turbo-v1` (fastest).

## Install

```bash
pip install -U langchain-yoob
```

Set `YOOB_API_KEY` (get a key at [app.yoob.com](https://app.yoob.com)), or pass `api_key=`.

## Load audio as documents

```python
from langchain_yoob import YoobAudioLoader

loader = YoobAudioLoader("meeting.mp3", model="yoob-asr-pro-v1", language="en")
docs = loader.load()
print(docs[0].page_content)

# One document per segment, with start/end seconds, emotion and tags in the metadata
segments = YoobAudioLoader("meeting.mp3", mode="segments").load()
```

Options: `language` (a code such as `de`, a regional tag such as `de-DE`, or an English name; detected when left out), `vocabulary` (words and names to favour, comma separated), `emotion` (emotion, sound and speaker tags per segment; on by default).

## Tools for agents

```python
from langchain_yoob import YoobSpeechToTextTool, YoobTextToSpeechTool

stt = YoobSpeechToTextTool(model="yoob-asr-turbo-v1")
print(stt.invoke({"audio_path": "voicemail.wav", "language": "en"}))

tts = YoobTextToSpeechTool(voice="w1243", audio_format="mp3", instructions="warm, softly spoken")
path = tts.invoke({"text": "[laughing] Oh, that's brilliant."})  # path of the saved audio file
```

Both tools work with `create_agent` and any LangChain agent; async (`ainvoke`) is supported. Voices: `GET https://tts-api.yoob.com/v1/voices`, including your cloned voices.

## Settings

Every class takes `api_key` (default `YOOB_API_KEY`) and `base_url` (default `https://tts-api.yoob.com/v1`, or `YOOB_BASE_URL`).

## Tests

```bash
uv sync --all-groups
uv run pytest tests/unit_tests               # offline, no key needed
YOOB_API_KEY=... uv run pytest tests/integration_tests   # live API
```

## License

MIT
