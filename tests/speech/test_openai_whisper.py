"""Tests for OpenAI Whisper API speech backend."""

from unittest.mock import MagicMock, patch

import pytest

from openjarvis.core.registry import SpeechRegistry
from openjarvis.speech._stubs import TranscriptionResult
from openjarvis.speech.openai_whisper import OpenAIWhisperBackend


@pytest.fixture(autouse=True)
def _register_openai_whisper():
    """Re-register after any registry clear."""
    if not SpeechRegistry.contains("openai"):
        SpeechRegistry.register_value("openai", OpenAIWhisperBackend)


def test_openai_whisper_registers():
    assert SpeechRegistry.contains("openai")


@pytest.mark.parametrize("hotwords", [None, "Jarvis"])
def test_openai_whisper_transcribe(hotwords):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "Hello from OpenAI"
    mock_response.language = "en"
    mock_response.duration = 2.0
    mock_client.audio.transcriptions.create.return_value = mock_response

    with patch("openjarvis.speech.openai_whisper.OpenAI", return_value=mock_client):
        from openjarvis.speech.openai_whisper import OpenAIWhisperBackend

        backend = OpenAIWhisperBackend(api_key="test-key")
        result = backend.transcribe(b"fake audio", format="wav", hotwords=hotwords)

        assert isinstance(result, TranscriptionResult)
        assert result.text == "Hello from OpenAI"
        assert result.language == "en"
        kwargs = mock_client.audio.transcriptions.create.call_args.kwargs
        if hotwords is None:
            assert "prompt" not in kwargs
        else:
            assert kwargs["prompt"] == hotwords


def test_openai_whisper_health():
    with patch("openjarvis.speech.openai_whisper.OpenAI"):
        from openjarvis.speech.openai_whisper import OpenAIWhisperBackend

        backend = OpenAIWhisperBackend(api_key="test-key")
        assert backend.health() is True


def test_openai_whisper_health_no_key():
    with patch("openjarvis.speech.openai_whisper.OpenAI"):
        from openjarvis.speech.openai_whisper import OpenAIWhisperBackend

        backend = OpenAIWhisperBackend.__new__(OpenAIWhisperBackend)
        backend._client = None
        backend._api_key = ""
        assert backend.health() is False


@pytest.mark.parametrize(
    ("configured", "model", "response_format"),
    [("", "gpt-transcribe", "json"), ("whisper-1", "whisper-1", "verbose_json")],
)
def test_openai_transcription_model(monkeypatch, configured, model, response_format):
    monkeypatch.setenv("OPENJARVIS_OPENAI_STT_MODEL", configured)
    client = MagicMock()
    client.audio.transcriptions.create.return_value = MagicMock(
        spec=["text"], text="Hola"
    )
    with patch("openjarvis.speech.openai_whisper.OpenAI", return_value=client):
        result = OpenAIWhisperBackend(api_key="test-key").transcribe(
            b"audio", language="es"
        )

    kwargs = client.audio.transcriptions.create.call_args.kwargs
    assert (kwargs["model"], kwargs["response_format"]) == (model, response_format)
    assert (result.text, result.language, result.duration_seconds) == ("Hola", "es", 0)
