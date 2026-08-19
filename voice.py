from __future__ import annotations

import os
from pathlib import Path


class VoiceUnavailable(RuntimeError):
    pass


def transcribe_audio(audio_path: str) -> str:
    """Transcribe an audio file using faster-whisper when installed locally."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise VoiceUnavailable(
            "Local speech-to-text is optional. Install requirements-voice.txt to enable faster-whisper."
        ) from exc

    model_size = os.getenv("WHISPER_MODEL_SIZE", "base")
    device = os.getenv("WHISPER_DEVICE", "cpu")
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(audio_path, vad_filter=True)
    return " ".join(segment.text.strip() for segment in segments).strip()


def synthesize_speech(text: str, output_path: str) -> str:
    """Create a local WAV response using pyttsx3 when installed."""
    try:
        import pyttsx3
    except ImportError as exc:
        raise VoiceUnavailable(
            "Local text-to-speech is optional. Install requirements-voice.txt to enable pyttsx3."
        ) from exc

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    engine = pyttsx3.init()
    engine.save_to_file(text, str(target))
    engine.runAndWait()
    return str(target)
