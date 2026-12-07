"""Neural text-to-speech synthesis using Edge TTS."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from pathlib import Path

import edge_tts

logger = logging.getLogger(__name__)

VOICES = {
    "en-female": "en-US-JennyNeural",
    "en-male": "en-US-GuyNeural",
    "en-uk": "en-GB-SoniaNeural",
    "ar-female": "ar-EG-SalmaNeural",
    "ar-male": "ar-EG-ShakirNeural",
}

DEFAULT_VOICE = VOICES["en-female"]


def _clean_text_for_speech(text: str) -> str:
    """Strip markdown formatting and citations before speech synthesis."""
    text = re.sub(r"\*+([^*]+)\*+", r"\1", text)
    text = re.sub(r"^#+\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[Source:[^\]]+\]", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^-{3,}$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


async def _generate_audio_async(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice)
    audio_chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])
    return b"".join(audio_chunks)


def text_to_speech_bytes(text: str, voice: str = DEFAULT_VOICE) -> bytes:
    """Convert text to MP3 bytes for inline playback."""
    clean = _clean_text_for_speech(text)
    if not clean:
        return b""
    audio_bytes = asyncio.run(_generate_audio_async(clean, voice))
    logger.info("Generated %d bytes of TTS audio", len(audio_bytes))
    return audio_bytes


def text_to_speech_file(
    text: str,
    save_path: Path,
    voice: str = DEFAULT_VOICE,
) -> Path:
    """Save synthesized speech to an MP3 file."""
    audio_bytes = text_to_speech_bytes(text, voice)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(audio_bytes)
    return save_path


def autoplay_audio_html(audio_bytes: bytes) -> str:
    """Return an invisible HTML5 audio tag with base64 MP3 payload."""
    b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
    return f"""
        <audio autoplay style="display:none">
            <source src="data:audio/mpeg;base64,{b64_audio}" type="audio/mpeg">
        </audio>
    """
