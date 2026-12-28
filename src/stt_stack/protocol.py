"""Client side of the stt-stack WebSocket protocol.

Protocol (all control messages are JSON text, audio is binary PCM):

    server -> client   {"type": "ready", ...} on connect
    client -> server   {"type": "start", "model": ..., "post": ...}
    server -> client   {"type": "started", "id": N, "model": ...}
    client -> server   <binary PCM s16le mono 16 kHz>  (any chunk size)
    server -> client   {"type": "partial", "text": ..., "provisional": true}
    client -> server   {"type": "stop"}
    server -> client   {"type": "final", "text": ..., "post": {...}, ...}

The client can override the model or post mode with ``?model=`` / ``?post=``
query parameters on the ``/ws`` URL.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode

RATE = 16000
CHUNK_BYTES = RATE // 5 * 2  # 200 ms of s16le mono audio
AUDIO_FORMATS = "ogg,wav,mp3,flac,aac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2"
MAX_TRANSCRIPT = 100_000


def ffmpeg_bin() -> str:
    return os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"


def read_audio(path: Path, max_seconds: int = 600) -> bytes:
    """Decode any common audio file to 16 kHz mono s16le PCM through ffmpeg."""
    path = Path(path)
    if not path.is_file():
        raise ValueError("Provide a readable audio file.")
    try:
        result = subprocess.run(
            [
                ffmpeg_bin(), "-nostdin", "-loglevel", "error",
                "-protocol_whitelist", "file,pipe",
                "-format_whitelist", AUDIO_FORMATS,
                "-i", str(path.resolve()), "-map", "0:a:0",
                "-t", str(max_seconds + 1), "-ar", str(RATE), "-ac", "1",
                "-f", "s16le", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
    except FileNotFoundError as ex:
        raise RuntimeError("ffmpeg not found; install it or set FFMPEG=/path/to/ffmpeg") from ex
    if result.returncode or not result.stdout:
        raise ValueError("Could not decode the audio file.")
    if len(result.stdout) > 2 * RATE * max_seconds:
        raise ValueError(f"Audio exceeds {max_seconds} seconds. Split the clip and try again.")
    return result.stdout


def _receive(socket, expected: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        message = json.loads(socket.recv(timeout=remaining))
        if message.get("type") == "error":
            raise RuntimeError("STT returned an error: %s" % message.get("message", "unknown"))
        if message.get("type") == expected:
            return message
    raise TimeoutError(f"STT did not report {expected}")


def transcribe(
    url: str,
    pcm: bytes,
    model: str = "hybrid",
    post: str = "raw",
    *,
    collect_partials: list[str] | None = None,
    timeout: float = 180,
) -> dict:
    """Send one utterance and return the ``final`` message."""
    from websockets.sync.client import connect

    query = urlencode({"model": model, "post": post})
    separator = "&" if "?" in url else "?"
    with connect(f"{url}{separator}{query}", proxy=None, open_timeout=15, close_timeout=2) as socket:
        ready = _receive(socket, "ready", timeout)
        if ready.get("model") != model:
            raise RuntimeError(f"STT did not select the requested {model} model")
        socket.send('{"type":"start"}')
        _receive(socket, "started", 30)
        for position in range(0, len(pcm), CHUNK_BYTES):
            socket.send(pcm[position:position + CHUNK_BYTES])
        socket.send('{"type":"stop"}')
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            message = json.loads(socket.recv(timeout=remaining))
            kind = message.get("type")
            if kind == "error":
                raise RuntimeError("STT returned an error: %s" % message.get("message", "unknown"))
            if kind == "partial" and collect_partials is not None:
                collect_partials.append(message.get("text") or "")
            if kind == "final":
                if message.get("model") != model:
                    raise RuntimeError(f"STT did not return a final for the requested {model} model")
                text = ((message.get("post") or {}).get("text") or message.get("text") or "").strip()
                if len(text) > MAX_TRANSCRIPT:
                    raise RuntimeError("STT returned an unexpectedly long transcript")
                message["text"] = text
                return message
        raise TimeoutError("STT did not report final in time")


def transcription_error_text(message: str) -> str:
    return f"stt-stack: {message}\n"
