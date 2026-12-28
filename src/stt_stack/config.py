"""Runtime configuration for stt-stack.

Everything is driven by environment variables with sensible defaults, so the
server can run with zero configuration on a laptop or in a container.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def default_home() -> Path:
    base = os.environ.get("STT_HOME")
    if base:
        return Path(base).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    root = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return root / "stt-stack"


@dataclass
class Settings:
    # Server
    host: str = "127.0.0.1"
    port: int = 8766
    max_sessions: int = 6

    # Compute: auto | cpu | cuda
    device: str = "auto"

    # Models: hybrid | nemotron | distil-v3.5
    default_model: str = "hybrid"
    hybrid_live: str = "nemotron"
    hybrid_final: str = "distil-v3.5"
    preload: tuple[str, ...] = ("nemotron", "distil-v3.5")

    # Post-processing default: raw | regex | map | spokenly
    default_post: str = "raw"
    cleanup_preload: str = ""
    cleanup_ngl: str = "auto"
    cleanup_port: int = 8771
    llama_server: str = ""
    cleanup_model: str = "spokenly/cleanup-1-gguf"
    cleanup_file: str = "cleanup-1-q8_0.gguf"

    # Streaming / pause flush (seconds, milliseconds)
    lookahead: int = 6
    partial_every_s: float = 1.0
    tail_pad_s: float = 1.5
    pause_flush_ms: int = 1000
    pause_rms: float = 0.006
    pause_rel: float = 0.08
    partial_tail: str = "pause"  # pause | always | word
    stall_pad_s: float = 1.2

    # Whisper decoding
    language: str = "en"

    # Paths / cache
    home: Path = field(default_factory=default_home)
    map_file: Path | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        home = default_home()
        preload = os.environ.get("STT_PRELOAD", "nemotron,distil-v3.5")
        settings = cls(
            host=os.environ.get("STT_HOST", "127.0.0.1"),
            port=int(os.environ.get("STT_PORT", "8766")),
            max_sessions=int(os.environ.get("STT_MAX_SESSIONS", "6")),
            device=os.environ.get("STT_DEVICE", "auto").strip().lower(),
            default_model=os.environ.get("STT_DEFAULT_MODEL", "hybrid").strip(),
            hybrid_live=os.environ.get("STT_HYBRID_LIVE", "nemotron").strip(),
            hybrid_final=os.environ.get("STT_HYBRID_FINAL", "distil-v3.5").strip(),
            preload=tuple(x.strip() for x in preload.split(",") if x.strip()),
            default_post=os.environ.get("STT_POST", "raw").strip(),
            cleanup_preload=os.environ.get("STT_CLEANUP_PRELOAD", "").strip(),
            cleanup_ngl=os.environ.get("STT_CLEANUP_NGL", "auto").strip(),
            cleanup_port=int(os.environ.get("STT_CLEANUP_PORT", "8771")),
            llama_server=os.environ.get("STT_LLAMA_SERVER", "").strip(),
            cleanup_model=os.environ.get("STT_CLEANUP_MODEL", "spokenly/cleanup-1-gguf").strip(),
            cleanup_file=os.environ.get("STT_CLEANUP_FILE", "cleanup-1-q8_0.gguf").strip(),
            lookahead=int(os.environ.get("STT_LOOKAHEAD", "6")),
            partial_every_s=float(os.environ.get("STT_PARTIAL_EVERY_S", "1.0")),
            tail_pad_s=float(os.environ.get("STT_TAIL_PAD_S", "1.5")),
            pause_flush_ms=int(os.environ.get("STT_PAUSE_FLUSH_MS", "1000")),
            pause_rms=float(os.environ.get("STT_PAUSE_RMS", "0.006")),
            pause_rel=float(os.environ.get("STT_PAUSE_REL", "0.08")),
            partial_tail=os.environ.get("STT_PARTIAL_TAIL", "pause").strip(),
            stall_pad_s=float(os.environ.get("STT_STALL_PAD_S", "1.2")),
            language=os.environ.get("STT_LANGUAGE", "en").strip(),
            home=home,
        )
        map_env = os.environ.get("STT_MAP_FILE")
        settings.map_file = Path(map_env).expanduser() if map_env else home / "replace_map.json"
        return settings

    def prepare(self) -> "Settings":
        """Create cache dirs and point Hugging Face at our cache before it is imported."""
        (self.home).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(self.home / "hf"))
        return self

    @property
    def hf_home(self) -> Path:
        return Path(os.environ.get("HF_HOME", str(self.home / "hf")))


settings = Settings.from_env()
