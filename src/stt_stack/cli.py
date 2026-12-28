"""Command line entry point: serve, transcribe, download, check."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from .config import Settings, default_home

MODEL_REPOS = {
    "nemotron": "nvidia/nemotron-speech-streaming-en-0.6b",
    "distil-v3.5": "distil-whisper/distil-large-v3.5",
}


def _cache_dir(settings: Settings) -> Path:
    return settings.hf_home / "hub"


def _repo_dir(settings: Settings, repo: str) -> Path:
    return _cache_dir(settings) / ("models--" + repo.replace("/", "--"))


def _repo_cached(settings: Settings, repo: str) -> bool:
    snapshots = _repo_dir(settings, repo) / "snapshots"
    return snapshots.is_dir() and any(snapshots.iterdir())


def cmd_download(args: argparse.Namespace) -> int:
    settings = Settings.from_env().prepare()
    from huggingface_hub import hf_hub_download, snapshot_download

    targets = list(MODEL_REPOS) if args.model in ("all", None) else [args.model]
    for key in targets:
        repo = MODEL_REPOS[key]
        print(f"Downloading {repo} ...", flush=True)
        path = snapshot_download(repo_id=repo)
        print(f"  {key}: {path}")
    if args.cleanup:
        spec_repo = settings.cleanup_model
        print(f"Downloading {spec_repo}/{settings.cleanup_file} ...", flush=True)
        path = hf_hub_download(spec_repo, settings.cleanup_file)
        print(f"  spokenly: {path}")
    return 0


def cmd_check(_args: argparse.Namespace) -> int:
    settings = Settings.from_env().prepare()
    import torch
    import transformers

    from .backends import resolve_device

    try:
        device = resolve_device(settings.device)
    except RuntimeError as ex:
        print(f"device: ERROR {ex}")
        return 1
    print(f"python:       {sys.version.split()[0]}")
    print(f"torch:        {torch.__version__} (cuda available: {torch.cuda.is_available()})")
    print(f"transformers: {transformers.__version__}")
    print(f"device:       {device}")
    if device == "cuda":
        print(f"gpu:          {torch.cuda.get_device_name(0)}")
    print(f"home:         {settings.home}")
    print(f"hf cache:     {settings.hf_home}")
    print(f"ffmpeg:       {shutil.which(os.environ.get('FFMPEG', 'ffmpeg')) or 'NOT FOUND'}")
    llama = settings.llama_server or shutil.which("llama-server")
    print(f"llama-server: {llama or 'not found (optional, needed for post=spokenly)'}")
    ok = True
    for key, repo in MODEL_REPOS.items():
        cached = _repo_cached(settings, repo)
        ok = ok and cached
        print(f"model {key:11s} {repo}: {'cached' if cached else 'not downloaded (run: stt-stack download)'}")
    return 0 if ok else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    settings = Settings.from_env()
    if args.host:
        settings.host = args.host
    if args.port:
        settings.port = args.port
    if args.device:
        settings.device = args.device
    app = create_app(settings)
    print(f"stt-stack listening on http://{settings.host}:{settings.port} (device={settings.device})")
    uvicorn.run(app, host=settings.host, port=settings.port, ws_ping_interval=20, log_level="info")
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    from .protocol import read_audio, transcribe

    url = args.url or os.environ.get("STT_URL", "ws://127.0.0.1:8766/ws")
    try:
        pcm = read_audio(Path(args.file), max_seconds=args.max_seconds)
        result = transcribe(url, pcm, model=args.model, post=args.post)
    except Exception as ex:
        print(f"stt-stack: {ex}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(result["text"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stt-stack", description="Streaming speech-to-text stack (CPU or GPU).")
    parser.add_argument("--version", action="version", version="stt-stack 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the WebSocket + HTTP server.")
    serve.add_argument("--host", help="Bind address (default STT_HOST or 127.0.0.1).")
    serve.add_argument("--port", type=int, help="Port (default STT_PORT or 8766).")
    serve.add_argument("--device", choices=["auto", "cpu", "cuda"], help="Compute device (default STT_DEVICE or auto).")
    serve.set_defaults(func=cmd_serve)

    tr = sub.add_parser("transcribe", help="Transcribe an audio file through a running server.")
    tr.add_argument("file", help="Path to an audio file (any ffmpeg-readable format).")
    tr.add_argument("--url", help="WebSocket URL (default STT_URL or ws://127.0.0.1:8766/ws).")
    tr.add_argument("--model", default="hybrid", help="Model key: hybrid, nemotron, distil-v3.5 (default hybrid).")
    tr.add_argument("--post", default="raw", help="Post mode: raw, regex, map, spokenly (default raw).")
    tr.add_argument("--max-seconds", type=int, default=600, help="Reject audio longer than this (default 600).")
    tr.add_argument("--json", action="store_true", help="Print the full final message as JSON.")
    tr.set_defaults(func=cmd_transcribe)

    dl = sub.add_parser("download", help="Pre-download model weights into the Hugging Face cache.")
    dl.add_argument("--model", choices=["all", *MODEL_REPOS], default="all")
    dl.add_argument("--cleanup", action="store_true", help="Also download the spokenly cleanup GGUF (~610 MB).")
    dl.set_defaults(func=cmd_download)

    check = sub.add_parser("check", help="Print versions, device and model cache status.")
    check.set_defaults(func=cmd_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
