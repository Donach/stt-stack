#!/usr/bin/env bash
# Smoke test against a running server: fetches the JFK sample if needed and
# transcribes it through the WebSocket API.
set -euo pipefail
URL="${STT_URL:-ws://127.0.0.1:8766/ws}"
SAMPLE="${1:-${TMPDIR:-/tmp}/stt-stack-jfk.wav}"
if [ ! -f "$SAMPLE" ]; then
  curl -fsSL -o "$SAMPLE" https://github.com/ggml-org/whisper.cpp/raw/master/samples/jfk.wav
fi
shift || true
exec stt-stack transcribe "$SAMPLE" --url "$URL" "$@"
