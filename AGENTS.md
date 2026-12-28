# AGENTS.md

Entry point for coding agents working on `stt-stack`.

## What this repo is

A standalone streaming speech-to-text server (FastAPI + WebSocket) with a
hybrid pipeline: Nemotron streaming partials and a Distil-Whisper final
re-decode, plus optional regex/map/LLM cleanup. It runs on CPU or CUDA.

## Rules

- The pipeline is fixed by design: `nemotron` (live partials) + `distil-v3.5`
  (final) + `spokenly` (optional cleanup). Add alternatives behind explicit
  keys and document them; do not silently switch the defaults.
- The WebSocket protocol is public API. Any change must update
  `docs/PROTOCOL.md` and keep `protocol.py` + `static/index.html` in sync.
- Keep CPU working: no unconditional CUDA calls, no GPU-only libraries in the
  default path. `STT_DEVICE=auto` must work on a CPU-only machine.
- Do not commit model weights, tokens, or private hostnames/IPs.
- Avoid fleet-specific jargon in default maps/prompts; examples must be
  generic or clearly user-supplied.

## Validate

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"
pytest -q                                  # no weights needed (fake manager)
stt-stack check                            # versions, device, cache state
stt-stack download && stt-stack serve      # real end-to-end (CPU is fine)
stt-stack transcribe <file>                # in another shell
scripts/smoke.sh                           # JFK sample round-trip
```

For a full check (models present), `stt-stack transcribe` on an ~11 s clip
should return a sensible transcript; on a 6 vCPU box `--model nemotron` gives
the final quickly, `hybrid` spends ~1.4 s per audio second in the Distil-Whisper
re-decode.

Docker:

```bash
docker compose up cpu                      # builds the CPU image
docker compose --profile gpu up gpu        # CUDA image (needs nvidia container toolkit)
```

CI (GitHub Actions) installs CPU torch and runs `pytest -q`. GPU is not tested
in CI.
