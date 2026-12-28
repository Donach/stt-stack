# stt-stack

**Streaming speech-to-text for CPU or GPU: live provisional partials while you speak, a clean final transcript when you stop, and optional punctuation cleanup.**

This is the speech-to-text stack we run in production, published as a standalone repository. One WebSocket server, one browser page, one CLI. The model pair is fixed and measured: **Nemotron Speech Streaming 0.6B** for the live partials, **Distil-Whisper large-v3.5** for the final re-decode, and an optional **spokenly cleanup-1** pass for punctuation and numbers.

```
 microphone / audio file
         │  PCM s16le, mono, 16 kHz over WebSocket (/ws)
         ▼
  stt-stack server
    ├─ live  : nemotron-speech-streaming-en-0.6b (cache-aware RNNT) ──▶ partial (provisional)
    └─ final : distil-large-v3.5, on stop                           ──▶ final
                   └─ post: regex │ map │ spokenly LLM cleanup (optional, guarded)
```

## Quickstart — Docker

CPU:

```bash
docker compose up cpu
# open http://localhost:8766  (browser microphone demo)
```

GPU (NVIDIA, needs the NVIDIA Container Toolkit):

```bash
docker compose --profile gpu up gpu
```

The first start downloads the model weights (~5.3 GB) into the `stt-data` volume. Later starts reuse them.

Transcribe a file through the container:

```bash
docker compose exec cpu stt-stack transcribe /path/to/audio.wav
```

## Quickstart — native (Python 3.11+)

```bash
python -m venv .venv && . .venv/bin/activate

# CPU build of torch (small, no CUDA):
pip install --index-url https://download.pytorch.org/whl/cpu torch
# GPU instead: pip install --index-url https://download.pytorch.org/whl/cu124 torch

pip install -e .
stt-stack download        # ~5.3 GB into ~/.cache/stt-stack/hf
stt-stack serve           # http://127.0.0.1:8766
stt-stack transcribe sample.wav
```

`stt-stack check` prints the detected device, library versions, ffmpeg, llama-server and cache status.

## Using it

### Browser

Open `http://localhost:8766/`, pick a model and post mode, press **Listen**, talk, press **Stop**. The grey italic line is the live provisional partial; the final line replaces it on stop.

### CLI

```bash
stt-stack transcribe speech.mp3                        # hybrid, raw
stt-stack transcribe speech.mp3 --model nemotron       # live model only (lowest latency)
stt-stack transcribe speech.mp3 --post spokenly        # + LLM punctuation cleanup
stt-stack transcribe speech.mp3 --json                 # full final message
```

`transcribe` talks to a running server over WebSocket (`--url`, default `ws://127.0.0.1:8766/ws`). Input can be any format ffmpeg reads.

### HTTP / WebSocket API

| Endpoint | What it does |
| --- | --- |
| `GET /health` | device, loaded models, sessions, cleanup state |
| `GET /api/models` | model + post-mode metadata |
| `POST /api/models/{key}/load` / `unload` | explicit model lifecycle |
| `GET /api/post` | post modes and the replace map |
| `POST /api/post` | `{"text": "...", "mode": "spokenly"}` → cleaned text |
| `WS /ws?model=hybrid&post=raw` | streaming transcription ([protocol](docs/PROTOCOL.md)) |

The WebSocket protocol is small: send `{"type":"start"}`, stream binary PCM (s16le mono 16 kHz), send `{"type":"stop"}`, read `partial` messages and one `final` message. See [docs/PROTOCOL.md](docs/PROTOCOL.md).

## Models

| Key | Model | Role | Weights |
| --- | --- | --- | --- |
| `nemotron` | [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) | live partials (cache-aware RNNT, streaming) | ~2.4 GB |
| `distil-v3.5` | [distil-whisper/distil-large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5) | final re-decode on stop | ~2.9 GB |
| `hybrid` (default) | `nemotron` partials + `distil-v3.5` final | **recommended** | both |
| `spokenly` post | [spokenly/cleanup-1-gguf](https://huggingface.co/spokenly/cleanup-1-gguf) | optional punctuation/number cleanup (llama.cpp) | ~610 MB |

The stack is English-only: Nemotron is an English streaming model and Whisper is decoded with `language="en"`.

### Post-processing modes

| Mode | Effect |
| --- | --- |
| `raw` | ASR text unchanged (default) |
| `regex` | strip `um/uh/erm/hmm`, collapse immediate word repeats |
| `map` | `regex` + your replace map at `~/.cache/stt-stack/replace_map.json` (`[["pattern", "replacement"], ...]`) |
| `spokenly` | `map` + spokenly cleanup-1 GGUF through `llama-server`, with guards (rejects assistant-style rewrites, big length changes, low word overlap) |

`spokenly` needs a `llama-server` binary from [llama.cpp](https://github.com/ggml-org/llama.cpp) (set `STT_LLAMA_SERVER=/path/to/llama-server` or put it on `PATH`). The GGUF is downloaded on first use. On GPU llama.cpp offloads by default (`-ngl 99`); on CPU it runs with `-ngl 0`.

## CPU vs GPU

Everything runs on either device. Set `STT_DEVICE=auto|cpu|cuda` (default `auto` picks CUDA when available).

Measured on an 11 s speech clip (the JFK sample):

| Setup | Live partials | Final after stop |
| --- | --- | --- |
| 6 vCPU, CPU only (`hybrid`) | first partial ~1.7 s, updates throughout | **15.2 s** (distil re-decode dominates) |
| 6 vCPU, CPU only (`nemotron`) | first partial ~1.7 s | **3.6 s** (stream final, 1.5 s tail pad) |
| RTX 2060 6 GB, `hybrid` (our production box) | first partial ~1.7 s | **0.33 s** |

The packaged code in this repository was run end-to-end on CPU (torch 2.16.0+cpu, transformers 5.27.1, 6 vCPU) including the browser UI, CLI, partials and the spokenly cleanup. The GPU row is the same stack running in our production fleet on an RTX 2060 6 GB. Model load on the CPU box: Nemotron 3.9 s, Distil-Whisper 1.4 s; both stay resident (~6 GB RAM in total).

**Recommendation:** on a GPU use `hybrid`. On CPU `hybrid` works but the final re-decode takes roughly 1.4× the audio duration; `--model nemotron` gives immediate partials and a fast final with slightly less punctuation.

## Configuration

All settings are environment variables.

| Variable | Default | Meaning |
| --- | --- | --- |
| `STT_HOST` | `127.0.0.1` | bind address (Docker sets `0.0.0.0`) |
| `STT_PORT` | `8766` | HTTP + WebSocket port |
| `STT_DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `STT_DEFAULT_MODEL` | `hybrid` | model used when the request names none |
| `STT_POST` | `raw` | default post mode |
| `STT_MAX_SESSIONS` | `6` | concurrent WebSocket utterances |
| `STT_HOME` | `~/.cache/stt-stack` | cache root (HF cache, replace map, llama log) |
| `STT_PRELOAD` | `nemotron,distil-v3.5` | models loaded at server start (empty to lazy-load) |
| `STT_HYBRID_LIVE` / `STT_HYBRID_FINAL` | `nemotron` / `distil-v3.5` | the hybrid pair |
| `STT_LOOKAHEAD` | `6` | Nemotron lookahead tokens (supported: 0, 1, 6, 13) |
| `STT_PARTIAL_TAIL` | `pause` | `pause` flushes the trailing word after ~1 s silence; `always`; `word` |
| `STT_PAUSE_FLUSH_MS` | `1000` | silence (ms) before a pause flush |
| `STT_MAP_FILE` | `$STT_HOME/replace_map.json` | replace map for `post=map` |
| `STT_CLEANUP_PRELOAD` | empty | e.g. `spokenly` to start llama-server at boot |
| `STT_CLEANUP_NGL` | `auto` | llama.cpp GPU layers (`99` on CUDA, `0` on CPU) |
| `STT_LLAMA_SERVER` | `llama-server` on PATH | path to the llama.cpp server binary |
| `HF_HOME` | `$STT_HOME/hf` | Hugging Face cache directory |

## Repository layout

```
src/stt_stack/
  server.py      FastAPI app: WebSocket session, hybrid pipeline, pause flush
  backends.py    Nemotron streaming + Distil-Whisper backends, device handling
  postprocess.py regex/map/LLM cleanup with guards
  protocol.py    WebSocket client, ffmpeg decoding
  cli.py         stt-stack serve | transcribe | download | check
  static/        browser microphone demo
docs/            architecture, protocol, models
tests/           unit + WebSocket protocol tests (no weights required)
Dockerfile, docker-compose.yml
```

## Limitations and roadmap

- English only today. Multi-language Whisper decoding is a small change; a streaming non-English model is research.
- One fixed model pair. The stack deliberately ships only the configuration we have proven; alternative backends we evaluated are not included.
- CPU final re-decode is slow relative to GPU. Quantised Whisper or a smaller final model is the next CPU lever.
- GPU verification in this repo's CI is not automated (CI installs CPU torch and runs the protocol tests).
- The browser page is a demo, not a product: one stream, no history, no authentication.

Improvements are welcome as issues and PRs.

## Credits and licenses

`stt-stack` is Apache-2.0. Model weights keep their own licenses: Nemotron (NVIDIA Open Model License), Distil-Whisper (MIT), spokenly/cleanup-1 (Apache-2.0). Built on transformers, PyTorch, FastAPI, uvicorn and (optionally) llama.cpp. See [NOTICE.md](NOTICE.md).
