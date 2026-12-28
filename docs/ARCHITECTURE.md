# Architecture

`stt-stack` is one Python service with three parts: ASR backends, a tiny
post-processing pipeline, and a FastAPI server that ties them to a WebSocket
protocol and a browser page.

## The hybrid pipeline

```
PCM 16 kHz s16le ──┬──▶ Nemotron Speech Streaming 0.6B ──▶ provisional partials
                   │        (cache-aware RNNT; chunked streaming decode)
                   └──▶ (on stop) Distil-Whisper large-v3.5 ──▶ raw final text
                                                                    │
                                                        post mode (optional)
                                                        regex → map → spokenly LLM
                                                                    │
                                                                    ▼
                                                                  final
```

Why two models? A streaming RNNT gives word-by-word partials with low latency,
but its final text has weaker punctuation and number formatting than a
Whisper-style encoder-decoder run over the whole utterance. Re-decoding once on
stop gives the quality of Whisper while keeping instant partials. On a GPU the
re-decode takes well under a second for a normal dictation burst.

### Nemotron streaming details

- The model is fed as a streaming feature generator: the first chunk triggers
  the streaming state, then fixed-size chunks follow as they arrive.
- Decoding runs through `transformers`' `generate` with a custom
  `TextIteratorStreamer`. A second callback (`_FullStreamer`) also reports the
  full decoded hypothesis including the trailing word that `TextIteratorStreamer`
  holds back until the next word starts.
- **Pause flush**: after `STT_PAUSE_FLUSH_MS` of trailing silence (adaptive RMS
  threshold) the full hypothesis is emitted as a provisional partial, so the
  last word does not wait for the next word. Set `STT_PARTIAL_TAIL=word` to
  disable, `always` to never hold the trailing word.
- **PCM stall padding**: if the client gates the microphone (no PCM for
  `STT_PAUSE_FLUSH_MS`), the server appends `STT_STALL_PAD_S` of silence once so
  the RNNT gets the right context to emit the last word.
- `STT_LOOKAHEAD` trades latency for accuracy (supported: 0, 1, 6, 13 tokens;
  default 6 = the balanced setting).

### Device handling

- `STT_DEVICE=auto` selects CUDA when `torch.cuda.is_available()` else CPU.
- CPU runs everything in float32. CUDA keeps Nemotron in float32 (as in our
  production config) and runs Whisper in float16.
- On CUDA the model manager checks free VRAM before loading and can evict an
  idle model; on CPU both models stay resident (about 6 GB RAM).
- Optional llama.cpp cleanup: `llama-server` runs on `127.0.0.1:8771`, one
  model at a time, greedy decoding, `-ngl 99` on CUDA or `-ngl 0` on CPU.

## Server

- FastAPI + uvicorn, WebSocket endpoint `/ws`, JSON metadata endpoints, and
  the static browser page at `/`.
- Every WebSocket session has a sender thread that decodes audio and posts
  messages back to the event loop; partials and the final are serialized.
- `STT_MAX_SESSIONS` (default 6) bounds concurrent utterances.
- Models are preloaded in a background thread at startup unless `STT_PRELOAD`
  is empty.

## Post-processing

- `regex`: removes filler words and immediate word repetitions (with a keep-list
  for tokens where repetition is meaningful, e.g. "slash slash").
- `map`: applies user regex replacements from `STT_MAP_FILE`; a good place for
  project names and jargon your dictation hits often.
- `spokenly`: sends the mapped text to a local GGUF cleanup model through
  llama.cpp, then validates the rewrite: strips assistant-style openers, rejects
  output shorter than 0.5× or longer than 1.6× the input, and requires at least
  60% word overlap (either direction). Anything that fails falls back to the
  `map` text and reports the guard reason in `post.guard`.

## Static page

`static/index.html` is a single self-contained page: an AudioWorklet resamples
the microphone to 16 kHz s16le and streams 100 ms chunks over `/ws`; partials
render in italic, the final transcript is prepended to a list. No build step.
