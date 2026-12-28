# WebSocket protocol

Endpoint: `ws://HOST:PORT/ws?model=<model>&post=<mode>`

- `model`: `hybrid` (default), `nemotron`, `distil-v3.5`. Can also be set per
  session with a `{"type":"start","model":"..."}` message.
- `post`: `raw` (default), `regex`, `map`, `spokenly`. Can also be sent as
  `{"type":"post","post":"..."}` at any time before the final is emitted.
- Binary frames are raw PCM: signed 16-bit little-endian, mono, 16 kHz
  (`sample_rate: 16000` in the `ready` message). Any chunk size works
  (100 ms = 3200 bytes is what the browser page sends).

## Message flow

```
client                                            server
  |---- WebSocket connect ------------------------->|
  |<--- {"type":"ready", ...} ----------------------|   (models loaded; may send
  |                                                  |    {"type":"loading"} first)
  |---- {"type":"start"} --------------------------->|
  |<--- {"type":"started","id":N,"model":"hybrid"} --|
  |---- <binary PCM> ------------------------------->|   ... repeatedly ...
  |<--- {"type":"partial","text":"...", ...} --------|   zero or more, provisional
  |---- {"type":"stop"} ---------------------------->|
  |<--- {"type":"final","text":"...", ...} ----------|   exactly one
  |---- {"type":"start"} --------------------------->|   next utterance on same socket
```

If the client sends audio without a preceding `start`, the server starts a
session implicitly. Sending `start` again while a session is active stops the
previous one and opens a new one.

### Server messages

| `type` | Fields |
| --- | --- |
| `ready` | `model`, `mode` (`hybrid` / `stream` / `pseudo`), `label`, `post`, `sample_rate`, `format`, `device`; hybrid also `live_model`, `final_model`, `partials: "provisional"` |
| `loading` | `model`, `est_mib` — model is being loaded; wait for `ready` |
| `started` | `id`, `model` — utterance accepted, send PCM now |
| `partial` | `id`, `text`, `provisional: true`, `partial_model`; `pause_flush: true` after a ~1 s pause |
| `final` | `id`, `text` (raw ASR), `post` (`null` for raw, else `{mode,text,ms,guard}`), `audio_s`, `proc_s`, `stop_to_asr_ms`, `stop_to_final_ms`, `model`; hybrid also `hybrid:true`, `live_model`, `final_model`, `live_text_at_stop` |
| `error` | `message` (e.g. `busy: max sessions`, `load failed: ...`) |
| `pong` | reply to `{"type":"ping"}` |

### Client messages

| Message | Meaning |
| --- | --- |
| `{"type":"start"[,"model":"..."]}` | begin an utterance |
| *binary frame* | PCM audio while recording |
| `{"type":"stop"}` | end the utterance; the server emits `final` |
| `{"type":"post","post":"spokenly"}` | change the post mode for the next final |
| `{"type":"select","model":"nemotron"}` | load/select a model without starting |
| `{"type":"ping"}` | keepalive / liveness check |

## Notes

- Partials are **provisional**. `final` has `replaces_partials: true` and is the
  text to display or store.
- In `hybrid` mode the live partials come from Nemotron and the final comes from
  Distil-Whisper re-decoding the complete utterance. Expect ties or wording
  changes between the last partial and the final.
- When the client stops sending PCM while the mic is still open (for example a
  push-to-talk gate), the server pads ~1.2 s of silence once after `STT_PAUSE_FLUSH_MS`
  so the streaming model can emit the last word.
- Limits: `STT_MAX_SESSIONS` concurrent utterances per server (default 6).
