"""ASR backends: Nemotron streaming partials + Distil-Whisper final re-decode.

Two models, one configuration:

* ``nemotron``     — nvidia/nemotron-speech-streaming-en-0.6b. Cache-aware RNNT
                    streamed chunk by chunk through ``model.generate`` so the
                    client sees live, provisional partials while speaking.
* ``distil-v3.5``  — distil-whisper/distil-large-v3.5. Not streamed; on mic
                    stop the buffered utterance is decoded once for the final.

Both backends run on CPU (float32) or CUDA (Nemotron stays float32 like the
reference configuration; Whisper uses float16 on GPU).
"""

from __future__ import annotations

import copy
import gc
import logging
import os
import threading
import time

import numpy as np
import torch

from .config import Settings

log = logging.getLogger("stt.backends")
SR = 16000


def resolve_device(pref: str) -> str:
    pref = (pref or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "STT_DEVICE=cuda was requested but CUDA is not available. "
                "Install a CUDA build of torch and an NVIDIA driver, or use STT_DEVICE=cpu."
            )
        return "cuda"
    if pref in ("", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise RuntimeError("STT_DEVICE must be one of: auto, cpu, cuda (got %r)" % pref)


def vram_free_mib():
    """(free_mib, total_mib) on CUDA, or (None, None) on CPU."""
    if not torch.cuda.is_available():
        return None, None
    free, total = torch.cuda.mem_get_info()
    return free // 2**20, total // 2**20


def device_info(device: str) -> dict:
    info = {"device": device}
    if device == "cuda" and torch.cuda.is_available():
        free, total = vram_free_mib()
        info.update(
            name=torch.cuda.get_device_name(0),
            vram_free_mib=free,
            vram_total_mib=total,
            torch_alloc_mib=torch.cuda.memory_allocated() // 2**20,
            torch_reserved_mib=torch.cuda.memory_reserved() // 2**20,
        )
    else:
        info.update(name="cpu")
    return info


class Backend:
    key = ""
    label = ""
    hf_id = ""
    mode = "pseudo"  # "stream" or "pseudo"
    est_mib = 2000
    note = ""
    partial_every_s = None
    dtype_name = "float32"

    def __init__(self, settings: Settings, device: str):
        self.settings = settings
        self.device = device
        self.model = None
        self.processor = None
        self.loaded = False
        self.load_s = None
        self.vram_mib = None
        self.last_used = 0.0
        self.active = 0
        self.error = None
        self.lock = threading.Lock()

    @property
    def dtype(self) -> torch.dtype:
        if self.device == "cuda" and self.dtype_name == "float16":
            return torch.float16
        return torch.float32

    def info(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "hf_id": self.hf_id,
            "mode": self.mode,
            "loaded": self.loaded,
            "est_mib": self.est_mib,
            "vram_mib": self.vram_mib,
            "load_s": self.load_s,
            "partial_every_s": self.partial_every_s,
            "active": self.active,
            "error": self.error,
            "note": self.note,
            "device": self.device,
            "dtype": "float16" if self.dtype == torch.float16 else "float32",
        }

    def _load(self) -> None:
        raise NotImplementedError

    def load(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
        else:
            before = 0
        t0 = time.time()
        self._load()
        if self.device == "cuda":
            torch.cuda.synchronize()
            self.vram_mib = int((torch.cuda.memory_allocated() - before) / 2**20)
        self.load_s = round(time.time() - t0, 1)
        self.loaded = True
        self.error = None
        self.last_used = time.time()
        log.info(
            "loaded %s on %s in %ss%s",
            self.key,
            self.device,
            self.load_s,
            f", +{self.vram_mib} MiB" if self.vram_mib is not None else "",
        )

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self.loaded = False
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        log.info("unloaded %s", self.key)

    def transcribe(self, audio: np.ndarray) -> str:
        raise NotImplementedError


class _FullStreamer:
    """TextIteratorStreamer that also reports the full decoded hypothesis.

    TextIteratorStreamer only flushes text up to the last whitespace token, so
    the trailing word is held back until the next word starts. The extra
    callback lets the pause-flush logic see the complete hypothesis.
    """

    def __new__(cls, tok, on_full, **kw):
        from transformers import TextIteratorStreamer

        class _Streamer(TextIteratorStreamer):
            def put(s, value):
                v = value[0] if len(value.shape) > 1 else value
                s._all.extend(v.tolist())
                if on_full is not None:
                    try:
                        on_full(s.tokenizer.decode(s._all, **s.decode_kwargs).strip())
                    except Exception:
                        log.exception("on_full failed")
                super().put(value)

        streamer = _Streamer(tok, **kw)
        streamer._all = []
        return streamer


class Nemotron(Backend):
    key = "nemotron"
    label = "Nemotron Speech Streaming EN 0.6B"
    hf_id = "nvidia/nemotron-speech-streaming-en-0.6b"
    mode = "stream"
    est_mib = 2500
    dtype_name = "float32"  # reference configuration keeps Nemotron in fp32

    def __init__(self, settings: Settings, device: str):
        super().__init__(settings, device)
        self.note = "cache-aware RNNT, lookahead %s" % settings.lookahead

    def _load(self) -> None:
        from transformers import AutoModelForRNNT, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.hf_id)
        self.processor.set_num_lookahead_tokens(int(self.settings.lookahead))
        self.model = AutoModelForRNNT.from_pretrained(self.hf_id, dtype=self.dtype).to(self.device).eval()
        self.note = "cache-aware RNNT, %s ms latency" % self.processor.streaming_latency_ms

    def stream(self, wait, buf_ref, on_piece, on_full=None):
        """Incrementally decode PCM as it arrives.

        wait(n) blocks until the buffer has n samples (False if stopped short);
        buf_ref() returns the float32 buffer; on_piece(text) fires per update.
        Returns the final text when the stream ends.
        """
        p, dt = self.processor, self.dtype
        if not wait(p.num_samples_first_audio_chunk):
            return ""
        first = p(
            buf_ref()[: p.num_samples_first_audio_chunk],
            sampling_rate=SR,
            is_streaming=True,
            is_first_audio_chunk=True,
            return_tensors="pt",
        ).to(self.device, dtype=dt)

        def gen():
            yield first.input_features[:, : p.num_mel_frames_first_audio_chunk, :]
            hop, n_fft = p.feature_extractor.hop_length, p.feature_extractor.n_fft
            mel_idx = p.num_mel_frames_first_audio_chunk
            while True:
                s = mel_idx * hop - n_fft // 2
                e = s + p.num_samples_per_audio_chunk
                if not wait(e):
                    return
                x = p(
                    buf_ref()[s:e],
                    sampling_rate=SR,
                    is_streaming=True,
                    is_first_audio_chunk=False,
                    return_tensors="pt",
                ).to(self.device, dtype=dt)
                yield x.input_features
                mel_idx += p.num_mel_frames_per_audio_chunk

        streamer = _FullStreamer(p.tokenizer, on_full, skip_special_tokens=True)
        out = {}
        model = copy.copy(self.model)  # per-session streaming flags, shared weights

        def _gen():
            try:
                with torch.inference_mode():
                    out["r"] = model.generate(
                        **{**first, "input_features": gen(), "streamer": streamer},
                        return_dict_in_generate=True,
                    )
            except Exception as ex:  # pragma: no cover - surfaced to the session
                log.exception("nemotron generate failed")
                out["err"] = ex
                streamer.end()

        thread = threading.Thread(target=_gen, daemon=True)
        thread.start()
        text = ""
        for piece in streamer:
            if piece:
                text += piece
                on_piece(text.strip())
        thread.join()
        if "err" in out:
            raise out["err"]
        if "r" in out:
            try:
                decoded = p.decode(out["r"].sequences, skip_special_tokens=True)
                text = decoded[0] if isinstance(decoded, list) else decoded
            except Exception as ex:  # pragma: no cover
                log.warning("decode fallback: %s", ex)
        return text.strip()

    def transcribe(self, audio: np.ndarray) -> str:
        buf = np.concatenate([audio.astype(np.float32), np.zeros(int(1.5 * SR), np.float32)])
        return self.stream(lambda n: len(buf) >= n, lambda: buf, lambda _t: None)


class DistilWhisper(Backend):
    key = "distil-v3.5"
    label = "Distil-Whisper large-v3.5"
    hf_id = "distil-whisper/distil-large-v3.5"
    mode = "pseudo"
    est_mib = 1700
    dtype_name = "float16"  # fp16 on CUDA, fp32 on CPU

    def __init__(self, settings: Settings, device: str):
        super().__init__(settings, device)
        self.note = "re-decodes the buffered utterance once on stop"

    def _load(self) -> None:
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.hf_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(self.hf_id, dtype=self.dtype).to(self.device).eval()

    def transcribe(self, audio: np.ndarray) -> str:
        long = len(audio) > 30 * SR
        kw = dict(truncation=False, padding="longest", return_attention_mask=True) if long else {}
        x = self.processor(audio, sampling_rate=SR, return_tensors="pt", **kw).to(self.device)
        x["input_features"] = x["input_features"].to(self.dtype)
        gk = dict(language=self.settings.language, task="transcribe")
        if long:
            gk["return_timestamps"] = True
        with torch.inference_mode():
            out = self.model.generate(**x, **gk)
        return self.processor.batch_decode(out, skip_special_tokens=True)[0].strip()


def registry(settings: Settings, device: str) -> list[Backend]:
    return [Nemotron(settings, device), DistilWhisper(settings, device)]


class ModelManager:
    """Owns the backends and their lifetimes.

    On CUDA an idle, un-pinned model may be unloaded to make VRAM room for a
    newly requested one. On CPU all models stay resident (RAM is plentiful and
    reloading a model is slow).
    """

    def __init__(self, settings: Settings, device: str | None = None):
        self.settings = settings
        self.device = resolve_device(settings.device if device is None else device)
        self.models = {b.key: b for b in registry(settings, self.device)}
        self.mlock = threading.RLock()
        self.loading = None

    def get(self, key: str) -> Backend:
        if key not in self.models:
            raise KeyError("unknown model %r (available: %s)" % (key, ", ".join(self.models)))
        return self.models[key]

    def ensure(self, key: str, protect: tuple[str, ...] = ()) -> Backend:
        b = self.get(key)
        with self.mlock:
            if b.loaded:
                b.last_used = time.time()
                return b
            if self.device == "cuda":
                need = b.est_mib + 400
                while (vram_free_mib()[0] or 0) < need:
                    candidates = [
                        m for m in self.models.values() if m.loaded and m.active == 0 and m.key not in protect
                    ]
                    if not candidates:
                        break
                    victim = min(candidates, key=lambda m: m.last_used)
                    log.info("evicting %s to fit %s", victim.key, key)
                    victim.unload()
                free = vram_free_mib()[0] or 0
                if free < b.est_mib:
                    b.error = "not enough VRAM: free %s MiB < ~%s MiB" % (free, b.est_mib)
                    raise RuntimeError(b.error)
            self.loading = key
            try:
                b.load()
            except Exception as ex:
                b.error = repr(ex)[:300]
                b.unload()
                raise
            finally:
                self.loading = None
            return b

    def unload(self, key: str) -> None:
        b = self.get(key)
        with self.mlock:
            if b.active:
                raise RuntimeError("model busy (%d sessions)" % b.active)
            if b.loaded:
                b.unload()

    def info(self) -> list[dict]:
        return [m.info() for m in self.models.values()]
