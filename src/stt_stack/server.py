"""FastAPI + WebSocket server for the streaming speech-to-text stack."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from .backends import ModelManager, device_info, resolve_device
from .config import Settings
from .postprocess import MODES, PostProcessor

log = logging.getLogger("stt")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000


class AppState:
    def __init__(self, settings: Settings, manager: ModelManager, post: PostProcessor):
        self.settings = settings
        self.manager = manager
        self.post = post
        self.device = manager.device
        self.active = {"n": 0, "total": 0}
        self.sessions_sem = threading.BoundedSemaphore(settings.max_sessions)
        self.t0 = time.time()
        self.hybrid_live = settings.hybrid_live
        self.hybrid_final = settings.hybrid_final
        self.default_model = settings.default_model
        self.default_post = settings.default_post

    @property
    def max_sessions(self) -> int:
        return self.settings.max_sessions


class Session:
    def __init__(self, state: AppState, sid, loop, send, backend, post, final_backend=None):
        self.state = state
        self.sid = sid
        self.loop = loop
        self.send = send
        self.b = backend
        self.post = post
        self.fb = final_backend
        self.last_partial = ""
        self.final_sent = False
        if final_backend is not None:
            final_backend.active += 1
            final_backend.last_used = time.time()
        self.buf = np.zeros(0, dtype=np.float32)
        self.cv = threading.Condition()
        self.stopped = False
        self.full = ""
        self.held = ""
        self.flushed = ""
        self.paused = False
        self.peak = 0.0
        self.t_last_pcm = time.time()
        self.stall_padded = False
        self.plock = threading.Lock()
        self.pause_flushes = 0
        self.t_start = time.time()
        self.t_stop = None
        self.audio_s = 0
        backend.active += 1
        backend.last_used = time.time()
        threading.Thread(target=self.run, daemon=True).start()

    # ----------------------------------------------------------- audio intake
    def push(self, pcm16: bytes) -> None:
        audio = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        with self.cv:
            self.buf = np.concatenate([self.buf, audio])
            self.cv.notify_all()
            self.t_last_pcm = time.time()
            self.stall_padded = False

    def stop(self) -> None:
        with self.cv:
            self.audio_s = len(self.buf) / SR
            self.t_stop = time.time()
            if self.b.mode == "stream" and self.fb is None:
                pad = self.state.settings.tail_pad_s
                if pad > 0:
                    self.buf = np.concatenate([self.buf, np.zeros(int(pad * SR), np.float32)])
            self.stopped = True
            self.cv.notify_all()

    def _wait(self, n: int) -> bool:
        with self.cv:
            while len(self.buf) < n and not self.stopped:
                self.cv.wait(0.5)
            return len(self.buf) >= n

    # ----------------------------------------------------------- message emit
    def _emit(self, message: dict) -> None:
        message.setdefault("model", "hybrid" if self.fb is not None else self.b.key)
        asyncio.run_coroutine_threadsafe(self.send(message), self.loop)

    def _partial(self, text: str, flush: bool = False) -> None:
        s = self.state.settings
        with self.plock:
            if self.final_sent:
                return
            if not flush:
                self.held = text
                if s.partial_tail == "always" or (s.partial_tail == "pause" and self.paused):
                    text = self.full or text
                if self.flushed and len(text) < len(self.flushed) and self.flushed.startswith(text):
                    return
            if text == self.last_partial:
                return
            self.last_partial = text
            if flush:
                self.flushed = text
                self.pause_flushes += 1
            self._emit(
                {
                    "type": "partial",
                    "id": self.sid,
                    "text": text,
                    "provisional": True,
                    "partial_model": self.b.key,
                    **({"pause_flush": True} if flush else {}),
                }
            )

    def _on_full(self, text: str) -> None:
        s = self.state.settings
        self.full = text
        if s.partial_tail == "always" or (s.partial_tail == "pause" and self.paused):
            if text and text != self.last_partial:
                self._partial(text, flush=True)

    def _tail_silent_ms(self) -> float:
        s = self.state.settings
        with self.cv:
            n = int(min(len(self.buf), SR * (s.pause_flush_ms / 1000 + 0.6)))
            tail = self.buf[len(self.buf) - n:] if n else self.buf[:0]
        frames = tail[: len(tail) // 320 * 320].reshape(-1, 320)
        if not len(frames):
            return 0
        rms = np.sqrt((frames ** 2).mean(1))
        self.peak = max(self.peak, float(rms.max()))
        loud = np.nonzero(rms >= max(s.pause_rms, s.pause_rel * self.peak))[0]
        return (len(rms) if not len(loud) else len(rms) - 1 - loud[-1]) * 20

    def _pause_loop(self) -> None:
        s = self.state.settings
        while not self.stopped and not self.final_sent:
            time.sleep(0.05)
            try:
                if (
                    not self.stall_padded
                    and s.stall_pad_s > 0
                    and len(self.buf)
                    and (time.time() - self.t_last_pcm) * 1000 >= s.pause_flush_ms
                ):
                    with self.cv:
                        if not self.stopped:
                            self.buf = np.concatenate([self.buf, np.zeros(int(s.stall_pad_s * SR), np.float32)])
                            self.stall_padded = True
                            self.cv.notify_all()
                silent = self._tail_silent_ms()
                self.paused = self.stall_padded or (self.peak > 0 and silent >= s.pause_flush_ms)
                if self.paused and self.full and self.full != self.last_partial:
                    self._partial(self.full, flush=True)
            except Exception:
                log.exception("pause loop %s", self.sid)
                return

    def _stream_live(self):
        s = self.state.settings
        if s.partial_tail in ("pause", "always"):
            threading.Thread(target=self._pause_loop, daemon=True).start()
            return self.b.stream(self._wait, lambda: self.buf, self._partial, on_full=self._on_full)
        return self.b.stream(self._wait, lambda: self.buf, self._partial)

    # ----------------------------------------------------------- decode paths
    def run_hybrid(self) -> None:
        b, fb, res = self.b, self.fb, {}

        def _live():
            try:
                res["live"] = self._stream_live() if getattr(b, "key", "") == "nemotron" else b.stream(
                    self._wait, lambda: self.buf, self._partial
                )
            except Exception as ex:
                log.exception("hybrid live failed")
                res["err"] = repr(ex)[:200]

        thread = threading.Thread(target=_live, daemon=True)
        thread.start()
        with self.cv:
            while not self.stopped:
                self.cv.wait(0.5)
            snapshot = self.buf.copy()
        live_at_stop = self.last_partial
        final = ""
        if len(snapshot) >= int(0.2 * SR):
            with fb.lock, torch.inference_mode():
                final = fb.transcribe(snapshot)
        t_asr = time.time()
        post = self.state.post.postprocess(final, self.post) if self.post != "raw" else None
        self.final_sent = True
        self._emit(
            {
                "type": "final",
                "id": self.sid,
                "text": final,
                "post": post,
                "hybrid": True,
                "live_model": b.key,
                "final_model": fb.key,
                "live_text_at_stop": live_at_stop,
                "pause_flushes": self.pause_flushes,
                "audio_s": round(self.audio_s, 2),
                "proc_s": round(time.time() - self.t_start, 2),
                "stop_to_asr_ms": int((t_asr - self.t_stop) * 1000) if self.t_stop else None,
                "stop_to_final_ms": int((time.time() - self.t_stop) * 1000) if self.t_stop else None,
                "model": "hybrid",
                "provisional": False,
                "replaces_partials": True,
            }
        )
        thread.join(15)
        if thread.is_alive():
            log.warning("hybrid %s: live decode still running after 15 s", self.sid)

    def run(self) -> None:
        b = self.b
        try:
            if self.fb is not None and b.mode == "stream":
                self.run_hybrid()
                return
            if b.mode == "stream":
                final = self._stream_live()
            else:
                last = 0
                every = getattr(b, "partial_every_s", None) or self.state.settings.partial_every_s
                while b.mode == "pseudo":
                    with self.cv:
                        while not self.stopped and len(self.buf) < last + int(every * SR):
                            self.cv.wait(0.2)
                        if self.stopped:
                            break
                        snapshot = self.buf.copy()
                    last = len(snapshot)
                    if last < int(0.3 * SR):
                        continue
                    with b.lock, torch.inference_mode():
                        self._partial(b.transcribe(snapshot))
                with self.cv:
                    while not self.stopped:
                        self.cv.wait(0.5)
                    snapshot = self.buf.copy()
                final = ""
                if len(snapshot) >= int(0.2 * SR):
                    with b.lock, torch.inference_mode():
                        final = b.transcribe(snapshot)
            t_asr = time.time()
            post = self.state.post.postprocess(final, self.post) if self.post != "raw" else None
            self._emit(
                {
                    "type": "final",
                    "id": self.sid,
                    "text": final,
                    "post": post,
                    "audio_s": round(self.audio_s, 2),
                    "proc_s": round(time.time() - self.t_start, 2),
                    "stop_to_asr_ms": int((t_asr - self.t_stop) * 1000) if self.t_stop else None,
                    "stop_to_final_ms": int((time.time() - self.t_stop) * 1000) if self.t_stop else None,
                    "provisional": False,
                    "replaces_partials": True,
                }
            )
        except Exception as ex:
            log.exception("session %s failed", self.sid)
            self._emit({"type": "error", "id": self.sid, "message": repr(ex)[:300]})
        finally:
            b.active -= 1
            b.last_used = time.time()
            if self.fb is not None:
                self.fb.active -= 1
                self.fb.last_used = time.time()
            self.state.active["n"] -= 1
            self.state.sessions_sem.release()


def _resolve_post(post: str, modes: list[str], default: str) -> str:
    return post if post in modes else default


def create_app(settings: Settings | None = None, manager: ModelManager | None = None) -> FastAPI:
    """Build the ASGI app. ``manager`` can be injected (tests use a fake one)."""
    s = (settings or Settings.from_env()).prepare()
    device = resolve_device(s.device)
    mgr = manager or ModelManager(s, device)
    post = PostProcessor(s, device)
    state = AppState(s, mgr, post)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        def _preload():
            for key in s.preload:
                if key in mgr.models:
                    try:
                        mgr.ensure(key)
                    except Exception:
                        log.exception("preload %s failed", key)
            if s.cleanup_preload in MODES:
                try:
                    with post.lock:
                        post.ensure_llama(s.cleanup_preload)
                except Exception:
                    log.exception("cleanup preload failed", )

        if s.preload or s.cleanup_preload:
            threading.Thread(target=_preload, daemon=True).start()
        yield

    app = FastAPI(lifespan=lifespan)
    app.state.stt = state

    def _gpu_info() -> dict:
        return device_info(state.device)

    @app.get("/health")
    def health():
        models = mgr.info()
        cleanup = post.runner_info()
        gpu = _gpu_info()
        return JSONResponse(
            {
                "status": "ok",
                "device": state.device,
                "device_info": gpu,
                "default_model": state.default_model,
                "pinned": [m["key"] for m in models if m["key"] in (state.hybrid_live, state.hybrid_final)],
                "hybrid": {
                    "live": state.hybrid_live,
                    "final": state.hybrid_final,
                    "default_post": state.default_post,
                    "partials": "provisional",
                },
                "loaded": [m["key"] for m in models if m["loaded"]],
                "available": [m["key"] for m in models],
                "loading": getattr(mgr, "loading", None),
                "cleanup": cleanup,
                "active_sessions": state.active["n"],
                "max_sessions": state.max_sessions,
                "total_sessions": state.active["total"],
                "uptime_s": round(time.time() - state.t0),
                "protocol": "ws /ws?model=<key>&post=<mode>: PCM s16le mono 16kHz binary; {type:start|stop}",
            }
        )

    @app.get("/api/models")
    def api_models():
        return {
            "models": mgr.info(),
            "post": post.modes_info(),
            "default_model": state.default_model,
            "default_post": state.default_post,
            "hybrid": {
                "key": "hybrid",
                "label": "Hybrid: %s partials (provisional) -> %s on stop" % (state.hybrid_live, state.hybrid_final),
                "live": state.hybrid_live,
                "final": state.hybrid_final,
            },
            "device": device_info(state.device),
        }

    @app.post("/api/models/{key}/{action}")
    async def api_model_action(key: str, action: str):
        try:
            if action == "load":
                await asyncio.to_thread(mgr.ensure, key)
            elif action == "unload":
                await asyncio.to_thread(mgr.unload, key)
            else:
                raise HTTPException(404)
        except (KeyError, RuntimeError) as ex:
            return JSONResponse({"ok": False, "error": str(ex)}, status_code=409)
        return {"ok": True, "models": mgr.info()}

    @app.post("/api/cleanup/stop")
    def api_cleanup_stop():
        with post.lock:
            post.stop_llama()
        return {"ok": True}

    @app.get("/api/post")
    def api_post():
        return {"modes": post.modes_info(), "replace_map": post.load_map()}

    @app.post("/api/post")
    async def api_post_run(request: Request):
        body = await request.json()
        return await asyncio.to_thread(post.postprocess, body.get("text", ""), body.get("mode", "map"))

    @app.get("/")
    def index():
        return FileResponse(os.path.join(HERE, "static", "index.html"), headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ WS
    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        loop = asyncio.get_running_loop()
        lock = asyncio.Lock()
        qp = websocket.query_params
        modes = list(MODES)
        chosen = qp.get("model") or state.default_model
        st = {
            "model": chosen,
            "post": _resolve_post(qp.get("post") or state.default_post, modes, "raw"),
            "b": None,
            "fb": None,
        }

        async def send(message: dict):
            async with lock:
                try:
                    await websocket.send_text(json.dumps(message))
                except Exception:
                    pass

        async def select(key: str):
            if key == "hybrid":
                try:
                    for k in (state.hybrid_live, state.hybrid_final):
                        if not mgr.get(k).loaded:
                            await send({"type": "loading", "model": k, "est_mib": mgr.get(k).est_mib})
                    st["b"] = await asyncio.to_thread(mgr.ensure, state.hybrid_live, (state.hybrid_final,))
                    st["fb"] = await asyncio.to_thread(mgr.ensure, state.hybrid_final, (state.hybrid_live,))
                    st["model"] = "hybrid"
                    await send(
                        {
                            "type": "ready",
                            "model": "hybrid",
                            "mode": "hybrid",
                            "live_model": state.hybrid_live,
                            "final_model": state.hybrid_final,
                            "label": "%s partials (provisional) + %s on stop"
                            % (state.hybrid_live, state.hybrid_final),
                            "partials": "provisional",
                            "post": st["post"],
                            "sample_rate": SR,
                            "format": "pcm_s16le_mono",
                            "device": state.device,
                        }
                    )
                except Exception as ex:
                    st["b"] = st["fb"] = None
                    await send({"type": "error", "model": key, "message": "load failed: %s" % ex})
                return
            st["fb"] = None
            try:
                b = mgr.get(key)
                if not b.loaded:
                    await send({"type": "loading", "model": key, "est_mib": b.est_mib})
                st["b"] = await asyncio.to_thread(mgr.ensure, key)
                st["model"] = key
                await send(
                    {
                        "type": "ready",
                        "model": key,
                        "mode": st["b"].mode,
                        "label": st["b"].label,
                        "post": st["post"],
                        "sample_rate": SR,
                        "format": "pcm_s16le_mono",
                        "device": state.device,
                    }
                )
            except Exception as ex:
                st["b"] = None
                await send({"type": "error", "model": key, "message": "load failed: %s" % ex})

        await select(st["model"])
        session = None

        def start():
            nonlocal session
            if st["b"] is None or not st["b"].loaded:
                return "model not loaded"
            if st["model"] == "hybrid" and (st["fb"] is None or not st["fb"].loaded):
                return "hybrid final model not loaded"
            if not state.sessions_sem.acquire(blocking=False):
                return "busy: max sessions"
            state.active["n"] += 1
            state.active["total"] += 1
            session = Session(
                state,
                state.active["total"],
                loop,
                send,
                st["b"],
                st["post"],
                st["fb"] if st["model"] == "hybrid" else None,
            )
            return None

        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    if session is None or session.stopped:
                        err = start()
                        if err:
                            await send({"type": "error", "message": err})
                            continue
                        await send({"type": "started", "id": session.sid, "model": st["model"]})
                    session.push(message["bytes"])
                elif message.get("text"):
                    body = json.loads(message["text"])
                    command = body.get("type")
                    if "post" in body:
                        st["post"] = _resolve_post(body["post"], modes, "raw")
                    if command == "start":
                        if body.get("model") and body["model"] != st["model"]:
                            await select(body["model"])
                        elif st["b"] is None or not st["b"].loaded or (
                            st["model"] == "hybrid" and (st["fb"] is None or not st["fb"].loaded)
                        ):
                            await select(st["model"])
                        if session is not None and not session.stopped:
                            session.stop()
                        err = start()
                        await send(
                            {"type": "error", "message": err}
                            if err
                            else {"type": "started", "id": session.sid, "model": st["model"]}
                        )
                    elif command == "stop" and session is not None and not session.stopped:
                        session.stop()
                    elif command == "select" and body.get("model"):
                        await select(body["model"])
                    elif command == "ping":
                        await send({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            if session is not None and not session.stopped:
                session.stop()

    return app
