"""WebSocket protocol tests using an in-memory fake manager (no model weights)."""

import threading
import time

from fastapi.testclient import TestClient

from stt_stack.config import Settings
from stt_stack.server import create_app


class FakeBackend:
    def __init__(self, key, mode):
        self.key = key
        self.label = key
        self.mode = mode
        self.loaded = True
        self.est_mib = 1
        self.vram_mib = None
        self.load_s = 0.1
        self.active = 0
        self.last_used = 0.0
        self.error = None
        self.note = ""
        self.lock = threading.Lock()

    def stream(self, wait, buf_ref, on_piece, on_full=None):
        seen = 0
        while wait(seen + 3200):
            seen += 3200
            on_piece("hello " * (seen // 3200))
            time.sleep(0.01)
        return "hello world"

    def transcribe(self, audio):
        return "hello world"


class FakeManager:
    device = "cpu"

    def __init__(self):
        self.models = {"nemotron": FakeBackend("nemotron", "stream"), "distil-v3.5": FakeBackend("distil-v3.5", "pseudo")}
        self.loading = None

    def get(self, key):
        return self.models[key]

    def ensure(self, key, protect=()):
        b = self.get(key)
        b.loaded = True
        return b

    def unload(self, key):
        self.get(key).loaded = False

    def info(self):
        return [
            {
                "key": m.key, "label": m.label, "hf_id": "", "mode": m.mode, "loaded": m.loaded,
                "est_mib": m.est_mib, "vram_mib": m.vram_mib, "load_s": m.load_s,
                "partial_every_s": None, "active": m.active, "error": m.error, "note": m.note,
                "device": "cpu", "dtype": "float32",
            }
            for m in self.models.values()
        ]


def make_client(tmp_path):
    settings = Settings(home=tmp_path, preload=(), cleanup_preload="", map_file=tmp_path / "map.json")
    app = create_app(settings, manager=FakeManager())
    return TestClient(app)


def test_health(tmp_path):
    with make_client(tmp_path) as client:
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["device"] == "cpu"
        assert body["default_model"] == "hybrid"


def test_websocket_hybrid_roundtrip(tmp_path):
    with make_client(tmp_path) as client:
        with client.websocket_connect("/ws?model=hybrid&post=raw") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready" and ready["model"] == "hybrid"
            ws.send_json({"type": "start"})
            started = ws.receive_json()
            assert started["type"] == "started"
            ws.send_bytes(b"\x00\x00" * 6400)
            ws.send_json({"type": "stop"})
            messages = []
            deadline = time.time() + 10
            while time.time() < deadline:
                message = ws.receive_json()
                messages.append(message)
                if message["type"] == "final":
                    break
            assert messages[-1]["type"] == "final"
            assert messages[-1]["text"] == "hello world"
            assert messages[-1]["model"] == "hybrid"
