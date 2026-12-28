"""Post-ASR cleanup pipeline (runs on the final transcript).

Modes, cumulative:

  raw        ASR text unchanged
  regex      strip um/uh/erm/hmm + collapse immediate word repeats
  map        regex + deterministic replacement map (``STT_MAP_FILE``)
  spokenly   map + spokenly/cleanup-1 Q8 GGUF through llama-server + guards

The LLM step is optional. It needs a ``llama-server`` binary (llama.cpp) and
downloads a ~610 MB GGUF on first use. Guards reject obviously bad rewrites
(assistant openers, huge length changes, low word overlap) and fall back to the
``map`` text.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request

from .config import Settings

log = logging.getLogger("stt.post")

FILLER_RE = re.compile(r"\b(?:um+|uh+|erm+|hmm+|uhm+|mm+)\b[,.]?\s*", re.I)
REPEAT_RE = re.compile(r"\b([a-z]{2,})(?:[,]?\s+\1\b)+", re.I)
# Spelled tokens where doubling is meaningful ("slash slash", "eight eight").
KEEP_REPEAT = {
    "slash", "dot", "dash", "colon", "zero", "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten", "oh", "had", "that", "bye", "no", "very",
}
OPENER_RE = re.compile(
    r"^\s*(?:sure[!,.]?|okay[!,.]?|here(?:'s| is)[^:\n]*:|cleaned(?: up)? text:)\s*", re.I
)


def _spokenly_prompt(text: str) -> str:
    return "tone: casual\ntext: %s\nout:" % text


LLMS = {
    "spokenly": dict(
        label="spokenly/cleanup-1 Q8 (Qwen3-0.6B)",
        repo="spokenly/cleanup-1-gguf",
        file="cleanup-1-q8_0.gguf",
        prompt=_spokenly_prompt,
        stop=["\ntext:", "\n\n", "<|endoftext|>"],
        est_mib=900,
    ),
}

MODES = ["raw", "regex", "map"] + list(LLMS)


class PostProcessor:
    def __init__(self, settings: Settings, device: str = "cpu"):
        self.settings = settings
        self.device = device
        self.map_file = settings.map_file
        self.port = settings.cleanup_port
        self.lock = threading.Lock()
        self.proc = None
        self.key = None
        self.load_s = None
        self.ngl = self._resolve_ngl()

    # ------------------------------------------------------------- cleanup map
    def load_map(self) -> list:
        try:
            with open(self.map_file) as f:
                return json.load(f)
        except FileNotFoundError:
            self.map_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.map_file, "w") as f:
                json.dump([], f, indent=1)
            return []

    def map_clean(self, text: str) -> str:
        for pat, rep in self.load_map():
            text = re.sub(pat, rep, text, flags=re.I)
        return text

    # ------------------------------------------------------------- regex cleanup
    @staticmethod
    def regex_clean(text: str) -> str:
        text = FILLER_RE.sub("", text)
        text = REPEAT_RE.sub(lambda m: m.group(0) if m.group(1).lower() in KEEP_REPEAT else m.group(1), text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        text = re.sub(r"^\s*[,.]\s*", "", text)
        if text and text[0].islower() and any(c.isupper() for c in text[1:]):
            text = text[0].upper() + text[1:]
        return text

    # ------------------------------------------------------------- LLM cleanup
    def _resolve_ngl(self) -> str:
        if self.settings.cleanup_ngl != "auto":
            return self.settings.cleanup_ngl
        return "99" if self.device == "cuda" else "0"

    def _llama_bin(self) -> str:
        candidate = self.settings.llama_server or shutil.which("llama-server")
        if not candidate or not (os.path.isfile(candidate) or shutil.which(candidate)):
            raise RuntimeError(
                "cleanup needs llama-server (llama.cpp). Install it, add it to PATH, "
                "or set STT_LLAMA_SERVER to its path."
            )
        return candidate

    def _gguf(self) -> str:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(self.settings.cleanup_model, self.settings.cleanup_file)

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as r:
                return r.status == 200
        except Exception:
            return False

    def stop_llama(self) -> None:
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except Exception:
                self.proc.kill()
        self.proc = None
        self.key = None

    def ensure_llama(self, key: str) -> None:
        if self.key == key and self.proc and self.proc.poll() is None:
            return
        self.stop_llama()
        path = self._gguf()
        args = [
            self._llama_bin(),
            "-m", path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-ngl", self.ngl,
            "-c", "2048",
            "-np", "1",
            "--no-webui",
        ]
        log_file = open(os.path.join(self.settings.home, f"llama-{key}.log"), "w")
        t0 = time.time()
        self.proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT)
        while time.time() - t0 < 120:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited ({self.proc.returncode}); see llama-{key}.log")
            if self._healthy():
                self.key = key
                self.load_s = round(time.time() - t0, 1)
                log.info("llama-server %s up in %ss", key, self.load_s)
                return
            time.sleep(0.3)
        self.stop_llama()
        raise RuntimeError("llama-server did not become healthy in time")

    def complete(self, key: str, text: str) -> str:
        spec = LLMS[key]
        with self.lock:
            self.ensure_llama(key)
            body = json.dumps(
                {
                    "prompt": spec["prompt"](text),
                    "temperature": 0,
                    "top_k": 1,
                    "n_predict": max(64, int(len(text.split()) * 3) + 32),
                    "stop": spec["stop"],
                    "cache_prompt": True,
                }
            ).encode()
            request = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/completion", body, {"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=60) as r:
                return json.load(r)["content"]

    # ------------------------------------------------------------- modes / guard
    def modes_info(self) -> list[dict]:
        out = [
            {"key": "raw", "label": "raw ASR"},
            {"key": "regex", "label": "regex fillers/repeats"},
            {"key": "map", "label": "regex + custom replace map"},
        ]
        llama = self.settings.llama_server or shutil.which("llama-server") or ""
        for key, spec in LLMS.items():
            out.append(
                {
                    "key": key,
                    "label": spec["label"] + " (+map, guards)",
                    "available": bool(llama),
                    "note": "" if llama else "llama-server not found (set STT_LLAMA_SERVER or install llama.cpp)",
                    "est_mib": spec["est_mib"],
                }
            )
        return out

    def runner_info(self) -> dict:
        return {
            "running": self.key,
            "pid": self.proc.pid if self.proc else None,
            "ngl": self.ngl,
            "load_s": self.load_s,
            "port": self.port,
        }

    @staticmethod
    def guard(src: str, out: str) -> tuple[str, str]:
        o = OPENER_RE.sub("", out.strip()).strip().strip('"').strip()
        if not o:
            return src, "empty->fallback"
        ratio = len(o) / max(1, len(src))
        if ratio < 0.5 or ratio > 1.6:
            return src, "len_ratio %.2f->fallback" % ratio
        sw, ow = re.findall(r"[a-z0-9]+", src.lower()), re.findall(r"[a-z0-9]+", o.lower())
        if sw and ow:
            ss, os_ = set(sw), set(ow)
            kept = sum(1 for w in sw if w in os_) / len(sw)
            novel = sum(1 for w in ow if w in ss) / len(ow)
            if max(kept, novel) < 0.6:
                return src, "overlap %.2f/%.2f->fallback" % (kept, novel)
        return o, "ok"

    def postprocess(self, text: str, mode: str = "raw") -> dict:
        t0 = time.time()
        if mode in (None, "", "off", "raw"):
            return {"mode": "raw", "text": text, "ms": 0, "guard": None}
        if mode not in MODES:
            return {"mode": mode, "text": text, "ms": 0, "guard": "unknown mode"}
        t = self.regex_clean(text)
        if mode != "regex":
            t = self.map_clean(t)
        guard = None
        if mode in LLMS and t.strip():
            try:
                out = self.complete(mode, t)
                t, guard = self.guard(t, out)
                if guard != "ok":
                    guard += " (llm: %r)" % out[:120]
            except Exception as ex:
                log.exception("cleanup %s failed", mode)
                guard = "error: %r" % ex
        return {"mode": mode, "text": t, "ms": int((time.time() - t0) * 1000), "guard": guard}
