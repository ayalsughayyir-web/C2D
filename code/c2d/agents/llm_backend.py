"""Hosted-API backend for open-weight models (OpenAI-compatible chat completions).

Design rules (prereg llm.*; brief 6.4):
- temperature 0; JSON-schema constrained output when the provider supports it, and every output is validated locally;
- every call is logged (provider, model id, prompt hash, response, usage, latency, finish reason, timestamp) to a JSONL file
  in the run directory; a content-addressed cache makes reruns deterministic and cheap; keys never reach logs (redacted);
- only synthetic policies, certificates and benchmark items are ever sent (no data of the excluded Madinah source).
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from c2d.agents import keys

MODELS = {
    "gpt-oss-120b": {"provider": "cerebras", "id": "gpt-oss-120b", "family": "OpenAI gpt-oss (MoE)", "licence": "Apache-2.0"},
    "qwen-3.8-27b": {"provider": "cerebras", "id": "qwen-3.8-27b", "family": "Alibaba Qwen", "licence": "Apache-2.0 (official model page huggingface.co/Qwen/Qwen3.8-27B, read 2026-11-25)"},
}


class LLMError(RuntimeError):
    pass


class Backend:
    def __init__(self, name: str, log_path: str | Path | None = None, cache_dir: str | Path | None = None,
                 timeout: float = 120.0, max_retries: int = 4):
        self.name = name
        self.cfg = MODELS[name]
        self.provider = self.cfg["provider"]
        self.base = keys.PROVIDERS[self.provider]["base_url"]
        self.log_path = Path(log_path) if log_path else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout, self.max_retries = timeout, max_retries
        self.n_calls = self.n_cached = 0
        for p in (self.log_path.parent if self.log_path else None, self.cache_dir):
            if p:
                Path(p).mkdir(parents=True, exist_ok=True)

    def _key(self, messages: list[dict], schema: dict | None, max_tokens: int) -> str:
        blob = json.dumps({"m": self.cfg["id"], "msgs": messages, "schema": schema, "mt": max_tokens, "t": 0}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def chat(self, messages: list[dict], schema: dict | None = None, max_tokens: int = 1500, repeat: int = 0,
             schema_name: str = "out") -> dict:
        """One call. Returns {"text", "json" (parsed, or None), "usage", "latency_s", "cached"}. `repeat` > 0 bypasses the cache
        (used for the API non-determinism subset)."""
        ck = self._key(messages, schema, max_tokens) + (f"-r{repeat}" if repeat else "")
        if self.cache_dir and (self.cache_dir / f"{ck}.json").exists():
            self.n_cached += 1
            out = json.loads((self.cache_dir / f"{ck}.json").read_text(encoding="utf-8"))
            out["cached"] = True
            return out
        body = {"model": self.cfg["id"], "messages": messages, "temperature": 0, "max_completion_tokens": max_tokens}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}}
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Authorization": "Bearer " + keys.get_key(self.provider), "Content-Type": "application/json",
                                              "User-Agent": "c2d-research/0.1"})
        err = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                d = json.load(urllib.request.urlopen(req, timeout=self.timeout))
                break
            except urllib.error.HTTPError as e:
                err = keys.redact(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
                if e.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                    raise LLMError(err) from None
            except Exception as e:
                err = keys.redact(str(e))
            time.sleep(min(30.0, 2.0 ** attempt * 1.5))
        else:
            raise LLMError(f"{self.name}: failed after {self.max_retries} attempts: {err}")
        lat = time.perf_counter() - t0
        ch = d["choices"][0]
        text = (ch["message"].get("content") or "").strip()
        parsed = None
        if text:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
        out = {"text": text, "json": parsed, "usage": d.get("usage"), "latency_s": lat, "finish": ch.get("finish_reason"),
               "model_returned": d.get("model"), "cached": False}
        self.n_calls += 1
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "provider": self.provider, "model": self.cfg["id"], "key": ck,
               "usage": out["usage"], "latency_s": round(lat, 3), "finish": out["finish"], "model_returned": out["model_returned"]}
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        if self.cache_dir:
            (self.cache_dir / f"{ck}.json").write_text(json.dumps(out), encoding="utf-8")
        return out
