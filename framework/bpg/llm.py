"""Batched, cached LLM calls shared by every LLM-backed module.

The cache is keyed by (model, prompt, decoding params), so a replay that is
re-run -- or a module evaluated offline and then online on the same state --
never pays for the same call twice, and results are reproducible from disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """First JSON object in ``text``; tolerant of code fences and trailing prose."""
    if not text:
        return None
    cleaned = text.replace("```json", "").replace("```", "")
    found = _JSON_RE.search(cleaned)
    if not found:
        return None
    blob = found.group(0)
    for candidate in (blob, blob[: blob.rfind("}") + 1]):
        try:
            value = json.loads(candidate)
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            continue
    return None


class LLMRunner:
    def __init__(self, spec: str, cache_path: str | Path, workers: int = 32):
        os.environ.setdefault("OPENAI_API_KEY", "dummy")
        self.spec = spec
        self.client = None
        self.endpoint = None
        if spec.startswith("openai@"):
            # Talk to the OpenAI-compatible server directly: the legacy openai
            # SDK in this env serialises every request behind a global lock,
            # which left the server with one request in flight.
            base_url, self.model_id = spec.split("@", 1)[1].rsplit(":", 1)
            self.endpoint = base_url.rstrip("/") + "/chat/completions"
            import requests
            self._session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
            self._session.mount("http://", adapter)
        else:
            from experiments.model_clients import make_model_client
            self.client = make_model_client(spec)
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(errors="ignore").splitlines():
                try:
                    row = json.loads(line)
                    self._cache[row["key"]] = row["text"]
                except (json.JSONDecodeError, KeyError):
                    continue
        self.calls = 0

    def _key(self, prompt: str, max_tokens: int, temperature: float, seed: int) -> str:
        raw = json.dumps([self.spec, prompt, max_tokens, temperature, seed], ensure_ascii=False)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def one(self, prompt: str, max_tokens: int = 256, temperature: float = 0.0, seed: int = 0) -> str:
        key = self._key(prompt, max_tokens, temperature, seed)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        try:
            if self.endpoint is not None:
                resp = self._session.post(self.endpoint, timeout=300, json={
                    "model": self.model_id, "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens, "temperature": temperature, "top_p": 1.0, "seed": seed})
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"].strip()
            else:
                text = self.client.generate(prompt, temperature=temperature, max_tokens=max_tokens, top_p=1.0)
        except Exception as exc:  # a failed call is recorded as empty, never cached
            return f"__ERROR__ {type(exc).__name__}: {exc}"
        with self._lock:
            self._cache[key] = text
            with self.cache_path.open("a") as sink:
                sink.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
            self.calls += 1
        return text

    def many(self, prompts: Sequence[str], max_tokens: int = 256, temperature: float = 0.0,
             seed: int = 0) -> List[str]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(lambda p: self.one(p, max_tokens, temperature, seed), prompts))
