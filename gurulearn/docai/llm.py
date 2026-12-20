"""
Local LLM backends for reading fields that have no fixed label or layout.

Default: Ollama on this computer with Qwen3-4B-Instruct-2507 (Apache 2.0,
~2.5 GB, runs on an ordinary 8 GB laptop CPU). Nothing leaves the machine.
Also works with any OpenAI-compatible local server (LM Studio, llama.cpp
server, vLLM) or any Python callable ``prompt -> str``.

Only the standard library is used to talk to the servers.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
import warnings
from typing import Any, Callable

DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
# tried in this order when model="auto": permissive licences first
PREFERRED_MODELS = [
    "qwen3:4b-instruct-2507-q4_K_M", "qwen3:4b-instruct", "qwen3:4b", "qwen3:8b", "qwen3:1.7b",
    "gemma3:4b", "phi4-mini", "llama3.2:3b", "qwen2.5:7b", "qwen2.5:3b", "mistral", "llama3.1:8b",
]
SMALL_MODEL = "qwen3:1.7b"


class LLM:
    """Base class: ``complete(prompt, schema) -> str``."""

    name = "llm"

    def complete(self, prompt: str, schema: dict | None = None, system: str | None = None) -> str:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


def _post(url: str, payload: dict, timeout: float, headers: dict | None = None) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                          **(headers or {})})
    with _no_proxy_opener(url).open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _get(url: str, timeout: float) -> dict:
    with _no_proxy_opener(url).open(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _no_proxy_opener(url: str):
    # local servers must not go through a corporate proxy
    if re.match(r"https?://(localhost|127\.|0\.0\.0\.0|\[::1\])", url):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


class OllamaLLM(LLM):
    def __init__(self, model: str = "auto", host: str | None = None, timeout: float = 300,
                 temperature: float = 0.0, num_ctx: int = 8192):
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.name = self._pick(model) if model == "auto" else model

    def installed(self) -> list[str]:
        return [m.get("name", "") for m in _get(self.host + "/api/tags", 2).get("models", [])]

    def _pick(self, model: str) -> str:
        try:
            have = self.installed()
        except Exception:  # noqa: BLE001
            return DEFAULT_MODEL
        for want in PREFERRED_MODELS:
            for h in have:
                if h == want or h == want + ":latest" or h.startswith(want + "-") and ":" in want:
                    return h
        return have[0] if have else DEFAULT_MODEL

    def complete(self, prompt: str, schema: dict | None = None, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        payload: dict[str, Any] = {
            "model": self.name, "messages": msgs, "stream": False, "think": False,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
            "format": schema if schema else "json",
        }
        try:
            out = _post(self.host + "/api/chat", payload, self.timeout)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="ignore")
            if "not found" in body and "model" in body:
                raise RuntimeError(f"The model {self.name!r} is not downloaded yet. Run:  "
                                   f"ollama pull {self.name}") from e
            if e.code == 400 and schema:  # old Ollama without JSON-schema output
                payload["format"] = "json"
                payload.pop("think", None)
                out = _post(self.host + "/api/chat", payload, self.timeout)
            else:
                raise
        return out.get("message", {}).get("content", "")


class OpenAICompatibleLLM(LLM):
    """LM Studio (http://localhost:1234/v1), llama.cpp server, vLLM, or any OpenAI-style API."""

    def __init__(self, model: str, base_url: str = "http://localhost:1234/v1",
                 api_key: str | None = None, timeout: float = 300, temperature: float = 0.0):
        self.name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "not-needed")
        self.timeout = timeout
        self.temperature = temperature

    def complete(self, prompt: str, schema: dict | None = None, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        payload: dict[str, Any] = {"model": self.name, "messages": msgs, "temperature": self.temperature}
        if schema:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "fields", "schema": schema}}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            out = _post(self.base_url + "/chat/completions", payload, self.timeout, headers)
        except urllib.error.HTTPError as e:
            if e.code in (400, 422) and schema:
                payload["response_format"] = {"type": "json_object"}
                out = _post(self.base_url + "/chat/completions", payload, self.timeout, headers)
            else:
                raise
        return out["choices"][0]["message"]["content"]


class CallableLLM(LLM):
    def __init__(self, fn: Callable[[str], str]):
        self.fn = fn
        self.name = getattr(fn, "__name__", "custom")

    def complete(self, prompt: str, schema: dict | None = None, system: str | None = None) -> str:
        full = f"{system}\n\n{prompt}" if system else prompt
        out = self.fn(full)
        return out if isinstance(out, str) else json.dumps(out)


def ollama_running(host: str | None = None) -> bool:
    host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    if not host.startswith("http"):
        host = "http://" + host
    try:
        _get(host + "/api/version", 1.0)
        return True
    except Exception:  # noqa: BLE001
        return False


_warned = set()


def get_llm(llm: Any = "auto", model: str = "auto", **kwargs: Any) -> LLM | None:
    """Resolve the ``llm=`` argument.

    * ``"auto"``: Ollama if it is running, otherwise no LLM (rules only).
    * ``"ollama"``, ``"openai"`` / ``"lmstudio"`` / ``"llamacpp"``: that server.
    * ``False`` / ``None``: no LLM.
    * an :class:`LLM` object or any callable ``prompt -> str``.
    """
    if llm is None or llm is False:
        return None
    if isinstance(llm, LLM):
        return llm
    if callable(llm):
        return CallableLLM(llm)
    if isinstance(llm, str):
        kind = llm.lower()
        if kind in ("auto", "ollama"):
            if not ollama_running(kwargs.get("host")):
                if kind == "ollama" or "auto" not in _warned:
                    _warned.add("auto")
                    msg = ("No local LLM found, so only the built-in rules are used (labelled "
                           "fields, dates, amounts, IDs). For any free-form field, install Ollama "
                           f"(https://ollama.com) and run:  ollama pull {DEFAULT_MODEL}")
                    if kind == "ollama":
                        raise RuntimeError("Ollama is not running. " + msg)
                    warnings.warn(msg, stacklevel=3)
                return None
            return OllamaLLM(model=model, **{k: v for k, v in kwargs.items()
                                             if k in ("host", "timeout", "temperature", "num_ctx")})
        if kind in ("openai", "lmstudio", "llamacpp", "llama.cpp", "vllm"):
            default_url = {"lmstudio": "http://localhost:1234/v1",
                           "llamacpp": "http://localhost:8080/v1",
                           "llama.cpp": "http://localhost:8080/v1",
                           "vllm": "http://localhost:8000/v1"}.get(kind, "http://localhost:1234/v1")
            return OpenAICompatibleLLM(model=model if model != "auto" else "local-model",
                                       base_url=kwargs.get("base_url", default_url),
                                       api_key=kwargs.get("api_key"))
    raise ValueError(f"Unknown llm={llm!r}. Use 'auto', 'ollama', 'lmstudio', 'openai', False, "
                     "or a function prompt -> str.")


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ```json fences and chatter)."""
    if not text:
        return {}
    text = re.sub(r"(?s)<think>.*?</think>", "", text).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = text.find("{")
    if start < 0:
        return {}
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                chunk = text[start:i + 1]
                try:
                    return json.loads(chunk)
                except json.JSONDecodeError:
                    try:
                        return json.loads(re.sub(r",\s*([}\]])", r"\1", chunk))
                    except json.JSONDecodeError:
                        return {}
    return {}
