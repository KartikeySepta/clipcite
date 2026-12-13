"""
Centralized LLM call with multiple swappable backends + automatic fallback.

Every LLM caller in the project (claim_extractor, engine, synthesizer, claim_clusterer)
goes through generate_content(), so provider choice, fallback, and rate-limit handling
live in ONE place.

Backends (set LLM_BACKEND in .env):
  - "gemini"  (default) : Google Gemini            (free tier: 15 req/min)
  - "mistral"           : Mistral API              (OpenAI-compatible)
  - "grok"              : xAI Grok                 (OpenAI-compatible)
  - "ollama"            : LOCAL model via Ollama    (no key, no limits, no cost)
  - "auto"              : try gemini -> mistral -> grok (whichever have keys), then
                          fall through on rate limits. This stacks your free tiers so
                          you rarely wait on any single provider's limit.
  - "gemini,mistral"    : an explicit comma-separated fallback chain of your choosing.

Only the providers whose API key is present are used. Ollama needs a running server.

Per-task routing: generate_content(task=...) reads {TASK}_BACKEND first, so each task can
sit on a different provider. Tasks in use:
  - "extraction"   : claim extraction (the bulk of the token spend — good candidate for local)
  - "adjudication" : claim-merge decisions
  - "synthesis"    : cross-video relationship labels
  - "chat"         : grounded Q&A
  - "gate"         : the clips answer gate (retrieval/clips.py). Route it separately with
                     GATE_BACKEND if you want extraction local and the gate on a cloud
                     model, e.g. EXTRACTION_BACKEND=ollama GATE_BACKEND=gemini.
"""

import json as _json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Retry policy (applies when the WHOLE chain is exhausted in one pass)
MAX_RETRIES = 6
BASE_DELAY = 2.0
MAX_DELAY = 45.0

DEFAULT_MODELS = {
    "gemini": "gemini-3.1-flash-lite",
    "mistral": "mistral-small-latest",
    "grok": "grok-2-latest",
    "ollama": "llama3.2",
}

OPENAI_COMPATIBLE = {
    "mistral": "https://api.mistral.ai/v1/chat/completions",
    "grok": "https://api.x.ai/v1/chat/completions",
}


class _Transient(Exception):
    """Worth retrying: rate limit (429), server error (5xx), timeout, dropped connection.

    Anything else (bad key, unknown model, Ollama not running) fails the same way on every
    attempt, so it is never retried.
    """


def _looks_rate_limited(msg: str, status=None) -> bool:
    return (status == 429) or "RESOURCE_EXHAUSTED" in msg or "429" in msg or "rate limit" in msg.lower()


def _has_key(provider: str) -> bool:
    if provider == "gemini":
        return bool(os.environ.get("GEMINI_API_KEY"))
    if provider == "mistral":
        return bool(os.environ.get("MISTRAL_API_KEY"))
    if provider == "grok":
        return bool(os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY"))
    if provider == "ollama":
        return True  # no key; server availability checked at call time
    return False


# ─── PER-PROVIDER SINGLE-ATTEMPT CALLERS (raise _Transient when a retry may help) ──

def _gemini_once(prompt: str, model: str, expect_json: bool = False) -> str:
    import httpx
    from google import genai
    from google.genai import errors
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    # Gemini's JSON mode: the cloud counterpart of Ollama's `format` (see _ollama_once).
    config = {"response_mime_type": "application/json"} if expect_json else None
    try:
        return client.models.generate_content(model=model, contents=prompt, config=config).text
    except errors.APIError as e:
        code = getattr(e, "code", None)
        if _looks_rate_limited(str(e), code) or (isinstance(code, int) and code >= 500):
            raise _Transient(str(e))
        raise
    except (httpx.TimeoutException, httpx.NetworkError, TimeoutError, ConnectionError) as e:
        raise _Transient(f"gemini: {e!r}")


def _openai_compatible_once(prompt: str, url: str, api_key: str, model: str) -> str:
    body = _json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = _json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="ignore")
        if _looks_rate_limited(msg, e.code) or e.code >= 500:
            raise _Transient(f"{url} HTTP {e.code}: {msg[:200]}")
        raise RuntimeError(f"{url} HTTP {e.code}: {msg[:200]}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise _Transient(f"{url}: {e}")


def _ollama_once(prompt: str, model: str, expect_json: bool = False) -> str:
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False,
               "options": {"temperature": 0}}
    if expect_json:
        # Constrained decoding. Without this, small models emit structurally invalid JSON
        # often enough to lose whole requests — measured: llama3.2 broke 1-2 of 6 replies
        # with plain syntax errors (a missing colon, not an escaping problem). `format`
        # makes the grammar a hard constraint rather than a request in the prompt, so the
        # failure mode disappears instead of being retried around.
        payload["format"] = "json"
    body = _json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return _json.loads(resp.read().decode("utf-8")).get("response", "")
    except urllib.error.HTTPError as e:
        msg = f"Ollama HTTP {e.code}: {e.read().decode(errors='ignore')[:200]}"
        if e.code >= 500:
            raise _Transient(msg)
        raise RuntimeError(f"{msg}. Is the model pulled? Run: ollama pull {model}")
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, ConnectionResetError)):
            raise _Transient(f"Ollama: {e}")
        raise RuntimeError(f"Ollama not reachable ({e}). Run: ollama serve && ollama pull {model}")
    except (TimeoutError, ConnectionResetError) as e:
        raise _Transient(f"Ollama: {e!r}")


def _call_provider(provider: str, prompt: str, model: str | None = None,
                   expect_json: bool = False) -> str:
    if provider == "gemini":
        return _gemini_once(prompt, model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODELS["gemini"],
                            expect_json=expect_json)
    if provider in OPENAI_COMPATIBLE:
        key = (os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY")) if provider == "grok" \
            else os.environ.get("MISTRAL_API_KEY")
        env_model = os.environ.get(f"{provider.upper()}_MODEL")
        return _openai_compatible_once(prompt, OPENAI_COMPATIBLE[provider], key,
                                       model or env_model or DEFAULT_MODELS[provider])
    if provider == "ollama":
        return _ollama_once(prompt, model or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODELS["ollama"],
                            expect_json=expect_json)
    raise ValueError(f"Unknown LLM provider: {provider}")


def _resolve_chain(backend: str) -> list[str]:
    if backend == "auto":
        chain = [p for p in ("gemini", "mistral", "grok") if _has_key(p)]
        return chain or ["ollama"]
    if "," in backend:
        return [p.strip() for p in backend.split(",") if p.strip()]
    return [backend]


def _task_backend(task: str | None) -> str:
    """Per-task backend: {TASK}_BACKEND env if set, else the global LLM_BACKEND."""
    if task:
        v = os.environ.get(f"{task.upper()}_BACKEND")
        if v:
            return v.strip().lower()
    return os.environ.get("LLM_BACKEND", "gemini").strip().lower()


def generate_content(prompt: str, task: str | None = None, model: str | None = None,
                     expect_json: bool = False) -> str:
    """
    Single entry point for LLM text generation, with PER-TASK routing.

    `task` is one of: "extraction", "adjudication", "synthesis", "chat" (or None).
    Each task can be pointed at its own backend via a {TASK}_BACKEND env var — e.g. route
    high-volume EXTRACTION to a free local model while quality-critical CHAT uses the best
    cloud tier. If a task has no override, it uses the global LLM_BACKEND. Within the chosen
    backend, providers fall through on rate limits; we back off only when the whole chain
    is exhausted in a pass.
    """
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

    backend = _task_backend(task)
    chain = _resolve_chain(backend)
    unknown = [p for p in chain if p not in DEFAULT_MODELS]
    if unknown:
        raise ValueError(f"unknown LLM backend {', '.join(unknown)!r} in {backend!r} "
                         f"(LLM_BACKEND or {(task or 'TASK').upper()}_BACKEND). "
                         f"Use one of: {', '.join(DEFAULT_MODELS)}, auto")
    # A per-task/explicit model only applies when the task points at ONE provider (models are
    # provider-specific; in a chain each provider uses its own default/env model).
    per_call_model = model or (os.environ.get(f"{task.upper()}_MODEL") if task else None)
    per_call_model = per_call_model if len(chain) == 1 else None
    keyless = [p for p in chain if not _has_key(p)]
    chain = [p for p in chain if _has_key(p)]
    if not chain:
        names = {"gemini": "GEMINI_API_KEY", "mistral": "MISTRAL_API_KEY", "grok": "XAI_API_KEY"}
        raise RuntimeError(f"LLM backend {backend!r} has no API key: set "
                           f"{' or '.join(names[p] for p in keyless)} in .env, "
                           f"or use LLM_BACKEND=ollama for a local model")

    delay = BASE_DELAY
    last_err = None
    for attempt in range(MAX_RETRIES):
        retryable = []
        for provider in chain:
            try:
                return _call_provider(provider, prompt, per_call_model,
                                      expect_json=expect_json)
            except _Transient as e:
                last_err = e
                retryable.append(provider)
                print(f"[llm:{task or 'default'}] {provider} transient failure ({str(e)[:80]}) "
                      f"→ next provider", file=sys.stderr)
            except Exception as e:
                last_err = e
                print(f"[llm:{task or 'default'}] {provider} failed ({str(e)[:80]}); "
                      f"not retrying it", file=sys.stderr)

        # Only transient failures earn another pass, and there is no wait after the last one.
        chain = retryable
        if not chain or attempt == MAX_RETRIES - 1:
            break
        wait = min(delay, MAX_DELAY) + random.uniform(0, 1.0)
        print(f"[llm:{task or 'default'}] all providers failed; backing off {wait:.1f}s "
              f"(pass {attempt + 1}/{MAX_RETRIES})", file=sys.stderr)
        time.sleep(wait)
        delay = min(delay * 2, MAX_DELAY)

    raise RuntimeError(f"generate_content: all providers failed. Last error: {last_err}") from last_err
