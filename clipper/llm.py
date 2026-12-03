"""One connector for every AI provider.

Set in .env (or from the Setup panel on the webpage):
    AI_PROVIDER=gemini        gemini | deepseek | groq | openai | openrouter | claude | ollama
    AI_API_KEY=...            your key for that provider (not needed for ollama)
    AI_MODEL=                 optional, leave empty for the provider's cheap default

Everything except Claude speaks the same "OpenAI-compatible" API, so it's one HTTP call.
If the default model name has changed at the provider, we ask the provider which models
exist and pick a cheap/fast one automatically.
"""
from __future__ import annotations

import os
import re
import time

import requests

PROVIDERS = {
    # name: (label, base url, default model, preferred model words if the default is gone, key page)
    "gemini": ("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
               "gemini-flash-latest", ["flash-lite-latest", "flash-lite", "flash"], "https://aistudio.google.com/apikey"),
    "deepseek": ("DeepSeek", "https://api.deepseek.com/v1",
                 "deepseek-chat", ["flash", "chat"], "https://platform.deepseek.com/api_keys"),
    "groq": ("Groq", "https://api.groq.com/openai/v1",
             "llama-3.3-70b-versatile", ["70b", "gpt-oss-120b", "llama"], "https://console.groq.com/keys"),
    "openai": ("OpenAI", "https://api.openai.com/v1",
               "gpt-5-mini", ["mini", "nano"], "https://platform.openai.com/api-keys"),
    "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1",
                   "deepseek/deepseek-chat", ["deepseek", "gemini", "flash"], "https://openrouter.ai/keys"),
    "claude": ("Claude", "", "claude-haiku-5-5", [], "https://console.anthropic.com/settings/keys"),
    "ollama": ("Ollama (free, runs on this PC)", "http://localhost:11434/v1",
               "llama3.1:8b", ["llama", "qwen", "gemma"], "https://ollama.com/download"),
}

_resolved_model: dict[str, str] = {}


def provider() -> str:
    p = os.environ.get("AI_PROVIDER", "").strip().lower()
    if p:
        return p
    # backwards compatible: an Anthropic key on its own means Claude
    return "claude" if os.environ.get("ANTHROPIC_API_KEY") else ""


def api_key() -> str:
    p = provider()
    key = os.environ.get("AI_API_KEY", "").strip()
    if not key and p == "claude":
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return key


def available() -> bool:
    p = provider()
    return p in PROVIDERS and (bool(api_key()) or p == "ollama")


def model() -> str:
    p = provider()
    return os.environ.get("AI_MODEL", "").strip() or _resolved_model.get(p) or PROVIDERS[p][2]


def describe() -> str:
    if not available():
        return ""
    return f"{PROVIDERS[provider()][0]} · {model()}"


class AIError(RuntimeError):
    pass


# ------------------------------------------------------------------ calls
def _openai_compatible(prompt: str, max_tokens: int, json_mode: bool) -> str:
    p = provider()
    base = os.environ.get("AI_BASE_URL", "").strip() or PROVIDERS[p][1]
    headers = {"Content-Type": "application/json"}
    if api_key():
        headers["Authorization"] = f"Bearer {api_key()}"
    if p == "openrouter":
        headers["X-Title"] = "Clipper"

    def call(m):
        body = {"model": m, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0.4}
        return requests.post(f"{base}/chat/completions", json=body, headers=headers, timeout=180)

    BUSY = (429, 500, 502, 503, 504)

    def call_with_retries(m, tries=3):
        r = None
        for attempt in range(tries):
            r = call(m)
            if r.status_code in BUSY and attempt < tries - 1:
                wait = 3 * (attempt + 1)
                print(f"[ai] {m} is busy (HTTP {r.status_code}), retrying in {wait}s")
                time.sleep(wait)
                continue
            break
        return r

    tried = [model()]
    r = call_with_retries(model())
    model_gone = r.status_code in (400, 404) and "model" in r.text.lower()
    if (model_gone or r.status_code in BUSY) and not os.environ.get("AI_MODEL_STRICT"):
        # default model missing, or still overloaded after retries -> try other models of this provider
        for alt in _pick_models(base, headers, exclude=tried)[:3]:
            why = "not available" if model_gone else "busy"
            print(f"[ai] model '{tried[-1]}' {why}, trying '{alt}'")
            tried.append(alt)
            r = call_with_retries(alt, tries=2)
            if r.status_code < 400:
                _resolved_model[p] = alt
                break
    if r.status_code == 401 or r.status_code == 403:
        raise AIError(f"{PROVIDERS[p][0]} rejected the key (HTTP {r.status_code}). Check AI_API_KEY.")
    if r.status_code >= 400:
        raise AIError(f"{PROVIDERS[p][0]} error HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError):
        raise AIError(f"Unexpected reply from {PROVIDERS[p][0]}: {str(data)[:300]}")


def _pick_models(base: str, headers: dict, exclude: list[str] = ()) -> list[str]:
    """Models this provider offers, best backup first (cheap/fast ones preferred)."""
    try:
        r = requests.get(f"{base}/models", headers=headers, timeout=30)
        ids = [m.get("id", "") for m in r.json().get("data", [])]
    except Exception:
        return []
    ids = [i.split("/", 1)[1] if i.startswith("models/") else i for i in ids]
    ids = [i for i in ids if i and i not in exclude and
           not re.search(r"embed|audio|tts|whisper|image|vision|guard|moderation|live|native", i)]
    out = []
    for word in PROVIDERS[provider()][3]:
        for i in sorted((i for i in ids if word in i), key=len):
            if i not in out:
                out.append(i)
    return out or ids


def _claude(prompt: str, max_tokens: int) -> str:
    try:
        import anthropic
    except ImportError:
        raise AIError("Run: python -m pip install anthropic")
    try:
        msg = anthropic.Anthropic(api_key=api_key()).messages.create(
            model=model(), max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}])
    except anthropic.AuthenticationError:
        raise AIError("Claude rejected the key. Check AI_API_KEY.")
    except anthropic.NotFoundError:
        raise AIError(f"Claude model '{model()}' not found. Set AI_MODEL in .env.")
    return msg.content[0].text


def ask(prompt: str, max_tokens: int = 4000, json_mode: bool = False) -> str:
    """Send one prompt, get the reply text."""
    if not available():
        raise AIError("No AI provider set up (AI_PROVIDER / AI_API_KEY in .env, or the Setup panel).")
    if provider() == "claude":
        return _claude(prompt, max_tokens)
    return _openai_compatible(prompt, max_tokens, json_mode)


def extract_json(text: str, kind: str = "array"):
    """Models sometimes wrap JSON in ```json fences or add a sentence; dig it out."""
    import json
    text = re.sub(r"```(?:json)?", "", text)
    pat = r"\[.*\]" if kind == "array" else r"\{.*\}"
    m = re.search(pat, text, re.S)
    if not m:
        raise AIError(f"AI reply had no JSON: {text[:200]}")
    return json.loads(m.group(0))
