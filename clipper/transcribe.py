"""Speech-to-text with word timestamps (used for captions + for the AI judge).

Captions are always English or Hinglish:
  caption_lang="auto"     each part is checked: English speech -> English,
                          Hindi/Urdu speech -> Hindi, then converted to Hinglish (English letters)
  caption_lang="english"  everything ends up in English (Hindi speech is translated)
  caption_lang="hinglish" always treat speech as Hindi and write it in Hinglish

Audio is decoded with ffmpeg here (not by faster-whisper/PyAV), which avoids
PyAV version clashes and works with any video ffmpeg can read."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
SR = 16000
CACHE_VERSION = 2          # bump to ignore transcripts made by older versions


def load_audio(video: Path, sr: int = SR) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-vn", "-ac", "1", "-ar", str(sr),
         "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


# ------------------------------------------------------------------ device / model
def _add_nvidia_dlls():
    """On Windows, make DLLs from `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` findable."""
    if os.name != "nt":
        return
    import site
    roots = [Path(p) / "nvidia" for p in site.getsitepackages() + [site.getusersitepackages()]]
    for root in roots:
        if not root.exists():
            continue
        for bin_dir in root.glob("*/bin"):
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def _pick_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import ctranslate2
        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cpu"


def gpu_memory_gb() -> float | None:
    """Video memory of the first NVIDIA card, via nvidia-smi (comes with the driver)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0]) / 1024
    except Exception:
        return None


def gpu_settings() -> tuple[int, str]:
    """(batch size, compute type) that fit this card's memory."""
    mem = gpu_memory_gb()
    if mem is None or mem >= 7.5:
        return 8, "float16"
    if mem >= 5.5:
        return 8, "int8_float16"
    return 4, "int8_float16"          # 4 GB cards like GTX 1650 / 1050 Ti


def resolve_model(model_size: str, device: str) -> str:
    """'auto' = best model that is still fast on this machine."""
    if model_size != "auto":
        return model_size
    return "large-v3-turbo" if _pick_device(device) == "cuda" else "small"


# ------------------------------------------------------------------ language choice
HINDI_LIKE = ("hi", "ur", "pa", "mr", "ne", "bn", "gu")


def _choose_lang(model, chunk: np.ndarray, mode: str) -> tuple[str, str]:
    """Returns (language for whisper, task)."""
    if mode == "english":
        return "en", "translate"         # translate = output English whatever is spoken
    if mode == "hinglish":
        return "hi", "transcribe"
    try:
        _, _, probs = model.detect_language(audio=chunk, vad_filter=True, language_detection_segments=2)
        p = dict(probs)
        p_hi = sum(p.get(k, 0) for k in HINDI_LIKE)
        p_en = p.get("en", 0)
        return ("hi" if p_hi > p_en else "en"), "transcribe"
    except Exception:
        return "en", "transcribe"


def _good(seg) -> bool:
    """Drop lines the model wasn't really hearing (game noise, music, made-up text)."""
    if getattr(seg, "no_speech_prob", 0) > 0.6 and getattr(seg, "avg_logprob", 0) < -0.8:
        return False
    if getattr(seg, "avg_logprob", 0) < -1.2:
        return False
    if getattr(seg, "compression_ratio", 0) > 2.4:   # "no no no no no no ..." loops
        return False
    return bool(seg.text.strip())


# ------------------------------------------------------------------ core
def _run(audio: np.ndarray, windows: list[tuple[float, float]], model_size: str, device: str,
         mode: str) -> list[dict]:
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    batch, ctype = gpu_settings() if device == "cuda" else (1, "int8")
    extra = ""
    if device == "cuda":
        mem = gpu_memory_gb()
        extra = f", {mem:.0f} GB video memory -> batch {batch}, {ctype}" if mem else ""
    print(f"[transcribe] loading speech model '{model_size}' on {device.upper()}{extra} (first time downloads it)")
    model = WhisperModel(model_size, device=device, compute_type=ctype,
                         cpu_threads=os.cpu_count() or 4)
    runner = BatchedInferencePipeline(model) if device == "cuda" else model
    total = sum(b - a for a, b in windows)
    print(f"[transcribe] listening to {total / 60:.1f} min of audio in {len(windows)} part(s), captions: {mode}")
    out = []
    for n, (a, b) in enumerate(windows, 1):
        chunk = audio[int(a * SR):int(b * SR)]
        if chunk.size < SR:
            continue
        lang, task = _choose_lang(model, chunk, mode)
        kw = dict(language=lang, task=task, word_timestamps=True, vad_filter=True,
                  vad_parameters={"min_silence_duration_ms": 500},
                  beam_size=5 if device == "cuda" else 2, condition_on_previous_text=False)
        if device == "cuda":
            kw["batch_size"] = batch
            kw.pop("condition_on_previous_text")
        segs, _ = runner.transcribe(chunk, **kw)
        part = []
        for s in segs:
            if not _good(s):
                continue
            part.append({
                "start": s.start + a, "end": s.end + a, "text": s.text.strip(),
                "words": [{"start": w.start + a, "end": w.end + a, "word": w.word.strip()}
                          for w in (s.words or []) if w.probability > 0.15],
            })
        if lang == "hi" and task == "transcribe":
            from .hinglish import segments_to_hinglish
            part = segments_to_hinglish(part)
        for s in part:
            print(f"[transcribe] {s['start']:7.1f}s  {s['text'][:70]}")
        out += part
        print(f"[transcribe] part {n}/{len(windows)} done ({'Hindi->Hinglish' if lang == 'hi' else 'English'})")
    return out


def _run_with_fallback(audio, windows, model_size, device, mode):
    _add_nvidia_dlls()
    dev = _pick_device(device)
    try:
        return _run(audio, windows, resolve_model(model_size, dev), dev, mode)
    except RuntimeError as e:
        msg = str(e).lower()
        if dev == "cuda" and "out of memory" in msg:
            print("[transcribe] graphics card ran out of memory, retrying with the 'small' model on the GPU")
            try:
                return _run(audio, windows, "small", "cuda", mode)
            except RuntimeError:
                print("[transcribe] still out of memory, using the CPU")
                return _run(audio, windows, "small", "cpu", mode)
        if dev == "cpu" or not any(k in msg for k in ("cublas", "cudnn", "cuda", ".dll", ".so")):
            raise
        print(f"[transcribe] graphics card libraries missing ({e}).")
        print("[transcribe] falling back to CPU (slower). To use your GPU run:  "
              "python -m pip install nvidia-cublas-cu12 \"nvidia-cudnn-cu12==9.*\"")
        small = "small" if model_size in ("auto", "large-v3", "large-v3-turbo", "turbo") else model_size
        return _run(audio, windows, small, "cpu", mode)


def cache_name(kind: str, model_size: str, mode: str) -> str:
    return f"transcript_{kind}_v{CACHE_VERSION}_{model_size}_{mode}.json"


def transcribe(video: Path, cache: Path, model_size: str = "auto", device: str = "auto",
               mode: str = "auto", audio: np.ndarray | None = None) -> list[dict]:
    """Full transcript of the whole video (slow for long streams)."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    audio = load_audio(video) if audio is None else audio
    out = _run_with_fallback(audio, [(0.0, len(audio) / SR)], model_size, device, mode)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def _merge(windows):
    out = []
    for a, b in sorted(windows):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def transcribe_windows(video: Path, windows: list[tuple[float, float]], cache: Path,
                       model_size: str = "auto", device: str = "auto", mode: str = "auto",
                       audio: np.ndarray | None = None) -> list[dict]:
    """Fast mode: only transcribe around the candidate moments. Results are cached,
    so later runs only listen to parts they haven't heard yet."""
    data = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {"windows": [], "segments": []}
    done = data["windows"]
    todo = [(a, b) for a, b in _merge(windows) if not any(x <= a and b <= y for x, y in done)]
    if todo:
        audio = load_audio(video) if audio is None else audio
        todo = [tuple(w) for w in _merge(todo)]
        data["segments"] += _run_with_fallback(audio, todo, model_size, device, mode)
        data["windows"] = _merge(done + [list(w) for w in todo])
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    else:
        print("[transcribe] already listened to these parts, reusing")
    return sorted(data["segments"], key=lambda s: s["start"])


def text_between(segments: list[dict], a: float, b: float) -> str:
    return " ".join(s["text"] for s in segments if s["end"] > a and s["start"] < b)
