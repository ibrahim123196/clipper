"""Use YouTube's own captions instead of listening to the audio.

Almost every YouTube video has automatic captions with a timestamp for every word.
Downloading them takes about a second, so the slow "Listen" step can be skipped.
Hindi captions (Devanagari) are converted to Hinglish like the speech model's output.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SUB_LANGS = "en-orig,en,hi-orig,hi"


def fetch(url: str, cache_dir: Path, cookies: str | None = None) -> None:
    """Download caption files next to the video (skips the video itself)."""
    if list(cache_dir.glob("source.*.json3")) or (cache_dir / ".no_captions").exists():
        return
    cmd = [sys.executable, "-m", "yt_dlp", url, "--skip-download", "--no-playlist",
           "--write-auto-subs", "--write-subs", "--sub-langs", SUB_LANGS, "--sub-format", "json3",
           "-o", str(cache_dir / "source.%(ext)s")]
    if cookies:
        cmd += ["--cookies", cookies]
    print("[captions] downloading YouTube's captions")
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if not list(cache_dir.glob("source.*.json3")):
        why = (r.stderr or "").strip().splitlines()[-1:] or ["none available"]
        print(f"[captions] no YouTube captions ({why[0][:150]})")
        if r.returncode == 0:
            (cache_dir / ".no_captions").write_text("none")


def _parse_json3(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    events = [e for e in data.get("events", []) if e.get("segs")]
    words = []
    for e in events:
        t0 = e.get("tStartMs", 0) / 1000
        dur = e.get("dDurationMs", 0) / 1000
        segs = [s for s in e["segs"] if s.get("utf8", "").strip()]
        if not segs:
            continue
        if any("tOffsetMs" in s for s in segs):          # auto captions: real word timings
            for s in segs:
                for w in s["utf8"].split():
                    words.append({"start": t0 + s.get("tOffsetMs", 0) / 1000, "word": w})
        else:                                             # manual captions: spread words over the line
            toks = " ".join(s["utf8"] for s in segs).split()
            for i, w in enumerate(toks):
                words.append({"start": t0 + dur * i / max(1, len(toks)), "word": w, "line_end": t0 + dur})
    words.sort(key=lambda w: w["start"])
    if not words:
        return []
    for i, w in enumerate(words):                         # each word lasts until the next one (max 1 s)
        nxt = words[i + 1]["start"] if i + 1 < len(words) else w["start"] + 0.6
        w["end"] = round(min(nxt, w["start"] + 1.0, w.get("line_end", 1e9)), 2)
        w["start"] = round(w["start"], 2)
    # group words into sentence-like segments: split on pauses and punctuation
    segments, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 9
        if gap >= 0.5 or w["word"][-1:] in ".!?।" or len(cur) >= 25:
            segments.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                             "text": " ".join(x["word"] for x in cur),
                             "words": [{"start": x["start"], "end": x["end"], "word": x["word"]} for x in cur]})
            cur = []
    return segments


def load(cache_dir: Path, mode: str = "auto") -> tuple[list[dict], str] | None:
    """Pick the right caption track for the caption mode. Returns (segments, description) or None."""
    files = {p.name.split(".")[1]: p for p in cache_dir.glob("source.*.json3")}
    if not files:
        return None
    try:
        info = json.loads((cache_dir / "source.info.json").read_text(encoding="utf-8"))
    except Exception:
        info = {}
    spoken = (info.get("language") or "").lower()
    if mode == "english":
        order = ["en-orig", "en"]                         # "en" may be YouTube's translation: fine here
    elif mode == "hinglish":
        order = ["hi-orig", "hi"]
    elif spoken.startswith("hi"):
        order = ["hi-orig", "hi", "en-orig"]
    elif spoken.startswith("en"):
        order = ["en-orig", "en", "hi-orig"]
    else:                                                 # unknown: whatever was actually spoken (-orig)
        order = ["en-orig", "hi-orig", "en", "hi"]
    for lang in order:
        if lang in files:
            segs = _parse_json3(files[lang])
            if len(segs) < 3:
                continue
            if lang.startswith("hi"):
                from .hinglish import segments_to_hinglish
                segs = segments_to_hinglish(segs)
            return segs, f"YouTube captions ({lang}{' -> Hinglish' if lang.startswith('hi') else ''})"
    return None
