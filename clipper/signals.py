"""Signals that tell us *where* the good moments are.

Every function returns a numpy array with one value per second of video,
roughly z-score scaled (0 = normal, 3+ = something is happening).

1. chat_hype      - chat speed + laugh/hype emotes (best signal for streams)
2. audio_hype     - sudden loudness spikes (screaming, rage, big reactions)
3. heatmap_hype   - YouTube's own "Most Replayed" graph
4. transcript_hype- reaction words in what the streamer says
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

# Words / emotes that show chat is losing it. Weight > 1 = stronger signal.
HYPE_TOKENS = {
    "lmao": 2, "lmfao": 2, "lol": 1, "lool": 1.5, "haha": 1, "hahaha": 1.5,
    "kekw": 2, "omegalul": 2, "lul": 1.5, "icant": 2, "dead": 1.5, "crying": 1.5,
    "💀": 2, "😂": 2, "🤣": 2, "😭": 1.5, "🔥": 1, "😱": 1.5, "🤯": 1.5,
    "clip": 3, "clipit": 3, "clip it": 3, "no way": 1.5, "nah": 1, "bro": 0.5,
    "w": 1, "www": 1.5, "ww": 1, "pog": 1.5, "poggers": 1.5, "omg": 1.5,
    "wtf": 1.5, "speed": 0.3, "insane": 1.5, "crazy": 1, "ratio": 0.5,
    ":face-with-tears-of-joy:": 2, ":skull:": 2,
    # awkward / cringe / fail moments
    "awkward": 2, "cringe": 2, "bruh": 1.5, "bruhh": 1.5, "ayo": 1.5, "sus": 1, "yikes": 1.5,
    "oof": 1.5, "l": 1, "ll": 1, "lll": 1.5, "fail": 1, "embarrassing": 2, "nahhh": 1.5, "huh": 1,
    "chat is this real": 2, "what did he say": 1.5, "did he just": 1.5, "bro what": 1.5,
    "😬": 2, "🤨": 1.5, "😐": 1.5, "😳": 1.5, "🫠": 1.5, "🙈": 1, "🤡": 1.5,
    ":grimacing-face:": 2, ":face-with-raised-eyebrow:": 1.5,
    # Hindi / Hinglish chat
    "bhai": 0.5, "op": 1, "bhaiii": 1, "hasi": 1, "pagal": 1, "kya": 0.3,
}
_TOKEN_RE = re.compile(r"[a-z]+|[\U0001F300-\U0001FAFF]|:[a-z\-]+:")

TRANSCRIPT_TOKENS = {
    "no way": 2, "oh my god": 2, "what the": 1.5, "bro": 0.5, "let's go": 2,
    "lets go": 2, "yo": 0.5, "nah": 1, "chat": 0.5, "clip that": 3, "clip it": 3,
    "(laughs)": 3, "[laughter]": 3, "(laughing)": 3, "haha": 2, "aaah": 2,
    "ahh": 1, "what": 0.5, "stop": 1, "run": 1, "help": 1,
}


def _zscore(x: np.ndarray, baseline_win: int = 300) -> np.ndarray:
    """Z-score against a rolling *local* baseline so a hype stream that is
    loud the whole time still has peaks."""
    if x.size == 0 or not np.any(x):
        return np.zeros_like(x, dtype=float)
    k = min(baseline_win, max(3, x.size // 2))
    pad = np.pad(x, (k // 2, k - k // 2 - 1), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(pad, k)
    med = np.median(windows, axis=1)
    mad = np.median(np.abs(windows - med[:, None]), axis=1) * 1.4826 + 1e-6
    std_floor = np.std(x) * 0.25 + 1e-6
    return (x - med) / np.maximum(mad, std_floor)


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or x.size == 0:
        return x
    return np.convolve(x, np.ones(win) / win, mode="same")


# ---------------------------------------------------------------- chat
def _chat_text(action: dict) -> str | None:
    item = action.get("addChatItemAction", {}).get("item", {})
    r = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
    if not r:
        return None
    parts = []
    for run in r.get("message", {}).get("runs", []):
        if "text" in run:
            parts.append(run["text"])
        elif "emoji" in run:
            sc = run["emoji"].get("shortcuts") or [""]
            parts.append(sc[0])
    return " ".join(parts)


def load_chat(chat_path: Path) -> list[tuple[float, str]]:
    msgs = []
    for line in chat_path.read_text(encoding="utf-8").splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        rep = obj.get("replayChatItemAction", {})
        t = float(rep.get("videoOffsetTimeMsec", 0)) / 1000
        for a in rep.get("actions", []):
            txt = _chat_text(a)
            if txt:
                msgs.append((t, txt))
    return msgs


def chat_hype(msgs: list[tuple[float, str]], duration: float, reaction_lag: float = 7.0) -> np.ndarray:
    n = int(duration) + 1
    count = np.zeros(n)
    hype = np.zeros(n)
    for t, txt in msgs:
        # chat reacts a few seconds AFTER the moment, so shift it back
        i = int(max(0, t - reaction_lag))
        if i >= n:
            continue
        count[i] += 1
        low = txt.lower()
        score = sum(HYPE_TOKENS.get(tok, 0) for tok in _TOKEN_RE.findall(low))
        score += sum(w for phrase, w in HYPE_TOKENS.items() if " " in phrase and phrase in low)
        if len(txt) >= 4 and txt.isupper():
            score += 1                      # ALL CAPS screaming
        if txt.count("?") >= 3:
            score += 1.5                    # "????" confusion / awkwardness
        hype[i] += min(score, 6)
    speed = _zscore(_smooth(count, 10))
    flavour = _zscore(_smooth(hype, 10))
    return 0.5 * speed + 0.5 * flavour


# ---------------------------------------------------------------- audio
def audio_hype(video: Path, duration: float, audio: np.ndarray | None = None) -> np.ndarray:
    sr = 16000
    if audio is None:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(video), "-ac", "1", "-ar", str(sr),
             "-f", "s16le", "-"], capture_output=True, check=True).stdout
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    n = int(duration) + 1
    audio = audio[: n * sr]
    audio = np.pad(audio, (0, n * sr - audio.size))
    rms = np.sqrt(np.mean(audio.reshape(n, sr) ** 2, axis=1) + 1e-10)
    db = 20 * np.log10(rms)
    return _zscore(_smooth(db, 3), baseline_win=120)


# ---------------------------------------------------------------- heatmap
def heatmap_hype(heatmap: list[dict], duration: float) -> np.ndarray:
    n = int(duration) + 1
    out = np.zeros(n)
    for seg in heatmap:
        a, b = int(seg["start_time"]), int(seg["end_time"]) + 1
        out[a:min(b, n)] = seg["value"]
    return _zscore(out, baseline_win=n) if heatmap else out


# ---------------------------------------------------------------- transcript
def transcript_hype(segments: list[dict], duration: float) -> np.ndarray:
    n = int(duration) + 1
    out = np.zeros(n)
    for s in segments:
        txt = s["text"].lower()
        score = sum(w * txt.count(p) for p, w in TRANSCRIPT_TOKENS.items())
        if s["text"].count("!") >= 2:
            score += 1
        a, b = int(s["start"]), int(s["end"]) + 1
        out[a:min(b, n)] += score
    return _zscore(_smooth(out, 5)) if out.any() else out


# ---------------------------------------------------------------- awkward silence
def silence_hype(segments: list[dict], audio: np.ndarray | None, duration: float,
                 sr: int = 16000) -> np.ndarray:
    """Someone is talking a lot, then suddenly nobody says anything for a few seconds
    (and the game/background isn't loud either). That's often an awkward or "wait, what?" moment."""
    n = int(duration) + 1
    out = np.zeros(n)
    if not segments:
        return out
    talk = np.zeros(n)
    for s in segments:
        talk[int(s["start"]):min(n, int(s["end"]) + 1)] = 1
    loud = None
    if audio is not None and audio.size >= sr:
        m = min(n, audio.size // sr)
        rms = np.sqrt(np.mean(audio[: m * sr].reshape(m, sr) ** 2, axis=1) + 1e-10)
        loud = np.pad(20 * np.log10(rms), (0, n - m), constant_values=-90)
        quiet_level = np.median(loud) - 3
    segs = sorted(segments, key=lambda s: s["start"])
    for x, y in zip(segs, segs[1:]):
        gap = y["start"] - x["end"]
        if not 2.5 <= gap <= 10:
            continue
        a, b = int(x["end"]), int(y["start"])
        before = talk[max(0, a - 20):a]
        if before.size < 10 or before.mean() < 0.55:          # wasn't a talky stretch
            continue
        if loud is not None and np.mean(loud[a:b + 1]) > quiet_level:
            continue                                            # it's loud: gameplay, not awkward
        out[a:b + 1] += min(gap, 6) / 2
    return _zscore(_smooth(out, 3)) if out.any() else out
