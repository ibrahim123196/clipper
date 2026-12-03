"""Optional AI judge: reads what was said around each candidate (with timestamps), what chat was
spamming and where the scene changes are, then decides which moments are clip-worthy, sets the
exact start/end of the moment, and writes title, caption and hashtags.
Works with any AI provider set up in llm.py (Gemini, DeepSeek, Groq, OpenAI, Claude, ...)."""
from __future__ import annotations

import json
import os
import re
from collections import Counter

from . import llm
from .picker import Candidate

PROMPT = """You are an expert short-form video editor who clips YouTube videos and livestreams
(like IShowSpeed, Kai Cenat, gaming creators) for YouTube Shorts and Instagram Reels.

Video title: {title}
Creator in the video: {creator}

Write "title" and "caption" like a fan clip channel, in THIRD PERSON about the creator:
use their name ("{creator}") or casual words like "bro" / "he" - NEVER "I", "me", "my" or "we"
as if you were the creator. Good: "{creator} Can't Believe He Got Away With This".
Bad: "I Can't Believe I Got Away With This".


Below are candidate moments found by detecting loud reactions, chat spam and replay spikes.
For each you get: the detected peak time, a timestamped transcript of the surrounding area,
the scene changes (hard cuts) nearby, and top chat messages.

{blocks}

Rules for choosing start/end (absolute seconds, as in the transcript):
- The peak is usually the loudest REACTION (screaming, laughing). The thing they react to happened
  BEFORE it, often 5-15 seconds earlier (a crash, a fail, a joke, something on screen).
  The clip MUST include that cause, otherwise it is pointless. When unsure, start earlier.
- A clip is ONE moment: setup/cause -> payoff -> reaction. Start where the setup begins
  (a sentence start), end right after the reaction calms down (a sentence end).
- Never cut mid-sentence. Never run into the next topic or a new scene after the moment is over.
- Aim for {min_len:.0f}-{max_len:.0f} seconds; never more than {max_len:.0f}.

For EACH candidate return:
- "id"
- "score": 1-10, how likely this goes viral as a standalone short (funny, shocking, rage, wholesome,
  big win/loss, crazy reaction). Penalise moments that need context viewers won't have.
- "start", "end": absolute seconds of the moment
- "title": punchy, under 70 characters, no clickbait lies
- "caption": 1-2 lines for the post
- "hashtags": 3-6 relevant hashtags without '#'

Reply with ONLY a JSON array."""


def _top_chat(msgs, a, b, k=12):
    c = Counter(t.strip()[:40] for ts, t in msgs if a <= ts <= b + 10 and t.strip())
    return [m for m, _ in c.most_common(k)]


def _timestamped(segments, a, b, limit=2500):
    lines = [f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in segments if s["end"] > a and s["start"] < b]
    return "\n".join(lines)[:limit] or "(no speech)"


def judge(cands: list[Candidate], segments: list[dict], chat: list[tuple[float, str]],
          stream_title: str, cuts: list[float] | None = None, max_len: float = 59,
          duration: float = 1e9, min_len: float = 15, creator: str = "the creator") -> list[Candidate]:
    cuts = cuts or []
    blocks = []
    for i, c in enumerate(cands):
        a, b = max(0.0, c.start - 20), c.end + 15
        near = [f"{t:.1f}" for t in cuts if a <= t <= b]
        blocks.append(
            f"### id={i}  peak at {c.peak:.0f}s, current suggestion {c.start:.1f}-{c.end:.1f}s, signal score {c.score}\n"
            f"Scene changes: {', '.join(near) or 'none'}\n"
            f"Transcript:\n{_timestamped(segments, a, b)}\n"
            f"Chat: {' | '.join(_top_chat(chat, c.start, c.end)) or '(no chat data)'}")
    print(f"[ai] asking {llm.describe()} to judge {len(cands)} moments")
    text = llm.ask(PROMPT.format(title=stream_title, blocks="\n\n".join(blocks), max_len=max_len, min_len=min_len, creator=creator), 6000)
    data = llm.extract_json(text, "array")
    for d in data:
        try:
            c = cands[int(d["id"])]
        except (KeyError, ValueError, IndexError):
            continue
        c.ai_score = float(d.get("score", 0))
        try:
            s, e = float(d["start"]), float(d["end"])
            # accept the AI's cut only if it is sane and still contains the peak area
            s = min(s, c.peak - 5)                     # never drop what caused the reaction
            if 0 <= s < e <= duration and e - s <= max_len + 1 and e >= c.peak + 2 \
                    and abs(s - c.start) < 30 and abs(e - c.end) < 30:
                c.start, c.end = round(s, 2), round(e, 2)
        except (KeyError, ValueError, TypeError):
            pass
        c.title = d.get("title", "") or c.title
        c.caption = d.get("caption", "") or c.caption
        c.hashtags = d.get("hashtags", []) or c.hashtags
    return sorted(cands, key=lambda c: (c.ai_score or 0, c.score), reverse=True)
