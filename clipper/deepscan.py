"""Deep scan: the AI reads the WHOLE transcript and points out moments that loudness,
chat and replay data can miss: deadpan jokes, awkward silences, roasts, funny lines,
story payoffs, surprising reveals, wholesome moments.

With YouTube captions the transcript is free and instant, so this costs one or a few
small AI calls per video (a 30-minute video is ~5,000 words).
"""
from __future__ import annotations

import math

from . import llm
from .picker import Candidate

PROMPT = """You are an expert short-form editor finding moments in a video to post as
YouTube Shorts / Instagram Reels. Video title: {title}
Creator in the video: {creator}

Write "title" and "caption" like a fan clip channel, in THIRD PERSON about the creator:
use their name ("{creator}") or casual words like "bro" / "he" - NEVER "I", "me", "my" or "we"
as if you were the creator. Good: "{creator} Can't Believe He Got Away With This".
Bad: "I Can't Believe I Got Away With This".

Below is a timestamped transcript ({part}). [start-end] are seconds.
{gaps}
{lines}

Find up to {k} moments that would work as standalone short clips. Look especially for things
a loudness detector would MISS:
- deadpan or quietly delivered jokes, funny one-liners, roasts, banter
- awkward silences or awkward exchanges (a long pause after something cringe/weird is a signal)
- story payoffs, surprising reveals, plot twists, "wait what" moments
- wholesome or relatable moments
Also include obviously hype moments if they are great.

Each moment must make sense on its own: include the setup that leads to the payoff,
end right after the payoff/reaction. Length {min_len:.0f}-{max_len:.0f} seconds. Use sentence boundaries.
Skip boring talk, intros, sponsor reads, and "like and subscribe".

Reply ONLY with a JSON array:
[{{"start": <sec>, "end": <sec>, "peak": <sec of the punchline/payoff>, "score": <1-10 viral potential>,
  "type": "funny|awkward|story|hype|wholesome|other", "why": "<one short line>", "title": "<under 70 chars>"}}]
Return [] if nothing is good."""


def _fmt(segments, a, b):
    return "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}"
                     for s in segments if s["end"] > a and s["start"] < b)


def _gap_notes(segments, a, b):
    """Point out long silences inside talky stretches, the model can't 'hear' them otherwise."""
    notes = []
    segs = [s for s in segments if s["end"] > a and s["start"] < b]
    for x, y in zip(segs, segs[1:]):
        if y["start"] - x["end"] >= 3:
            notes.append(f"{x['end']:.1f}-{y['start']:.1f} ({y['start'] - x['end']:.0f}s of silence)")
    return ("Silences: " + ", ".join(notes[:40])) if notes else ""


def scan(segments: list[dict], duration: float, title: str, want: int,
         min_len: float = 15, max_len: float = 59, chunk_sec: float = 900,
         creator: str = "the creator") -> list[Candidate]:
    if not segments or not llm.available():
        return []
    n_chunks = max(1, math.ceil(duration / chunk_sec))
    k = max(2, math.ceil(want * 1.5 / n_chunks) + 1)
    out: list[Candidate] = []
    print(f"[ai] deep scan: {llm.describe()} is reading the whole transcript ({n_chunks} part(s))")
    for n in range(n_chunks):
        a, b = n * chunk_sec, min(duration, (n + 1) * chunk_sec + 30)
        lines = _fmt(segments, a, b)
        if len(lines) < 200:
            continue
        prompt = PROMPT.format(title=title, part=f"part {n + 1} of {n_chunks}" if n_chunks > 1 else "whole video",
                               gaps=_gap_notes(segments, a, b), lines=lines[:60000], k=k,
                               min_len=min_len, max_len=max_len, creator=creator)
        try:
            data = llm.extract_json(llm.ask(prompt, 4000), "array")
        except Exception as e:
            print(f"[ai] deep scan part {n + 1} failed ({str(e)[:150]}), skipping it")
            continue
        for d in data:
            try:
                s, e = float(d["start"]), float(d["end"])
                p = float(d.get("peak", (s + e) / 2))
            except (KeyError, TypeError, ValueError):
                continue
            if not (0 <= s < e <= duration + 1) or e - s < 4:
                continue
            if e - s > max_len:
                s = max(s, e - max_len)
            p = min(max(p, s), e)
            c = Candidate(peak=round(p, 1), start=round(s, 2), end=round(min(e, duration), 2),
                          score=round(float(d.get("score", 5)) / 2, 2), hot_a=s, hot_b=e,
                          title=str(d.get("title", ""))[:90], ai_score=float(d.get("score", 5)))
            c.breakdown = {"deep_scan": d.get("type", "other"), "why": str(d.get("why", ""))[:150]}
            out.append(c)
    out.sort(key=lambda c: c.ai_score or 0, reverse=True)
    print(f"[ai] deep scan found {len(out)} moment(s): " +
          ", ".join(f"{c.start:.0f}s {c.breakdown['deep_scan']}" for c in out[:8]))
    return out


def fit_to_scenes(c: Candidate, cuts: list[float]) -> Candidate:
    """Keep an AI-chosen moment inside one scene."""
    before = [t for t in cuts if c.start + 0.5 < t <= c.peak]
    after = [t for t in cuts if c.peak < t < c.end - 0.5]
    if before:
        c.start = round(max(before), 2)
    if after:
        c.end = round(min(after) - 0.05, 2)
    return c
