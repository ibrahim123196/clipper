"""Turn the per-second signals into clip moments with natural start/end points.

1. pick()     finds the peaks (where something happens) and the "hot" stretch around each
2. refine()   sets real boundaries: start at the sentence that sets the moment up, end once the
              reaction is over at a sentence end + pause, and never cross a scene change
3. group_short() joins moments that are too short (e.g. a 5 s reaction) into 2-3 clip compilations
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Candidate:
    peak: float
    start: float
    end: float
    score: float
    breakdown: dict = field(default_factory=dict)
    title: str = ""
    caption: str = ""
    hashtags: list[str] = field(default_factory=list)
    ai_score: float | None = None
    hot_a: float = 0.0          # where the signal started rising
    hot_b: float = 0.0          # where it calmed down again
    pieces: list = field(default_factory=list)   # [(start, end), ...] for compilations

    @property
    def length(self) -> float:
        if self.pieces:
            return sum(e - s for s, e in self.pieces)
        return self.end - self.start

    @property
    def parts(self) -> list[tuple[float, float]]:
        return [tuple(p) for p in self.pieces] if self.pieces else [(self.start, self.end)]


DEFAULT_WEIGHTS = {"chat": 0.40, "audio": 0.25, "heatmap": 0.25, "transcript": 0.10, "silence": 0.12}


def combine(signals: dict[str, np.ndarray], weights: dict[str, float] | None = None) -> np.ndarray:
    weights = weights or DEFAULT_WEIGHTS
    active = {k: v for k, v in signals.items() if v is not None and np.any(v)}
    if not active:
        raise ValueError("No usable signals (no chat, heatmap, audio or transcript).")
    total_w = sum(weights.get(k, 0.1) for k in active)
    n = max(v.size for v in active.values())
    score = np.zeros(n)
    for k, v in active.items():
        v = np.clip(np.pad(v, (0, n - v.size)), -2, 8)   # ignore quiet dips, cap outliers
        score += (weights.get(k, 0.1) / total_w) * v
    return score


# ------------------------------------------------------------------ 1. peaks
def pick(score: np.ndarray, duration: float, top_n: int = 5, min_gap: float = 25,
         threshold: float = 1.0, signals: dict | None = None) -> list[Candidate]:
    order = np.argsort(score)[::-1]
    chosen: list[Candidate] = []
    for p in order:
        if score[p] < threshold or len(chosen) >= top_n:
            break
        if any(abs(p - c.peak) < min_gap for c in chosen):
            continue
        hot = score[p] * 0.4
        a = p
        while a > 0 and p - a < 20 and score[a - 1] > hot:
            a -= 1
        b = p
        while b < score.size - 1 and b - p < 25 and score[b + 1] > hot:
            b += 1
        bd = {k: round(float(v[p]), 2) for k, v in (signals or {}).items() if v is not None and p < v.size}
        chosen.append(Candidate(peak=float(p), start=float(max(0, p - 10)), end=float(min(duration, p + 10)),
                                score=round(float(score[p]), 2), breakdown=bd,
                                hot_a=float(a), hot_b=float(b)))
    return chosen


def listen_windows(cands: list[Candidate], duration: float) -> list[tuple[float, float]]:
    """Parts of the video to transcribe / scan for scene changes (enough to find good boundaries)."""
    return [(max(0.0, c.hot_a - 15), min(duration, c.hot_b + 18)) for c in cands]


# ------------------------------------------------------------------ 2. boundaries
PAUSE = 0.35          # gap between sentences that counts as a natural pause
STRONG_PAUSE = 0.8    # a real break in talking: the best places to start/end a clip
SETUP = 10.0          # a loud reaction is usually caused by something 5-15 s earlier
MIN_SETUP = 6.0       # always include at least this much before the peak
MAX_SETUP = 25.0
MIN_AFTER = 4.0       # keep at least this much after the peak (the reaction itself)


def _boundaries(segments: list[dict], pause: float = PAUSE):
    segs = sorted(segments, key=lambda s: s["start"])
    starts, ends = [], []
    for i, s in enumerate(segs):
        prev_end = segs[i - 1]["end"] if i else -99
        prev_txt = segs[i - 1]["text"].rstrip() if i else "."
        if s["start"] - prev_end >= pause or prev_txt[-1:] in ".!?":
            starts.append(s["start"])
        nxt_start = segs[i + 1]["start"] if i + 1 < len(segs) else 1e9
        if nxt_start - s["end"] >= pause or s["text"].rstrip()[-1:] in ".!?":
            ends.append(s["end"])
    return starts, ends


def _speaking_at(t: float, segments: list[dict]) -> dict | None:
    for s in segments:
        if s["start"] < t < s["end"]:
            return s
    return None


def refine(c: Candidate, segments: list[dict], cuts: list[float], duration: float,
           max_len: float = 59, tail: float = 1.5) -> Candidate:
    """Clip = setup (what caused the reaction) + peak + reaction, cut at natural pauses."""
    p, a, b = c.peak, c.hot_a, c.hot_b
    prev_cut = max((t for t in cuts if t <= p - 0.5), default=None)
    next_cut = min((t for t in cuts if t >= p + 0.5), default=None)
    lo = max(0.0, p - MAX_SETUP, prev_cut if prev_cut is not None else -1e9)
    hi = min(duration, p + 25, (next_cut - 0.05) if next_cut is not None else 1e9)

    starts, ends = _boundaries(segments)
    strong_starts, strong_ends = _boundaries(segments, STRONG_PAUSE)

    # ---- start: aim ~10 s before the peak (earlier if the excitement built up earlier),
    #      at a real pause in talking, but never later than MIN_SETUP before the peak
    target = min(p - SETUP, a - 2)
    latest = p - MIN_SETUP
    if lo >= latest:
        start = lo                                   # scene change right before: start at the cut
    else:
        target = min(max(target, lo), latest)
        start = None
        for pool in (strong_starts, starts):
            opts = [x for x in pool if lo <= x <= latest]
            if opts:
                start = min(opts, key=lambda x: abs(x - target))
                break
        if start is None:
            start = target
            seg = _speaking_at(start, segments)      # don't start mid-word
            if seg and seg["start"] >= lo:
                start = seg["start"]

    # ---- end: after the reaction has calmed down, at a pause
    t_end = min(hi, max(b + tail, p + MIN_AFTER))
    end = None
    for pool in (strong_ends, ends):
        opts = [x for x in pool if t_end <= x <= hi]
        if opts:
            end = min(min(opts) + 0.4, hi)
            break
    if end is None:
        end = t_end
        seg = _speaking_at(end, segments)            # finish the current sentence if we can
        if seg and seg["end"] <= hi:
            end = min(seg["end"] + 0.4, hi)
        elif next_cut is not None and next_cut - 0.05 <= hi + 0.01:
            end = hi                                 # stop right before the scene change

    # ---- too long: trim setup first (but keep MIN_SETUP), then the tail
    if end - start > max_len:
        later = [x for x in starts if end - max_len <= x <= p - MIN_SETUP]
        start = min(later) if later else max(start, min(end - max_len, p - MIN_SETUP))
    if end - start > max_len:
        early = [x for x in ends if p + 2 <= x <= start + max_len]
        end = max(early) if early else start + max_len
    c.start, c.end = round(max(0.0, start), 2), round(min(duration, end), 2)
    return c


def drop_overlaps(cands: list[Candidate]) -> list[Candidate]:
    """Keep the stronger of two clips that overlap a lot (input is ranked best-first)."""
    kept: list[Candidate] = []
    for c in cands:
        if all(min(c.end, k.end) - max(c.start, k.start) < 0.3 * min(c.length, k.length) for k in kept):
            kept.append(c)
    return kept


# ------------------------------------------------------------------ 3. short moments -> compilations
def extend_to_min(c: Candidate, segments: list[dict], cuts: list[float], duration: float,
                  min_len: float) -> Candidate:
    """Add whole sentences of context (same scene only) until the clip reaches min_len."""
    if c.length >= min_len or c.pieces:
        return c
    starts, ends = _boundaries(segments)
    prev_cut = max((t for t in cuts if t <= c.start + 0.5), default=0.0)
    next_cut = min((t for t in cuts if t >= c.end - 0.5), default=duration)
    for _ in range(12):
        if c.end - c.start >= min_len:
            break
        earlier = [x for x in starts if prev_cut <= x < c.start - 0.5]
        later = [x for x in ends if c.end + 0.5 < x <= next_cut - 0.05]
        if not earlier and not later:
            break
        # prefer adding setup before the moment, it reads more naturally than trailing talk
        if earlier and (c.start - max(earlier) <= 8 or not later):
            c.start = round(max(earlier), 2)
        else:
            c.end = round(min(later) + 0.4, 2)
    return c


def group_short(cands: list[Candidate], min_len: float, max_len: float, max_pieces: int = 3,
                extend=None) -> list[Candidate]:
    """Moments shorter than min_len are joined (2-3 at a time, in video order) into one clip.
    A short moment left over is added to a compilation, or extended with whole sentences."""
    tiny = min_len * 0.6
    long_ones = [c for c in cands if c.length >= min_len]
    almost = [c for c in cands if tiny <= c.length < min_len]
    if extend:
        almost = [extend(c) for c in almost]
    long_ones += almost                                  # a bit short but complete: keep as its own clip
    short = [c for c in cands if c.length < tiny]
    groups, cur = [], []
    for c in short:                                  # best moments first
        if cur and (sum(x.length for x in cur) + c.length > max_len or len(cur) >= max_pieces):
            groups.append(cur)
            cur = []
        cur.append(c)
        if sum(x.length for x in cur) >= min_len:
            groups.append(cur)
            cur = []
    leftovers = cur
    if leftovers and groups and len(groups[-1]) + len(leftovers) <= max_pieces + 1 \
            and sum(x.length for x in groups[-1] + leftovers) <= max_len:
        groups[-1] += leftovers
        leftovers = []
    if leftovers and extend:
        grown = [extend(c) for c in leftovers]
        long_ones += [c for c in grown if c.length >= min_len * 0.9]
        leftovers = [c for c in grown if c.length < min_len * 0.9]
    out = list(long_ones)
    for g in groups:
        if len(g) == 1:
            out.append(g[0])
            continue
        g = sorted(g, key=lambda x: x.start)
        best = max(g, key=lambda x: (x.ai_score or 0, x.score))
        comp = Candidate(peak=best.peak, start=g[0].start, end=g[-1].end,
                         score=round(sum(x.score for x in g) / len(g), 2), breakdown=best.breakdown,
                         title=best.title, caption=best.caption, hashtags=best.hashtags,
                         ai_score=max((x.ai_score for x in g if x.ai_score is not None), default=None),
                         pieces=[(x.start, x.end) for x in g])
        out.append(comp)
    # a lonely short leftover is still shown if we'd otherwise have nothing
    if not out and leftovers:
        out = leftovers
    return sorted(out, key=lambda x: ((x.ai_score or 0), x.score), reverse=True)
