"""Find hard scene changes (cuts) so a clip never jumps into a different scene."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path


def _scan(video: Path, a: float, b: float, threshold: float) -> list[float]:
    # -hwaccel auto: decode on the graphics card when possible (falls back to CPU by itself)
    # fps=10: compare 10 frames a second, plenty to catch a hard cut
    cmd = ["ffmpeg", "-v", "info", "-nostdin", "-hwaccel", "auto", "-ss", f"{a:.2f}", "-t", f"{b - a:.2f}",
           "-i", str(video), "-an", "-sn",
           "-vf", f"fps=10,scale=160:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if r.returncode != 0:                       # hardware decode not usable here: plain CPU decode
        r = subprocess.run([x for x in cmd if x not in ("-hwaccel", "auto")],
                           capture_output=True, text=True, errors="replace")
    return [round(a + float(m.group(1)), 2) for m in re.finditer(r"pts_time:([0-9.]+)", r.stderr)]


def detect_cuts(video: Path, windows: list[tuple[float, float]], threshold: float = 0.3) -> list[float]:
    from concurrent.futures import ThreadPoolExecutor

    # merge overlapping windows so nothing is decoded twice, then scan 4 at a time
    merged: list[list[float]] = []
    for a, b in sorted(windows):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    merged = [w for w in merged if w[1] - w[0] >= 1]
    print(f"[clipper] checking {len(merged)} part(s) for scene changes")
    cuts: list[float] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for found in ex.map(lambda w: _scan(video, w[0], w[1], threshold), merged):
            cuts += found
    cuts = sorted(set(cuts))
    # cuts closer than 1 s are the same transition (fades, flashes)
    merged: list[float] = []
    for t in cuts:
        if not merged or t - merged[-1] > 1.0:
            merged.append(t)
    return merged
