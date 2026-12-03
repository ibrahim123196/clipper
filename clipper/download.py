"""Download a YouTube video plus everything useful for finding highlights:
- the video file
- the info JSON (contains YouTube's "Most Replayed" heatmap when available)
- the live chat replay (for past live streams)
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Source:
    video_path: Path
    title: str
    duration: float
    heatmap: list[dict]           # [{start_time, end_time, value}]
    chat_path: Path | None        # .live_chat.json (one JSON object per line)
    uploader: str = ""
    url: str = ""


def _codec(video: Path) -> str:
    try:
        return subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "stream=codec_name", "-of", "csv=p=0", str(video)]).decode().strip()
    except Exception:
        return ""


def fetch(url: str, workdir: Path, max_height: int = 1080, cookies: str | None = None) -> Source:
    workdir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(workdir / "source.%(ext)s")
    cmd = [
        sys.executable, "-m", "yt_dlp", url,
        # prefer H.264: it decodes many times faster than AV1/VP9 and every GPU can decode it
        "-f", (f"bv*[vcodec^=avc1][height<={max_height}]+ba[ext=m4a]/bv*[vcodec^=avc1][height<={max_height}]+ba/"
               f"bv*[height<={max_height}]+ba/b[height<={max_height}]"),
        "--merge-output-format", "mp4",
        "-o", out_tmpl,
        "--write-info-json",
        "--write-subs", "--sub-langs", "live_chat",   # chat replay for past streams
        "--no-playlist",
        "--retries", "10", "--fragment-retries", "10",
    ]
    if cookies:
        cmd += ["--cookies", cookies]
    have = workdir / "source.mp4"
    if have.exists() and _codec(have) in ("av1", "vp9"):
        print(f"[download] cached copy is {_codec(have).upper()} (slow to process), getting H.264 instead")
        have.unlink()
    if have.exists() and (workdir / "source.info.json").exists():
        print("[download] already downloaded, reusing", workdir)
    else:
        print("[download]", " ".join(cmd))
        subprocess.run(cmd, check=True)

    info = json.loads((workdir / "source.info.json").read_text(encoding="utf-8"))
    chat = workdir / "source.live_chat.json"
    return Source(
        video_path=workdir / "source.mp4",
        title=info.get("title", ""),
        duration=float(info.get("duration") or 0),
        heatmap=info.get("heatmap") or [],
        chat_path=chat if chat.exists() else None,
        uploader=info.get("uploader", ""),
        url=url,
    )


def from_local(video: Path, chat: Path | None = None) -> Source:
    """Use a file you already have (e.g. your own VOD export)."""
    dur = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(video)]).decode().strip())
    return Source(video_path=video, title=video.stem, duration=dur, heatmap=[], chat_path=chat)
