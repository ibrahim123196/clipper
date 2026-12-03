"""Cut a clip, make it vertical 9:16 (1080x1920) and burn in big word-by-word captions
(plus an optional title at the top, for the first seconds or the whole clip)."""
from __future__ import annotations

import re as _re
import subprocess
import threading
from pathlib import Path

W, H = 1080, 1920
SOUND_TAG = _re.compile(r"^[\[(].*[\])]$")        # [Music] [SCREAMING] (laughs) ...

_ENCODER: list[str] | None = None
_ENC_LOCK = threading.Lock()
CPU_ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
HWDEC = ["-hwaccel", "auto"]          # decode the source on the graphics card when possible
GPU_ENCODERS = [
    ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "21", "-b:v", "0"],   # NVIDIA
    ["-c:v", "h264_qsv", "-global_quality", "21"],                                     # Intel
    ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "21", "-qp_p", "21"],  # AMD
]


def encoder() -> list[str]:
    """Use the graphics card's video encoder if there is one (much faster), else the CPU."""
    global _ENCODER
    with _ENC_LOCK:
        if _ENCODER is None:
            _ENCODER = CPU_ENC
            for enc in GPU_ENCODERS:
                test = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=1080x1920:d=0.2",
                        *enc, "-f", "null", "-"]
                try:
                    if subprocess.run(test, capture_output=True, timeout=30).returncode == 0:
                        _ENCODER = enc
                        break
                except Exception:
                    pass
            print(f"[render] video encoder: {_ENCODER[1]}")
        return _ENCODER


def _ts(t: float) -> str:
    h, r = divmod(max(t, 0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def write_captions(segments: list[dict], start: float, end: float, path: Path,
                   font: str = "Arial Black", words_per_line: int = 3, hook_text: str = "",
                   hook_secs: float | None = None) -> bool:
    words = [w for s in segments for w in s.get("words", [])
             if w["end"] > start and w["start"] < end and w["word"] and not SOUND_TAG.match(w["word"].strip())]
    if not words and not hook_text:
        return False
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},86,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,6,2,2,60,60,520,1
Style: Hook,{font},64,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,5,2,8,60,60,240,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    if hook_text:
        safe = hook_text.replace("{", "").replace("}", "").replace("\n", " ")
        until = (end - start) if hook_secs is None else min(hook_secs, end - start)
        lines.append(f"Dialogue: 1,{_ts(0)},{_ts(until)},Hook,,0,0,0,,{safe}")
    for i in range(0, len(words), words_per_line):
        chunk = words[i:i + words_per_line]
        a = chunk[0]["start"] - start
        b = (words[i + words_per_line]["start"] if i + words_per_line < len(words) else chunk[-1]["end"]) - start
        # highlight each word in yellow as it is spoken (karaoke style)
        parts = []
        for w in chunk:
            dur_cs = max(1, int((w["end"] - w["start"]) * 100))
            txt = w["word"].upper().replace("{", "").replace("}", "")
            parts.append(f"{{\\kf{dur_cs}}}{txt}")
        lines.append(f"Dialogue: 0,{_ts(a)},{_ts(min(b, end - start))},Cap,,0,0,0,,{' '.join(parts)}")
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    return True


def render(video: Path, start: float, end: float, out: Path, segments: list[dict] | None = None,
           layout: str = "blur", hook_text: str = "", hook_secs: float | None = None) -> Path:
    """layout:
      'blur'  - full 16:9 frame centred, blurred zoomed copy behind (works for any stream)
      'crop'  - centre crop to 9:16 (good when the action is in the middle, e.g. IRL streams)
    """
    video, out = Path(video).resolve(), Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if layout == "crop":
        vf = f"[0:v]crop=ih*9/16:ih,scale={W}:{H},setsar=1[v]"
    else:
        vf = (f"[0:v]split[a][b];"
              f"[a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},"
              f"boxblur=8:2,scale={W}:{H},eq=brightness=-0.15[bg];"
              f"[b]scale={W}:-2[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[v]")
    ass = out.with_suffix(".ass")
    if write_captions(segments or [], start, end, ass, hook_text=hook_text, hook_secs=hook_secs):
        # ffmpeg's filter syntax breaks on Windows drive letters ("C:"), so ffmpeg runs
        # inside the clip folder and gets the caption file by name only
        vf = vf[:-3] + f",subtitles={ass.name}[v]"

    def cmd(enc):
        return ["ffmpeg", "-y", "-v", "error", *HWDEC, "-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", str(video),
                "-filter_complex", vf, "-map", "[v]", "-map", "0:a?", *enc, "-pix_fmt", "yuv420p",
                "-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
                "-movflags", "+faststart", str(out)]

    global HWDEC
    enc = encoder()
    r = subprocess.run(cmd(enc), cwd=out.parent, capture_output=True, text=True, errors="replace")
    if r.returncode != 0 and HWDEC:
        HWDEC = []                    # hardware decoding not usable on this PC: decode on the CPU
        r = subprocess.run(cmd(enc), cwd=out.parent, capture_output=True, text=True, errors="replace")
    if r.returncode != 0 and enc is not CPU_ENC:
        # GPU encoder busy or failed for this clip -> do it on the CPU instead
        r = subprocess.run(cmd(CPU_ENC), cwd=out.parent, capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-600:] or f"ffmpeg exit code {r.returncode}")
    return out


def render_parts(video: Path, parts: list[tuple[float, float]], out: Path, segments: list[dict] | None = None,
                 layout: str = "blur", hook_text: str = "", hook_secs: float | None = None) -> Path:
    """One moment -> one render. Several short moments -> render each, then join them."""
    if len(parts) == 1:
        return render(video, parts[0][0], parts[0][1], out, segments, layout, hook_text, hook_secs)
    out = Path(out).resolve()
    tmp = []
    try:
        for n, (a, b) in enumerate(parts):
            piece = out.with_name(f"{out.stem}.part{n}.mp4")
            # whole-clip title stays on every part; a 3-second title only opens the first part
            keep = hook_secs is None or n == 0
            render(video, a, b, piece, segments, layout, hook_text if keep else "", hook_secs)
            tmp.append(piece)
        lst = out.with_suffix(".txt")
        lst.write_text("".join(f"file '{p.name}'\n" for p in tmp), encoding="utf-8")
        tmp.append(lst)
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst.name,
                            "-c", "copy", "-movflags", "+faststart", out.name],
                           cwd=out.parent, capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip()[-600:])
    finally:
        for f in tmp:
            for extra in (f, f.with_suffix(".ass")):
                try:
                    extra.unlink()
                except OSError:
                    pass
    return out
