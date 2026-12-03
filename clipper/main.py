"""Clipper: YouTube link -> best moments -> vertical clips -> YouTube Shorts / Instagram Reels.

Examples
  python -m clipper.main run "https://youtube.com/watch?v=XXXX" --top 5
  python -m clipper.main run URL --top 3 --upload youtube,instagram --privacy public
  python -m clipper.main watch "https://youtube.com/@SomeChannel/streams" --every 30 --upload youtube
  python -m clipper.main run --local my_vod.mp4 --chat my_vod.live_chat.json --no-ai
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from . import download, picker, render, signals
from .env import load_env

load_env()


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-")[:50].lower() or "clip"


class Timer:
    def __init__(self):
        self.t0 = self.t = time.time()
        self.laps = []

    def lap(self, name):
        now = time.time()
        self.laps.append((name, now - self.t))
        self.t = now

    def summary(self):
        parts = ", ".join(f"{n} {d:.0f}s" for n, d in self.laps if d >= 0.5)
        print(f"[time] total {time.time() - self.t0:.0f}s  ({parts})")


def process(args, url: str | None) -> list[dict]:
    timer = Timer()
    if args.local:
        src = download.from_local(Path(args.local), Path(args.chat) if args.chat else None)
        key = slug(src.title)
        work = Path(args.out) / key
        work.mkdir(parents=True, exist_ok=True)
    else:
        vid = re.search(r"(?:v=|youtu\.be/|shorts/|live/)([\w-]{11})", url)
        key = vid.group(1) if vid else slug(url)
        work = Path(args.out) / key
        work.mkdir(parents=True, exist_ok=True)
        # downloads are shared between runs, so retrying the same link doesn't re-download
        src = download.fetch(url, Path(args.save_dir) / "cache" / key, cookies=args.cookies)
    # ---- copyright label (saved next to the clips, shown on the page)
    from . import copyright as cr
    if args.local:
        label = cr.for_local_file()
        info_full = {}
    else:
        try:
            info_full = json.loads((Path(args.save_dir) / "cache" / key / "source.info.json").read_text(encoding="utf-8"))
        except Exception:
            info_full = {}
        label = cr.analyze(info_full, [c for c in (args.my_channels or "").split(",") if c])
    (work / "copyright.json").write_text(json.dumps(label, ensure_ascii=False, indent=2), encoding="utf-8")
    from .naming import creator_name, needs_fix, third_person
    name = creator_name(info_full if not args.local else {}, args.creator_name) or "Bro"
    print(f"[clipper] creator in this video: {name}")
    print(f"[copyright] {label['label']} (risk: {label['risk']}){' + music warning' if label.get('music') else ''}")

    print(f"[clipper] '{src.title}'  {src.duration/60:.1f} min  "
          f"chat={'yes' if src.chat_path else 'no'}  heatmap={'yes' if src.heatmap else 'no'}")

    timer.lap("download")

    # ---- read the audio once, used for loudness AND speech
    from .transcribe import load_audio
    audio = load_audio(src.video_path)
    timer.lap("read audio")

    # ---- signals (cheap ones first)
    chat_msgs = signals.load_chat(src.chat_path) if src.chat_path else []
    sig = {
        "chat": signals.chat_hype(chat_msgs, src.duration) if chat_msgs else None,
        "audio": signals.audio_hype(src.video_path, src.duration, audio),
        "heatmap": signals.heatmap_hype(src.heatmap, src.duration) if src.heatmap else None,
        "transcript": None,
    }

    # ---- transcript (shared cache, so every run on this video reuses it)
    from .transcribe import cache_name, resolve_model, transcribe, transcribe_windows
    cache_dir = Path(args.save_dir) / "cache" / key
    model_name = resolve_model(args.whisper_model, args.device)
    full_cache = cache_dir / cache_name("full", model_name, args.captions)
    parts_cache = cache_dir / cache_name("parts", model_name, args.captions)
    segments = []
    if full_cache.exists():
        segments = transcribe(src.video_path, full_cache)
        print("[transcribe] reusing full transcript from an earlier run")
    elif not args.no_transcribe and args.speech_source == "youtube" and src.url:
        # fastest: YouTube already has captions with word timings -> no listening at all
        from . import yt_captions
        yt_captions.fetch(src.url, cache_dir, cookies=args.cookies)
        got = yt_captions.load(cache_dir, args.captions)
        if got:
            segments, what = got
            print(f"[transcribe] using {what}: {len(segments)} lines, no listening needed")
        else:
            print("[transcribe] no usable YouTube captions, listening instead")
    if not segments and not args.no_transcribe and args.full_listen and not full_cache.exists():
        segments = transcribe(src.video_path, full_cache, args.whisper_model, args.device, args.captions, audio)
    if segments:
        sig["transcript"] = signals.transcript_hype(segments, src.duration)
        sig["silence"] = signals.silence_hype(segments, audio, src.duration)

    score = picker.combine(sig)
    # over-generate: some get merged into compilations, and the AI judge throws some away
    pool = min(args.top * 2, args.top + 8) if not args.no_ai else args.top + 3
    cands = picker.pick(score, src.duration, top_n=pool, threshold=args.threshold, signals=sig)
    windows = picker.listen_windows(cands, src.duration)
    if not segments and not args.no_transcribe and cands:
        # fast mode: only listen around the moments we found
        segments = transcribe_windows(src.video_path, windows, parts_cache,
                                      args.whisper_model, args.device, args.captions, audio)
    timer.lap("listen")

    # ---- deep scan: the AI reads the whole transcript for quiet/funny/awkward moments
    deep = []
    if args.deep_scan and not args.no_ai and segments:
        from . import deepscan
        deep = deepscan.scan(segments, src.duration, src.title, args.top, args.min_len, args.max_len, creator=name)
        windows += [(max(0.0, c.start - 2), min(src.duration, c.end + 2)) for c in deep]
        timer.lap("deep scan")

    # ---- natural start/end for each moment
    from .scenes import detect_cuts
    cuts = detect_cuts(src.video_path, windows)
    cands = [picker.refine(c, segments, cuts, src.duration, max_len=args.max_len) for c in cands]
    if deep:
        from .deepscan import fit_to_scenes
        deep = [fit_to_scenes(c, cuts) for c in deep]
        # moments found by both keep the signal version (stronger evidence); new ones are added
        cands = picker.drop_overlaps(cands + deep)
        print(f"[clipper] {sum(1 for c in cands if 'deep_scan' in c.breakdown)} moment(s) added by deep scan")
    cands = picker.drop_overlaps(cands)
    print(f"[clipper] {len(cands)} candidate moments ({len(cuts)} scene changes nearby)")
    for c in cands:
        print(f"[clipper]   moment {c.start:.1f}-{c.end:.1f}s ({c.length:.0f}s) peak {c.peak:.0f}s")
    timer.lap("find boundaries")

    if cands and not args.no_ai:
        from . import llm
        from .judge import judge
        if not llm.available():
            print("[ai] no AI provider set up, picking clips without AI")
        else:
            try:
                judged = judge(cands, segments, chat_msgs, src.title, cuts, args.max_len, src.duration, args.min_len,
                               creator=name)
                good = [c for c in judged if (c.ai_score or 0) >= args.min_ai_score]
                # never end up with nothing just because the AI was strict
                cands = picker.drop_overlaps(good or judged[: max(1, args.top // 2)])
            except Exception as e:
                print(f"[ai] AI step failed ({e}) -> continuing without AI, clips are picked from the signals")
    cands = picker.group_short(cands, args.min_len, args.max_len, extend=lambda c: picker.extend_to_min(
        c, segments, cuts, src.duration, args.min_len))
    cands = cands[: args.top]
    del audio
    timer.lap("pick")

    # ---- make the clips, several at once
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for i, c in enumerate(cands, 1):
        title = c.title or third_person(src.title[:70], name)
        if needs_fix(title):                       # AI slipped into first person: fix it
            title = third_person(title, name)
        if c.caption and needs_fix(c.caption):
            c.caption = third_person(c.caption, name)
        out = work / "clips" / f"{i:02d}-{slug(title)}.mp4"
        what = f"compilation of {len(c.pieces)} moments" if c.pieces else f"{c.start:.1f}-{c.end:.1f}s"
        print(f"[render] {i}: {what} ({c.length:.0f}s) score={c.score} ai={c.ai_score} {title}")
        jobs.append((i, c, title, out))

    def make(job):
        i, c, title, out = job
        try:
            mode = args.hook_mode
            render.render_parts(src.video_path, c.parts, out, segments, layout=args.layout,
                                hook_text="" if mode == "off" else title,
                                hook_secs=None if mode == "full" else 3.0)
            print(f"[render] clip {i} ready")
            return True
        except Exception as e:                       # skip a broken clip, keep the rest
            print(f"[render] clip {i} FAILED, skipping: {e}")
            return False

    with ThreadPoolExecutor(max_workers=args.parallel) as pool_ex:
        ok = list(pool_ex.map(make, jobs))
    timer.lap("make clips")

    results = []
    for (i, c, title, out), good in zip(jobs, ok):
        if not good:
            continue
        rec = {**asdict(c), "title": title, "file": str(out), "uploads": {}, "length": round(c.length, 1)}
        tags = c.hashtags or ["shorts", "funny", "stream", "clips"]
        credit = f"\n\nFull stream: {src.url}" if src.url else ""
        caption = f"{c.caption or title}{credit}\n\n" + " ".join("#" + t.lstrip("#") for t in tags)

        for target in [t for t in args.upload.split(",") if t]:
            try:
                if target == "youtube":
                    from .upload_youtube import upload
                    rec["uploads"]["youtube"] = upload(out, title, caption, tags, privacy=args.privacy)
                elif target == "instagram":
                    from .upload_instagram import upload
                    rec["uploads"]["instagram"] = upload(out, caption)
            except Exception as e:                     # one failed upload shouldn't kill the batch
                print(f"[{target}] FAILED: {e}")
                rec["uploads"][target] = f"error: {e}"
        results.append(rec)

    if args.delete_source and not args.local and results:
        try:
            src.video_path.unlink()
            print("[clipper] deleted the full video to save space (clips are kept)")
        except OSError as e:
            print(f"[clipper] couldn't delete the full video: {e}")
    (work / "clips.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    timer.lap("upload/finish")
    timer.summary()
    print(f"[clipper] done -> {work/'clips'}")
    return results


def watch(args):
    """Poll a channel's /streams (or /videos) page and clip every new upload."""
    seen_file = Path(args.out) / "seen.json"
    seen = set(json.loads(seen_file.read_text(encoding="utf-8"))) if seen_file.exists() else set()
    while True:
        ids = subprocess.check_output([sys.executable, "-m", "yt_dlp", "--flat-playlist", "--print", "%(id)s|%(live_status)s",
                                       "--playlist-end", "5", args.url]).decode().split()
        for line in ids:
            vid, _, status = line.partition("|")
            if vid in seen or status in ("is_live", "is_upcoming"):
                continue                       # wait until the stream has ended and the VOD exists
            try:
                process(args, f"https://www.youtube.com/watch?v={vid}")
            except Exception as e:
                print(f"[watch] {vid} failed: {e}")
            seen.add(vid)
            seen_file.write_text(json.dumps(sorted(seen)))
        print(f"[watch] sleeping {args.every} min")
        time.sleep(args.every * 60)


def main():
    p = argparse.ArgumentParser(prog="clipper")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "watch"):
        s = sub.add_parser(name)
        s.add_argument("url", nargs="?")
        s.add_argument("--local", help="use a local video file instead of a URL")
        s.add_argument("--chat", help="live_chat.json for --local")
        s.add_argument("--top", type=int, default=5, help="how many clips to make")
        s.add_argument("--max-len", type=float, default=59)
        s.add_argument("--min-len", type=float, default=15,
                       help="shorter moments are combined 2-3 at a time into one clip")
        s.add_argument("--threshold", type=float, default=1.0, help="min combined signal score")
        s.add_argument("--layout", choices=["blur", "crop"], default="blur")
        s.add_argument("--hook", action="store_true", help="(old) show the title for the first 3s")
        s.add_argument("--hook-mode", default="full", choices=["full", "3s", "off"],
                       help="title text at the top: whole clip, first 3 seconds, or off")
        s.add_argument("--creator-name", default="", help="name used in titles (default: from the channel name)")
        s.add_argument("--no-ai", action="store_true", help="skip the AI judge")
        s.add_argument("--deep-scan", action="store_true",
                       help="AI reads the whole transcript to find quiet funny/awkward moments")
        s.add_argument("--min-ai-score", type=float, default=6)
        s.add_argument("--no-transcribe", action="store_true")
        s.add_argument("--speech-source", default="youtube", choices=["youtube", "listen"],
                       help="youtube = use YouTube's captions when available (instant); listen = always transcribe")
        s.add_argument("--full-listen", action="store_true",
                       help="transcribe the whole video (slow) instead of only around hot moments")
        s.add_argument("--whisper-model", default="auto",
                       help="auto (best for your PC), base, small, medium, large-v3-turbo")
        s.add_argument("--captions", default="auto", choices=["auto", "english", "hinglish"],
                       help="auto = English speech->English, Hindi speech->Hinglish")
        s.add_argument("--device", default="auto")
        s.add_argument("--upload", default="", help="comma list: youtube,instagram")
        s.add_argument("--privacy", default="private", choices=["private", "unlisted", "public"])
        s.add_argument("--cookies", help="cookies.txt for yt-dlp if YouTube asks you to sign in")
        s.add_argument("--my-channels", default="", help="comma-separated YouTube channel IDs that are yours")
        s.add_argument("--out", default="output")
        s.add_argument("--parallel", type=int, default=3, help="clips rendered at the same time")
        s.add_argument("--save-dir", default="output", help="where downloads and caches are kept")
        s.add_argument("--delete-source", action="store_true",
                       help="delete the full downloaded video once the clips are made")
        if name == "watch":
            s.add_argument("--every", type=float, default=30, help="minutes between checks")
    args = p.parse_args()
    if args.cmd == "run":
        if not (args.url or args.local):
            p.error("give a URL or --local FILE")
        process(args, args.url)
    else:
        watch(args)


if __name__ == "__main__":
    main()
