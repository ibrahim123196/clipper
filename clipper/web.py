"""Local web app for Clipper.

Start it from the project folder (the one with README.md):
    python -m clipper.web
then open http://localhost:8000 in your browser.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from . import llm
from .env import load_env
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

ROOT = Path.cwd()
STATIC = Path(__file__).parent / "static"
SETTINGS_FILE = ROOT / "settings.json"
DEFAULT_SETTINGS = {"save_dir": str((ROOT / "output").resolve()), "delete_source": False,
                    "configured": False, "known_dirs": [], "ask_every_time": True,
                    "my_channels": []}
PICK_LOCK = threading.Lock()


def load_settings() -> dict:
    s = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            s.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    return s


def save_settings(s: dict):
    SETTINGS_FILE.write_text(json.dumps(s, indent=2), encoding="utf-8")


SETTINGS = load_settings()


def save_dir() -> Path:
    return Path(SETTINGS["save_dir"])


def jobs_dir() -> Path:
    d = save_dir() / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d

app = Flask(__name__, static_folder=None)
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()

STAGES = ["download", "transcribe", "detect", "judge", "render", "upload", "done"]


# ------------------------------------------------------------------ helpers
def _job_dir(job: dict) -> Path:
    return Path(job.get("dir") or (jobs_dir() / job["id"]))


def _job_file(job: dict) -> Path:
    return _job_dir(job) / "job.json"


def _save(job: dict):
    p = _job_file(job)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({k: v for k, v in job.items() if k != "proc"}, indent=2), encoding="utf-8")


def _load_all():
    dirs = {str(save_dir())} | set(SETTINGS.get("known_dirs", []))
    files = [f for d in dirs for f in (Path(d) / "jobs").glob("*/job.json")]
    for f in files:
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
            if j.get("status") == "running":
                j["status"] = "stopped"       # server restarted mid-job
            j["dir"] = str(f.parent)
            JOBS[j["id"]] = j
        except Exception:
            pass


def _clips_for(job: dict) -> list[dict]:
    files = list(_job_dir(job).glob("*/clips.json"))
    if not files:
        return []
    clips = json.loads(files[0].read_text(encoding="utf-8"))
    for i, c in enumerate(clips):
        c["index"] = i
        try:
            rel = Path(c["file"]).resolve().relative_to(_job_dir(job).resolve()).as_posix()
        except ValueError:
            rel = Path(c["file"]).name
        c["url"] = f"/media/{job['id']}/{rel}"
        c.update(job.get("edits", {}).get(str(i), {}))
    return clips


def _kill_tree(proc):
    """End the clipper AND everything it started (downloader, ffmpeg, speech model)."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _stage_from_line(line: str, cur: str) -> str:
    if line.startswith("[download]"):
        return "download"
    if line.startswith("[transcribe]") or line.startswith("[captions]"):
        return "transcribe"
    if "scene changes" in line or line.startswith("[ai]"):
        return "judge"
    if "candidate moments" in line:
        return "judge"
    if line.startswith("[clipper] '"):
        return "transcribe"
    if line.startswith("[render]"):
        return "render"
    if line.startswith("[youtube]") or line.startswith("[instagram]"):
        return "upload"
    return cur


def _run_job(job: dict):
    o = job["options"]
    src = o["url"].strip().strip('"')
    cmd = [sys.executable, "-u", "-m", "clipper.main", "run"]
    if Path(src).exists():
        cmd += ["--local", src]
    else:
        cmd += [src]
    cmd += ["--top", str(o.get("top", 5)), "--max-len", str(o.get("max_len", 59)),
            "--min-len", str(o.get("min_len", 15)),
            "--layout", o.get("layout", "blur"), "--whisper-model", o.get("whisper_model", "auto"),
            "--captions", o.get("captions", "auto"),
            "--speech-source", o.get("speech_source", "youtube"),
            "--min-ai-score", str(o.get("min_ai_score", 6)), "--privacy", o.get("privacy", "private"),
            "--out", str(_job_dir(job)), "--save-dir", job.get("save_dir") or str(save_dir()),
            "--my-channels", ",".join(c["id"] for c in SETTINGS.get("my_channels", []))]
    if SETTINGS.get("delete_source"):
        cmd.append("--delete-source")
    cmd += ["--hook-mode", o.get("hook_mode") or ("3s" if o.get("hook") else "off")]
    if o.get("creator_name", "").strip():
        cmd += ["--creator-name", o["creator_name"].strip()]
    if o.get("full_listen"):
        cmd.append("--full-listen")
    if not o.get("ai", True):
        cmd.append("--no-ai")
    elif o.get("deep_scan"):
        cmd.append("--deep-scan")
    if o.get("auto_upload"):
        cmd += ["--upload", ",".join(o.get("targets", []))]
    if o.get("cookies"):
        cmd += ["--cookies", o["cookies"]]

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    job["log"].append("$ " + " ".join(cmd))
    try:
        extra = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=env, bufsize=1, **extra)
        job["proc"] = proc
        for line in proc.stdout:
            if job.get("cancelled"):
                break
            line = line.rstrip()
            if not line:
                continue
            with LOCK:
                job["log"].append(line)
                job["log"] = job["log"][-800:]
                job["stage"] = _stage_from_line(line, job["stage"])
        if job.get("cancelled"):
            _kill_tree(proc)
        proc.wait()
        ok = proc.returncode == 0 and not job.get("cancelled")
        job["status"] = "done" if ok else ("stopped" if job.get("cancelled") else "failed")
        job["stage"] = "done" if ok else job["stage"]
    except Exception as e:
        job["log"].append(f"ERROR: {e}")
        job["status"] = "failed"
    job.pop("proc", None)
    job["finished"] = time.time()
    _save(job)


# ------------------------------------------------------------------ API
@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/api/status")
def status():
    def has(cmd):
        return shutil.which(cmd) is not None
    try:
        import yt_dlp  # noqa: F401
        ytdlp = True
    except ImportError:
        ytdlp = has("yt-dlp")
    try:
        import faster_whisper  # noqa: F401
        whisper = True
    except ImportError:
        whisper = False
    return jsonify({
        "ffmpeg": has("ffmpeg"),
        "yt_dlp": ytdlp,
        "whisper": whisper,
        "ai": llm.available(),
        "ai_name": llm.describe(),
        "youtube": (ROOT / "client_secret.json").exists(),
        "youtube_logged_in": (ROOT / "yt_token.json").exists(),
        "instagram": bool(os.environ.get("IG_USER_ID") and os.environ.get("IG_ACCESS_TOKEN")),
    })


@app.post("/api/jobs")
def create_job():
    o = request.get_json(force=True)
    if not o.get("url", "").strip():
        return jsonify({"error": "Paste a YouTube link first"}), 400
    if o.get("save_dir"):
        try:
            _use_folder(_check_folder(o["save_dir"]))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        if o.get("dont_ask"):
            SETTINGS["ask_every_time"] = False
        SETTINGS["configured"] = True
        save_settings(SETTINGS)
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    job = {"id": jid, "options": o, "status": "running", "stage": "download", "log": [],
           "created": time.time(), "edits": {}, "uploads": {}, "dir": str(jobs_dir() / jid),
           "save_dir": str(save_dir())}
    JOBS[jid] = job
    _save(job)
    threading.Thread(target=_run_job, args=(job,), daemon=True).start()
    return jsonify({"id": jid})


@app.get("/api/jobs")
def list_jobs():
    out = []
    for j in sorted(JOBS.values(), key=lambda j: j["created"], reverse=True):
        out.append({"id": j["id"], "url": j["options"].get("url"), "status": j["status"],
                    "created": j["created"], "clips": len(_clips_for(j)) if j["status"] == "done" else 0})
    return jsonify(out)


@app.get("/api/jobs/<jid>")
def get_job(jid):
    j = JOBS.get(jid) or abort(404)
    with LOCK:
        data = {k: v for k, v in j.items() if k != "proc"}
    data["clips"] = _clips_for(j) if j["status"] in ("done", "failed", "stopped") else []
    cr = next(_job_dir(j).glob("*/copyright.json"), None)
    if cr:
        try:
            data["copyright"] = json.loads(cr.read_text(encoding="utf-8"))
        except Exception:
            pass
    return jsonify(data)


@app.post("/api/jobs/<jid>/cancel")
def cancel_job(jid):
    j = JOBS.get(jid) or abort(404)
    j["cancelled"] = True
    _kill_tree(j.get("proc"))
    j["status"] = "stopped"
    j["log"].append("Stopped.")
    _save(j)
    return jsonify({"ok": True})


@app.delete("/api/jobs/<jid>")
def delete_job(jid):
    j = JOBS.pop(jid, None) or abort(404)
    j["cancelled"] = True
    _kill_tree(j.get("proc"))
    shutil.rmtree(_job_dir(j), ignore_errors=True)
    return jsonify({"ok": True})


@app.post("/api/jobs/<jid>/clips/<int:idx>")
def edit_clip(jid, idx):
    j = JOBS.get(jid) or abort(404)
    j["edits"][str(idx)] = {k: v for k, v in request.get_json(force=True).items()
                            if k in ("title", "caption", "hashtags")}
    _save(j)
    return jsonify({"ok": True})


@app.post("/api/jobs/<jid>/clips/<int:idx>/upload")
def upload_clip(jid, idx):
    j = JOBS.get(jid) or abort(404)
    body = request.get_json(force=True)
    target, privacy = body.get("target"), body.get("privacy", "private")
    clips = _clips_for(j)
    if idx >= len(clips):
        abort(404)
    c = clips[idx]
    key = f"{idx}:{target}"
    j["uploads"][key] = {"state": "uploading"}

    def work():
        tags = c.get("hashtags") or ["shorts", "funny", "stream"]
        caption = (c.get("caption") or c.get("title") or "") + "\n\n" + " ".join("#" + t.lstrip("#") for t in tags)
        cr = next(_job_dir(j).glob("*/copyright.json"), None)
        try:
            label = json.loads(cr.read_text(encoding="utf-8")) if cr else {}
        except Exception:
            label = {}
        if label.get("status") not in (None, "own", "local") and j["options"].get("url"):
            caption += f"\n\nOriginal video by {label.get('owner', 'the creator')}: {j['options']['url']}"
        try:
            if target == "youtube":
                from .upload_youtube import upload
                from .upload_youtube import LAST_CHANNEL
                rid = upload(Path(c["file"]), c.get("title") or "Clip", caption, tags, privacy=privacy)
                link = f"https://youtube.com/shorts/{rid}"
                _remember_channel(LAST_CHANNEL.get("id"), LAST_CHANNEL.get("title", ""))
            elif target == "instagram":
                from .upload_instagram import upload
                rid = upload(Path(c["file"]), caption)
                link = ""
            else:
                raise ValueError("unknown target")
            j["uploads"][key] = {"state": "done", "id": rid, "link": link}
        except Exception as e:
            j["uploads"][key] = {"state": "error", "error": str(e)[:300]}
        _save(j)

    threading.Thread(target=work, daemon=True).start()
    return jsonify({"ok": True})


@app.get("/media/<jid>/<path:p>")
def media(jid, p):
    j = JOBS.get(jid) or abort(404)
    base = _job_dir(j).resolve()
    f = (base / p).resolve()
    if base not in f.parents or not f.exists():
        abort(404)
    return send_file(f, conditional=True)


# ------------------------------------------------------------------ settings
def _disk(path: Path) -> dict:
    p = path
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        u = shutil.disk_usage(p)
        return {"free_gb": round(u.free / 1e9, 1), "total_gb": round(u.total / 1e9, 1)}
    except Exception:
        return {"free_gb": None, "total_gb": None}


def _folder_size_gb(path: Path) -> float:
    try:
        return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9, 2)
    except Exception:
        return 0.0


def _check_folder(raw: str) -> Path:
    raw = str(raw).strip().strip('"')
    if not raw:
        raise ValueError("Choose a folder")
    new = Path(os.path.expandvars(os.path.expanduser(raw)))
    if not new.is_absolute():
        raise ValueError("Use a full path, like E:\\Clipper")
    try:
        new.mkdir(parents=True, exist_ok=True)
        test = new / ".clipper_write_test"
        test.write_text("ok")
        test.unlink()
    except Exception as e:
        raise ValueError(f"Can't save to that folder: {e}")
    return new.resolve()


def _use_folder(new: Path):
    old = SETTINGS["save_dir"]
    if old != str(new) and old not in SETTINGS["known_dirs"]:
        SETTINGS["known_dirs"].append(old)
    SETTINGS["save_dir"] = str(new)


@app.get("/api/settings")
def get_settings():
    d = save_dir()
    return jsonify({**SETTINGS, **_disk(d), "cache_gb": _folder_size_gb(d / "cache"),
                    "default_dir": DEFAULT_SETTINGS["save_dir"]})


@app.post("/api/settings")
def set_settings():
    body = request.get_json(force=True)
    if "save_dir" in body:
        try:
            _use_folder(_check_folder(body["save_dir"]))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
    if "ask_every_time" in body:
        SETTINGS["ask_every_time"] = bool(body["ask_every_time"])
    if "delete_source" in body:
        SETTINGS["delete_source"] = bool(body["delete_source"])
    SETTINGS["configured"] = True
    save_settings(SETTINGS)
    _load_all()
    return get_settings()


@app.post("/api/pick-folder")
def pick_folder():
    """Open the normal Windows/Mac folder picker on this computer."""
    if not PICK_LOCK.acquire(blocking=False):
        return jsonify({"error": "A folder window is already open (check your taskbar)"}), 409
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(initialdir=SETTINGS["save_dir"],
                                       title="Choose where Clipper saves videos and clips")
        root.destroy()
        return jsonify({"path": os.path.normpath(path) if path else ""})
    except Exception as e:
        return jsonify({"error": f"Folder picker not available ({e}). Type the path instead."}), 500
    finally:
        PICK_LOCK.release()


def _open_in_explorer(path: Path):
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # noqa
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


@app.post("/api/open-folder")
def open_folder():
    jid = (request.get_json(force=True) or {}).get("job")
    if jid:
        j = JOBS.get(jid) or abort(404)
        clips = list(_job_dir(j).glob("*/clips"))
        path = clips[0] if clips else _job_dir(j)
    else:
        path = save_dir()
    path.mkdir(parents=True, exist_ok=True)
    try:
        _open_in_explorer(path)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"ok": True, "path": str(path)})


@app.post("/api/clear-cache")
def clear_cache():
    shutil.rmtree(save_dir() / "cache", ignore_errors=True)
    return get_settings()


# ------------------------------------------------------------------ your channels (for the copyright check)
def _remember_channel(cid: str | None, title: str = ""):
    if not cid:
        return
    chans = SETTINGS.setdefault("my_channels", [])
    if not any(c["id"] == cid for c in chans):
        chans.append({"id": cid, "title": title or cid})
        save_settings(SETTINGS)


@app.get("/api/channels")
def list_channels():
    return jsonify(SETTINGS.get("my_channels", []))


@app.post("/api/channels")
def add_channel():
    raw = str(request.get_json(force=True).get("url", "")).strip()
    if not raw:
        return jsonify({"error": "Paste your channel link, e.g. youtube.com/@yourname"}), 400
    if raw.startswith("@"):
        raw = "https://www.youtube.com/" + raw
    if not raw.startswith("http"):
        raw = "https://" + raw
    if "youtube.com" not in raw and "youtu.be" not in raw:
        return jsonify({"error": "That doesn't look like a YouTube link"}), 400
    try:
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True,
                               "playlistend": 1, "skip_download": True}) as ydl:
            info = ydl.extract_info(raw, download=False)
        cid = info.get("channel_id") or (info.get("id") if str(info.get("id", "")).startswith("UC") else "")
        title = info.get("channel") or info.get("uploader") or info.get("title") or ""
        if not cid:
            return jsonify({"error": "Couldn't find a channel at that link"}), 400
    except Exception as e:
        return jsonify({"error": f"Couldn't read that channel: {str(e)[:200]}"}), 400
    _remember_channel(cid, title)
    return jsonify(SETTINGS["my_channels"])


@app.delete("/api/channels/<cid>")
def remove_channel(cid):
    SETTINGS["my_channels"] = [c for c in SETTINGS.get("my_channels", []) if c["id"] != cid]
    save_settings(SETTINGS)
    return jsonify(SETTINGS["my_channels"])


# ------------------------------------------------------------------ AI provider
ENV_FILE = ROOT / ".env"


def _write_env(updates: dict[str, str]):
    """Change/add KEY=VALUE lines in .env, keeping everything else as it is."""
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    done = set()
    for i, line in enumerate(lines):
        k = line.split("=", 1)[0].strip()
        if k in updates and not line.strip().startswith("#"):
            lines[i] = f"{k}={updates[k]}"
            done.add(k)
    lines += [f"{k}={v}" for k, v in updates.items() if k not in done]
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


@app.get("/api/ai")
def ai_info():
    key = llm.api_key()
    return jsonify({
        "provider": llm.provider(), "model": os.environ.get("AI_MODEL", ""),
        "default_model": llm.PROVIDERS[llm.provider()][2] if llm.provider() in llm.PROVIDERS else "",
        "key_saved": bool(key), "key_hint": (key[:4] + "…" + key[-4:]) if len(key) > 10 else "",
        "available": llm.available(), "name": llm.describe(),
        "providers": [{"id": k, "label": v[0], "default_model": v[2], "key_page": v[4],
                       "needs_key": k != "ollama"} for k, v in llm.PROVIDERS.items()],
    })


@app.post("/api/ai")
def ai_save():
    body = request.get_json(force=True)
    prov = str(body.get("provider", "")).strip().lower()
    if prov not in llm.PROVIDERS:
        return jsonify({"error": "Pick a provider"}), 400
    updates = {"AI_PROVIDER": prov, "AI_MODEL": str(body.get("model", "")).strip()}
    key = str(body.get("key", "")).strip()
    if key:
        updates["AI_API_KEY"] = key
    elif prov != llm.provider():
        updates["AI_API_KEY"] = ""          # switching provider: old key won't work there
    for k, v in updates.items():
        os.environ[k] = v
    llm._resolved_model.clear()
    _write_env(updates)
    return ai_info()


@app.post("/api/ai/test")
def ai_test():
    t = time.time()
    try:
        reply = llm.ask("Reply with just the word OK.", 20)
        return jsonify({"ok": True, "reply": reply.strip()[:50], "seconds": round(time.time() - t, 1),
                        "name": llm.describe()})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)[:400]})


def main():
    load_env()
    _load_all()
    port = int(os.environ.get("PORT", 8000))
    print(f"\n  Clipper is running ->  http://localhost:{port}\n")
    if not os.environ.get("CLIPPER_NO_BROWSER"):
        import webbrowser
        threading.Timer(1.2, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
