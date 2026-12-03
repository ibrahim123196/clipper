"""Copyright check for a YouTube video, from its public details.

What can be known for sure:
  * whether it's from one of YOUR channels          -> safe to post
  * whether the creator chose Creative Commons      -> reuse allowed with credit
What can only be hinted at:
  * the description invites clipping / says "free to use"
  * it contains copyrighted music (YouTube Music metadata, "Music:" credits...)
Everything else is under the Standard YouTube License: the creator owns it.

This is guidance to help users decide, not legal advice.
"""
from __future__ import annotations

import re

INVITE = re.compile(
    r"(feel free to|you (?:can|may)|you're allowed to|allowed to|free to)\s+(?:clip|use|re-?upload|repost|edit)"
    r"|clipping program|clipper program|clips? (?:are )?(?:welcome|allowed)|clippers? (?:welcome|wanted|program)"
    r"|(?:join|apply)[^.\n]{0,30}(?:clip|clipping)|creator program|whop\.com/[\w-]*clip"
    r"|copyright[- ]free (?:video|stream|content|footage)|free to use (?:this|my) (?:video|content|footage)",
    re.I)
MUSIC_LINE = re.compile(r"^\s*(?:music|song|track|bgm|soundtrack|♫|♪)\s*[:\-–]", re.I | re.M)


def _sentence(text: str, m: re.Match) -> str:
    a = max(text.rfind("\n", 0, m.start()), text.rfind(". ", 0, m.start()))
    b_candidates = [x for x in (text.find("\n", m.end()), text.find(". ", m.end())) if x != -1]
    b = min(b_candidates) if b_candidates else len(text)
    return text[a + 1:b].strip()[:200]


def analyze(info: dict, my_channel_ids: list[str] | None = None) -> dict:
    my_channel_ids = [c for c in (my_channel_ids or []) if c]
    lic = (info.get("license") or "").lower()
    desc = info.get("description") or ""
    owner = info.get("channel") or info.get("uploader") or "the creator"

    music_reasons = []
    if info.get("track") or info.get("artist"):
        music_reasons.append(f"YouTube lists the song \"{info.get('track') or ''}\" {('by ' + info['artist']) if info.get('artist') else ''}".strip())
    if "Music" in (info.get("categories") or []):
        music_reasons.append("the video is in YouTube's Music category")
    if MUSIC_LINE.search(desc):
        music_reasons.append("the description credits music")

    if info.get("channel_id") and info.get("channel_id") in my_channel_ids:
        out = {"status": "own", "risk": "low", "label": "Your own video",
               "detail": "This video is from your channel, so you can post clips of it."}
    elif "creative commons" in lic:
        out = {"status": "cc", "risk": "low", "label": "Creative Commons",
               "detail": f"{owner} allows reuse of this video. Credit them in your post (the link is added for you)."}
    else:
        m = INVITE.search(desc)
        if m:
            out = {"status": "invited", "risk": "medium", "label": "Creator may allow clipping",
                   "detail": f"{owner}'s description mentions clipping/reuse. Read their exact rules before "
                             "posting (some only pay or allow clips through their own program).",
                   "evidence": _sentence(desc, m)}
        else:
            out = {"status": "standard", "risk": "high", "label": "Copyrighted",
                   "detail": f"Owned by {owner} (Standard YouTube License). Only post clips if you have their "
                             "permission, otherwise your channel can get copyright strikes."}
    if music_reasons:
        out["music"] = True
        out["music_detail"] = ("May contain copyrighted music (" + "; ".join(music_reasons) + "). Music can be "
                               "claimed or muted by YouTube even when the video itself is allowed.")
        if out["risk"] == "low":
            out["risk"] = "medium"
    out["owner"] = owner
    out["channel_id"] = info.get("channel_id") or ""
    return out


def for_local_file() -> dict:
    return {"status": "local", "risk": "medium", "label": "Your file",
            "detail": "A file from your computer. Make sure you own it or have permission to post it."}
