"""Titles from a clip channel's point of view: "Kai Cenat Can't Believe He Got Away With This",
not "I Can't Believe I Got Away With This" (that's how the streamer titles their own video)."""
from __future__ import annotations

import re

SUFFIXES = r"\b(gaming|games|live|tv|official|clips|shorts|vods?|streams?|highlights|channel|yt|hd|plays|music|vlogs?|extra|2|too)\b"


def creator_name(info: dict, override: str = "") -> str:
    """'Kai Cenat Gaming' -> 'Kai Cenat', '@IShowSpeed' -> 'IShowSpeed'."""
    if override.strip():
        return override.strip()
    raw = info.get("channel") or info.get("uploader") or ""
    name = re.sub(SUFFIXES, "", raw, flags=re.I)
    name = re.sub(r"[@|•\-–_]+", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name or raw.strip()


# order matters: longer forms first
_RULES = [
    (r"\bI am\b", "{N} is"), (r"\bI'm\b", "{N}'s"), (r"\bIm\b", "{N}'s"),
    (r"\bI've\b", "{N} has"), (r"\bI'll\b", "{N} will"), (r"\bI'd\b", "{N} would"),
    (r"\bI was\b", "{N} was"), (r"\bI\b", "{N}"),
    (r"\bmyself\b", "himself"), (r"\bmy\b", "his"), (r"\bMy\b", "{N}'s"),
    (r"\bme\b", "him"), (r"\bwe\b", "they"), (r"\bWe\b", "They"), (r"\bour\b", "their"), (r"\bus\b", "them"),
]


def third_person(title: str, name: str) -> str:
    """Rewrite a first-person title. The first 'I' becomes the creator's name, later ones 'he',
    so it reads naturally: 'I Thought I Was Safe' -> 'Kai Cenat Thought He Was Safe'."""
    if not title:
        return title
    name = name or "Bro"
    used_name = False
    out = title
    for pat, rep in _RULES:
        def sub(m, rep=rep):
            nonlocal used_name
            if "{N}" in rep:
                if used_name:
                    r = rep.replace("{N}'s", "his").replace("{N}", "he")
                    return r.capitalize() if m.group(0)[0].isupper() and m.start() == 0 else r
                used_name = True
                return rep.replace("{N}", name)
            return rep
        out = re.sub(pat, sub, out)
    # tidy: "Kai Cenat Thought he Was" -> keep title case for words after the name
    out = re.sub(r"\b(he|his|him)\b(?=\s+[A-Z])", lambda m: m.group(0).capitalize(), out) if title.istitle() else out
    return out[0].upper() + out[1:]


FIRST_PERSON = re.compile(r"\b(I|I'm|I've|I'll|I'd|me|my|myself)\b")


def needs_fix(title: str) -> bool:
    return bool(FIRST_PERSON.search(title or ""))
