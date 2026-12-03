"""Turn Hindi written in Devanagari (what the speech model outputs for Hindi) into
Hinglish written in English letters, the way people type it:  "भाई क्या कर रहा है" -> "bhai kya kar raha hai".

If an AI provider is set up, it does the conversion (most natural spelling,
and it writes English words like "फेरारी" back as "Ferrari"). Otherwise a built-in
rule-based converter is used.
"""
from __future__ import annotations

import json
import os
import re

DEVANAGARI = re.compile(r"[ऀ-ॿ]")

# Common words: exact Hinglish spellings (beats any rule)
COMMON = {
    "है": "hai", "हैं": "hain", "मैंने": "maine", "तूने": "tune", "उसने": "usne", "किसने": "kisne", "हे": "he", "नहीं": "nahi", "नही": "nahi", "क्या": "kya", "मैं": "main",
    "में": "mein", "हूं": "hoon", "हूँ": "hoon", "हो": "ho", "भाई": "bhai", "यार": "yaar", "अरे": "arre",
    "ये": "ye", "यह": "ye", "वो": "vo", "वह": "vo", "क्यों": "kyun", "क्यूं": "kyun", "कैसे": "kaise",
    "कौन": "kaun", "कहां": "kahan", "कहाँ": "kahan", "यहां": "yahan", "यहाँ": "yahan", "वहां": "wahan",
    "वहाँ": "wahan", "अब": "ab", "सब": "sab", "बहुत": "bahut", "तू": "tu", "तुम": "tum", "आप": "aap",
    "हम": "hum", "मेरा": "mera", "मेरी": "meri", "मेरे": "mere", "तेरा": "tera", "तेरी": "teri",
    "तेरे": "tere", "अपना": "apna", "अपनी": "apni", "चल": "chal", "चलो": "chalo", "देख": "dekh",
    "देखो": "dekho", "गया": "gaya", "गई": "gayi", "गयी": "gayi", "गए": "gaye", "था": "tha", "थी": "thi",
    "थे": "the", "कर": "kar", "करो": "karo", "करना": "karna", "अच्छा": "accha", "ठीक": "theek",
    "हाँ": "haan", "हां": "haan", "ना": "na", "मत": "mat", "पर": "par", "लेकिन": "lekin", "और": "aur",
    "तो": "toh", "भी": "bhi", "ही": "hi", "से": "se", "को": "ko", "का": "ka", "की": "ki", "के": "ke",
    "एक": "ek", "दो": "do", "तीन": "teen", "गाड़ी": "gaadi", "पैसे": "paise", "पैसा": "paisa",
    "ज़बरदस्त": "zabardast", "जबरदस्त": "zabardast", "पागल": "pagal", "बचाओ": "bachao", "भागो": "bhaago",
    "रुको": "ruko", "रुक": "ruk", "मार": "maar", "मारो": "maaro", "बस": "bas", "लो": "lo", "दे": "de",
    "ले": "le", "आजा": "aaja", "जा": "ja", "जाओ": "jao", "आओ": "aao", "रहा": "raha", "रही": "rahi",
    "रहे": "rahe", "सकता": "sakta", "सकते": "sakte", "वाला": "wala", "वाली": "wali", "वाले": "wale",
    "कुछ": "kuch", "कोई": "koi", "कभी": "kabhi", "फिर": "phir", "इसको": "isko", "उसको": "usko",
    "इसे": "ise", "उसे": "use", "इस": "is", "उस": "us", "मुझे": "mujhe", "तुझे": "tujhe", "हमें": "humein",
    "तुम्हें": "tumhe", "आज": "aaj", "कल": "kal", "अभी": "abhi", "सच": "sach", "मज़ा": "maza",
    "मजा": "maza", "ओ": "o", "ओह": "oh", "आह": "aah", "हाहा": "haha", "भगवान": "bhagwan",
    "ज़्यादा": "zyada", "ज्यादा": "zyada", "मतलब": "matlab", "चाहिए": "chahiye", "पता": "pata",
    "लगता": "lagta", "समझ": "samajh", "बोल": "bol", "बोलो": "bolo", "बात": "baat", "दोस्त": "dost",
    "पुलिस": "police", "कार": "car", "गेम": "game", "वीडियो": "video", "चैट": "chat", "लाइक": "like",
    "सब्सक्राइब": "subscribe", "ओके": "okay", "सॉरी": "sorry", "थैंक": "thank", "यू": "you",
    "ब्रो": "bro", "गाइज़": "guys", "गाइस": "guys", "फेरारी": "Ferrari", "मिशन": "mission",
}

VOWELS = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e", "ऐ": "ai",
          "ओ": "o", "औ": "au", "ऑ": "o"}
MATRAS = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o",
          "ौ": "au", "ॉ": "o", "ॅ": "e"}
CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
        "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
        "ध": "dh", "न": "n", "प": "p", "फ": "f", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
        "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
        "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f", "य़": "y"}
NUKTA_FORM = {"क": "क़", "ख": "ख़", "ग": "ग़", "ज": "ज़", "ड": "ड़", "ढ": "ढ़", "फ": "फ़", "य": "य़"}
VIRAMA, NUKTA, ANUSVARA, CHANDRA, VISARGA = "्", "़", "ं", "ँ", "ः"


def _syllables(word: str):
    """Split into [cons, vowel, nasal] units. vowel=None means inherent 'a', '' means virama."""
    out, i = [], 0
    while i < len(word):
        ch = word[i]
        if ch in CONS or ch in NUKTA_FORM:
            if i + 1 < len(word) and word[i + 1] == NUKTA:
                ch = NUKTA_FORM.get(ch, ch)
                i += 1
            unit = [CONS.get(ch, ""), None, ""]
            i += 1
            if i < len(word) and word[i] == VIRAMA:
                unit[1] = ""
                i += 1
            elif i < len(word) and word[i] in MATRAS:
                unit[1] = MATRAS[word[i]]
                i += 1
            out.append(unit)
        elif ch in VOWELS:
            out.append(["", VOWELS[ch], ""])
            i += 1
        elif ch in (ANUSVARA, CHANDRA):
            if out:
                out[-1][2] = "n"
            i += 1
        else:
            i += 1   # visarga, punctuation, etc.
    return out


def _rule_based(word: str) -> str:
    syl = _syllables(word)
    if not syl:
        return word
    # schwa deletion (right to left): drop the inherent 'a' at the end of the word,
    # and in the middle when the next syllable keeps a full vowel
    keep = [s[1] is not None or True for s in syl]
    vowel = [s[1] for s in syl]
    n = len(syl)
    if n > 1 and vowel[-1] is None and not syl[-1][2]:
        vowel[-1] = ""
    next_has_vowel = False
    for i in range(n - 1, -1, -1):
        if vowel[i] is None:
            if i > 0 and next_has_vowel and not syl[i][2] and vowel[i - 1] not in ("",):
                vowel[i] = ""
            else:
                vowel[i] = "a"
        next_has_vowel = vowel[i] != "" and i > 0
    out = "".join(c + v + nas for (c, _, nas), v in zip(syl, vowel))
    out = re.sub(r"ee$", "i", out)
    out = re.sub(r"ie$", "iye", out)        # "dekhie" -> "dekhiye"          # "gaadee" -> "gaadi"
    out = re.sub(r"(?<=[^aeiou])aa(?=[^aeiou])", "a", out) if len(out) > 5 else out
    return out


def _ai_map(words: list[str]) -> dict[str, str]:
    from . import llm
    prompt = ("Convert each Hindi (Devanagari) word to how Indian YouTubers type it in Hinglish "
              "(English letters, casual spelling, e.g. नहीं->nahi, क्या->kya, भाई->bhai). If a word is "
              "actually an English word written in Devanagari (e.g. फेरारी, गेम, पुलिस), write the English "
              "word (Ferrari, game, police). Reply ONLY with a JSON object mapping each input word to its "
              "output.\n\n" + json.dumps(words, ensure_ascii=False))
    return llm.extract_json(llm.ask(prompt, 4000), "object")


def to_hinglish_words(words: list[str]) -> dict[str, str]:
    """Map every Devanagari word in `words` to Hinglish."""
    uniq = sorted({re.sub(r"[^ऀ-ॿ]", "", w) for w in words if DEVANAGARI.search(w)} - {""})
    mapping: dict[str, str] = {}
    from . import llm
    if llm.available() and uniq:
        try:
            for i in range(0, len(uniq), 300):
                mapping.update(_ai_map(uniq[i:i + 300]))
            print(f"[captions] {llm.describe()} converted {len(mapping)} Hindi words to Hinglish")
        except Exception as e:
            print(f"[captions] AI Hinglish conversion failed ({e}); using built-in converter")
    for w in uniq:
        if w not in mapping:
            mapping[w] = COMMON.get(w) or _rule_based(w)
    return mapping


def convert_text(text: str, mapping: dict[str, str]) -> str:
    def rep(m):
        w = m.group(0)
        return mapping.get(w) or COMMON.get(w) or _rule_based(w)
    out = re.sub(r"[ऀ-ॿ]+", rep, text)
    return out.replace("।", ".").replace("॥", ".")


def segments_to_hinglish(segments: list[dict]) -> list[dict]:
    words = [w["word"] for s in segments for w in s.get("words", [])] + [s["text"] for s in segments]
    tokens = [t for x in words for t in re.findall(r"[ऀ-ॿ]+", x)]
    if not tokens:
        return segments
    mapping = to_hinglish_words(tokens)
    for s in segments:
        s["text"] = convert_text(s["text"], mapping)
        for w in s.get("words", []):
            w["word"] = convert_text(w["word"], mapping)
    return segments
