"""Indic-script -> Latin transliteration for business names and addresses.

About 7% of train (9% of test) Source-2/3 records spell the business name in an
Indic script (Devanagari, Telugu, Kannada, Tamil, Gujarati, Bengali, Malayalam,
Oriya, Gurmukhi). Their Source-1 counterpart is in Latin script, and in the
labelled train pairs the word counts always agree, so a word dictionary can be
learned by positional alignment:   "એપેક્સ કન્સ્ટ્રક્શન્સ" <-> "apex constructions".

The dictionary is built ONLY from the provided training data (train S2/S3 names
aligned with their ground-truth S1 names). Words it does not know fall back to a
rule-based romanisation derived from Unicode character names - no external data.

Usage:  python src/translit.py        (writes models/indic_dict.json)
"""
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

import pandas as pd

from config import MODELS, data_path

INDIC_RE = re.compile(r"[ऀ-෿]")
DICT_PATH = os.path.join(MODELS, "indic_dict.json")
_SPLIT_RE = re.compile(r"[\s,.;:()\[\]/\\-]+")
_SPAN_RE = re.compile(r"[ऀ-෿]+(?:\s+[ऀ-෿]+)*")    # contiguous Indic words

# ---------------------------------------------------------------------------
# Rule-based fallback: romanise from Unicode character names
#   "DEVANAGARI LETTER KA" -> "ka", "... VOWEL SIGN AA" -> replaces inherent a,
#   "... SIGN VIRAMA" -> drops inherent a, "... SIGN ANUSVARA" -> "n"
# ---------------------------------------------------------------------------
_VOWEL_MAP = {"AA": "a", "I": "i", "II": "i", "U": "u", "UU": "u", "E": "e", "EE": "e", "AI": "ai",
              "O": "o", "OO": "o", "AU": "au", "VOCALIC R": "ri", "CANDRA E": "e", "CANDRA O": "o",
              "SHORT E": "e", "SHORT O": "o"}
_CHAR_CACHE = {}


def _char_kind(ch):
    if ch not in _CHAR_CACHE:
        name = unicodedata.name(ch, "")
        parts = name.split(" ", 1)
        rest = parts[1] if len(parts) > 1 else ""
        if rest.startswith("LETTER "):
            v = rest[7:].lower().replace(" ", "")
            is_vowel = v in ("a", "aa", "i", "ii", "u", "uu", "e", "ee", "ai", "o", "oo", "au")
            _CHAR_CACHE[ch] = ("vowel" if is_vowel else "cons", v if is_vowel else v.rstrip("a") or v)
        elif rest.startswith("VOWEL SIGN "):
            _CHAR_CACHE[ch] = ("sign", _VOWEL_MAP.get(rest[11:], rest[11:].lower()[:2]))
        elif "VIRAMA" in rest:
            _CHAR_CACHE[ch] = ("virama", "")
        elif "ANUSVARA" in rest or "CANDRABINDU" in rest:
            _CHAR_CACHE[ch] = ("nasal", "n")
        elif rest.startswith("DIGIT "):
            _CHAR_CACHE[ch] = ("digit", str(unicodedata.digit(ch, 0)))
        else:
            _CHAR_CACHE[ch] = ("other", "")
    return _CHAR_CACHE[ch]


def romanize_word(word):
    out = []
    pending_a = False                    # consonant waiting for its inherent vowel
    for ch in word:
        if not INDIC_RE.match(ch):
            if pending_a:
                out.append("a")
                pending_a = False
            out.append(ch)
            continue
        kind, val = _char_kind(ch)
        if kind == "cons":
            if pending_a:
                out.append("a")
            out.append(val)
            pending_a = True
        elif kind == "sign":
            out.append(val)
            pending_a = False
        elif kind == "virama":
            pending_a = False
        else:
            if pending_a:
                out.append("a")
                pending_a = False
            out.append(val)
    return "".join(out)            # word-final inherent 'a' dropped (common in Indian names)


# ---------------------------------------------------------------------------
# Dictionary learning (train only) and application
# ---------------------------------------------------------------------------
def _words(s):
    return [w for w in _SPLIT_RE.split(s.lower()) if w]


def build_dictionary(min_count=2, min_share=0.6):
    s1 = pd.read_csv(data_path("train", "source1"), sep="\t", dtype=str, keep_default_na=False, engine="pyarrow")
    s1_name = dict(zip(s1["entity_id"], s1["business_name"]))
    gt = pd.read_csv(data_path("train", "ground_truth"), sep="\t", dtype=str, keep_default_na=False)
    ex = gt.assign(c=gt["matched_entity_ids"].str.split(",")).explode("c")
    owner = dict(zip(ex["c"], ex["source1_entity_id"]))
    s1_addr = dict(zip(s1["entity_id"], s1["business_address"]))
    co = defaultdict(Counter)
    span_co = defaultdict(Counter)
    n_pairs = 0
    for src in ("source2", "source3"):
        r = pd.read_csv(data_path("train", src), sep="\t", dtype=str, keep_default_na=False, engine="pyarrow")
        ra = r[r["business_address"].str.contains(INDIC_RE.pattern, regex=True)]
        for eid, addr in zip(ra["entity_id"], ra["business_address"]):
            o = owner.get(eid)
            if o:                    # Indic span <-> last component of the S1 address (the state)
                state = s1_addr[o].split(",")[-1].strip().lower()
                for span in _SPAN_RE.findall(addr):
                    span_co[span.lower()][state] += 1
        r = r[r["business_name"].str.contains(INDIC_RE.pattern, regex=True)]
        for eid, name in zip(r["entity_id"], r["business_name"]):
            o = owner.get(eid)
            if not o:
                continue
            a, b = _words(name), _words(s1_name[o])
            if len(a) != len(b):
                continue
            n_pairs += 1
            for x, y in zip(a, b):
                if INDIC_RE.search(x):
                    co[x][y] += 1
    dic = {}
    for x, c in co.items():
        y, n = c.most_common(1)[0]
        if n >= min_count and n / sum(c.values()) >= min_share:
            dic[x] = y
    spans = {}
    for x, c in span_co.items():
        y, n = c.most_common(1)[0]
        if n >= min_count and n / sum(c.values()) >= min_share:
            spans[x] = y
    os.makedirs(MODELS, exist_ok=True)
    with open(DICT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"words": dic, "spans": spans}, fh, ensure_ascii=False, indent=0, sort_keys=True)
    print(f"[translit] {len(dic):,} name words from {n_pairs:,} aligned train pairs, "
          f"{len(spans):,} address spans -> {DICT_PATH}")
    return dic


_DICT = None


def _dictionary():
    global _DICT
    if _DICT is None:
        with open(DICT_PATH, encoding="utf-8") as fh:
            _DICT = json.load(fh)
    return _DICT


def transliterate(text):
    """Replace Indic-script text by its learned Latin form: whole learned spans
    first (state names in addresses), then word by word, else a romanisation."""
    if not text or not INDIC_RE.search(text):
        return text
    spans = _dictionary()["spans"]
    text = _SPAN_RE.sub(lambda m: spans.get(m.group(0).lower(), m.group(0)), text)
    if not INDIC_RE.search(text):
        return text
    d = _dictionary()["words"]
    out = []
    for tok in re.split(r"(\s+|[,.;:()\[\]/\\-])", text):
        if tok and INDIC_RE.search(tok):
            low = tok.lower()
            out.append(d.get(low) or romanize_word(low))
        else:
            out.append(tok)
    return "".join(out)


if __name__ == "__main__":
    build_dictionary()
