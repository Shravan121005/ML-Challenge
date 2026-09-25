"""String normalization and blocking-token generation.

Everything here is country-agnostic: the lookup tables below are generic
abbreviation / legal-form lists, and the country label is only ever used as an
opaque string (never filtered or one-hot encoded).
"""
import re
import unicodedata

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Lookup tables
# ---------------------------------------------------------------------------
# Legal forms / filler words that carry little identity. Removed to form the
# "core" name used by features; blocking relies on IDF to down-weight them.
LEGAL_WORDS = {
    "inc", "incorporated", "llc", "l", "ltd", "limited", "pvt", "private", "corp",
    "corporation", "co", "company", "pllc", "pc", "llp", "lp", "plc", "esq",
    "sa", "sarl", "sas", "sasu", "eurl", "sci", "snc", "gmbh", "ag", "bv",
    "the", "and", "of", "et", "de", "la", "le", "les", "des", "du",
    "mr", "mrs", "ms", "dr", "m", "s", "mme", "id",
}
# Markers of an alias; the alias itself stays in the name tokens.
ALIAS_RE = re.compile(r"\b(d/b/a|dba|doing business as|nee|formerly|aka|t/a|trading as)\b")

ADDR_ABBR = {
    "street": "st", "saint": "st", "str": "st", "avenue": "ave", "av": "ave",
    "road": "rd", "rod": "rd", "drive": "dr", "lane": "ln", "circle": "cir",
    "court": "ct", "boulevard": "blvd", "place": "pl", "highway": "hwy",
    "parkway": "pkwy", "terrace": "ter", "square": "sq", "trail": "trl",
    "mountain": "mtn", "point": "pt", "creek": "crk", "heights": "hts",
    "north": "n", "south": "s", "east": "e", "west": "w",
    "northeast": "ne", "northwest": "nw", "southeast": "se", "southwest": "sw",
    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th",
    "fifth": "5th", "sixth": "6th", "seventh": "7th", "eighth": "8th",
    "ninth": "9th", "tenth": "10th",
    "floor": "fl", "building": "bldg", "near": "nr", "opposite": "opp",
    "sector": "sec", "nagar": "ngr", "number": "no", "rue": "r",
    "boulevard": "blvd", "chemin": "ch", "allee": "all", "impasse": "imp",
}
# Unit markers & null placeholders dropped from addresses.
ADDR_DROP = {"unit", "apt", "apartment", "suite", "ste", "no", "null", "na",
             "n/a", "pmb", "hno", "h", "dor", "door", "flat", "plot"}

US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar",
    "california": "ca", "colorado": "co", "connecticut": "ct", "delaware": "de",
    "florida": "fl", "georgia": "ga", "hawaii": "hi", "idaho": "id",
    "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md",
    "massachusetts": "ma", "michigan": "mi", "minnesota": "mn",
    "mississippi": "ms", "missouri": "mo", "montana": "mt", "nebraska": "ne",
    "nevada": "nv", "new hampshire": "nh", "new jersey": "nj",
    "new mexico": "nm", "new york": "ny", "north carolina": "nc",
    "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or",
    "pennsylvania": "pa", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "tennessee": "tn", "texas": "tx", "utah": "ut",
    "vermont": "vt", "virginia": "va", "washington": "wa",
    "west virginia": "wv", "wisconsin": "wi", "wyoming": "wy",
    "district of columbia": "dc",
    "andhra pradesh": "ap", "arunachal pradesh": "ar", "assam": "as",
    "bihar": "br", "chhattisgarh": "cg", "goa": "ga", "gujarat": "gj",
    "haryana": "hr", "himachal pradesh": "hp", "jharkhand": "jh",
    "karnataka": "ka", "kerala": "kl", "madhya pradesh": "mp",
    "maharashtra": "mh", "manipur": "mn", "meghalaya": "ml", "mizoram": "mz",
    "nagaland": "nl", "odisha": "od", "orissa": "od", "punjab": "pb",
    "rajasthan": "rj", "sikkim": "sk", "tamil nadu": "tn", "telangana": "tg",
    "tripura": "tr", "uttar pradesh": "up", "uttarakhand": "uk",
    "west bengal": "wb", "delhi": "dl", "chandigarh": "ch",
    "jammu and kashmir": "jk", "puducherry": "py",
}
# Multi-word states must be replaced before tokenisation (longest first).
_STATE_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, US_STATES), key=len, reverse=True)) + r")\b")

# Leetspeak / OCR digit confusions inside alphabetic words ("B0yd", "5ummit").
_LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s",
                       "6": "g", "7": "t", "8": "b"})
_MIXED_RE = re.compile(r"\b(?=\w*[a-z])(?=\w*\d)\w+\b")
_ORDINAL_RE = re.compile(r"^\d+(st|nd|rd|th)$")
_DOMAIN_RE = re.compile(r"^\s*(?:www\.)?([a-z0-9\-]+)\.(?:com|in|net|org|co|fr|biz|io|us|info)\b")
_ID_RE = re.compile(r"\(?\bid:?\s*\d+\)?|\b\d{7,}\b")


# ---------------------------------------------------------------------------
# Vectorised normalisation (pandas / pyarrow string kernels)
# ---------------------------------------------------------------------------
def _fold(series: pd.Series) -> pd.Series:
    """Lowercase + strip accents. Non-Latin scripts are kept as-is."""
    s = series.fillna("").astype(str).str.normalize("NFKD")
    s = s.str.replace(r"\p{Mn}", "", regex=True)
    return s.str.lower()


def normalize_names(series: pd.Series) -> pd.Series:
    s = _fold(series)
    s = s.str.replace("&", " and ", regex=False)
    s = s.str.replace(_ID_RE.pattern, " ", regex=True)          # "(ID: 95627)", phone numbers
    s = s.str.replace(r"[^\w\s]", " ", regex=True)
    s = s.str.replace(r"_", " ", regex=False)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def normalize_addresses(series: pd.Series) -> pd.Series:
    s = _fold(series)
    s = s.str.replace(r"<null>|\bn/a\b", " ", regex=True)
    s = s.str.replace(r"[^\w\s]", " ", regex=True)
    s = s.str.replace(r"_", " ", regex=False)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


# ---------------------------------------------------------------------------
# Per-record token logic (run inside worker processes)
# ---------------------------------------------------------------------------
def fix_leet(name: str) -> str:
    """Map digits inside mixed alnum words to the letters they imitate."""
    return _MIXED_RE.sub(
        lambda m: m.group(0) if _ORDINAL_RE.match(m.group(0)) else m.group(0).translate(_LEET),
        name)


def name_core(name: str) -> str:
    """Normalised name without legal forms / alias markers / stop words."""
    name = ALIAS_RE.sub(" ", fix_leet(name))
    return " ".join(t for t in name.split() if t not in LEGAL_WORDS)


def domain_stem(raw_lower_name: str):
    m = _DOMAIN_RE.match(raw_lower_name)
    return m.group(1).replace("-", "") if m else ""


def addr_canon(addr: str) -> str:
    """Canonical address: states abbreviated, street words shortened,
    unit markers dropped, leading zeros stripped from numbers."""
    addr = _STATE_RE.sub(lambda m: US_STATES[m.group(0)], addr)
    out = []
    for t in addr.split():
        t = ADDR_ABBR.get(t, t)
        if t in ADDR_DROP:
            continue
        if t.isdigit():
            t = t.lstrip("0") or "0"
        out.append(t)
    return " ".join(out)


def house_numbers(addr_c: str):
    """Pure-digit tokens (and the digit prefix of '441c' style tokens)."""
    nums = []
    for t in addr_c.split():
        if t.isdigit():
            nums.append(t)
        elif t[:1].isdigit() and not _ORDINAL_RE.match(t):
            d = re.match(r"\d+", t).group(0).lstrip("0")
            if d:
                nums.append(d)
    return nums


def blocking_tokens(core: str, addr_c: str, dom: str):
    """Tokens used for blocking. Prefixes keep the channels apart in hash space.

    n:<word>        core-name words (order-free, so "The Amazon" ~ "Amazon")
    c:<concat>      core name without spaces (matches domain-style names)
    a:<word>        canonical address words
    b:<num>_<word>  house number + following word (strong street key)
    s:<sorted>      core-name words sorted & concatenated (order-free exact name)
    p:<w1>|<w2>     unordered pair of core-name words (rare even when both
                    words are common, e.g. "bright|clinic")
    d:<w1>_<w2>     adjacent alphabetic address words ("union_hills"); survives
                    house-number noise such as 8103 vs 9103
    """
    toks = set()
    words = core.split()
    for w in words:
        if len(w) >= 2:
            toks.add("n:" + w)
    if dom:
        toks.add("c:" + dom)
    elif words:
        toks.add("c:" + "".join(words))
    if len(words) > 1:
        toks.add("s:" + "".join(sorted(words)))
        uw = sorted({w for w in words[:6] if len(w) >= 2})
        for i in range(len(uw)):
            for j in range(i + 1, len(uw)):
                toks.add("p:" + uw[i] + "|" + uw[j])
    a = addr_c.split()
    for i, w in enumerate(a):
        if len(w) >= 2 or w.isdigit():
            toks.add("a:" + w)
        if i + 1 < len(a):
            nxt = a[i + 1]
            if w[:1].isdigit():
                if not nxt[:1].isdigit():
                    d = re.match(r"\d+", w).group(0).lstrip("0")
                    toks.add("b:" + d + "_" + nxt)
            elif w.isalpha() and nxt.isalpha() and len(w) >= 2 and len(nxt) >= 2:
                toks.add("d:" + w + "_" + nxt)
    return list(toks)


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Adds norm_name, core_name, addr_c, dom columns (vectorised where possible)."""
    raw_lower = _fold(df["business_name"])
    nn = normalize_names(df["business_name"])
    na = normalize_addresses(df["business_address"])
    out = pd.DataFrame({
        "entity_id": df["entity_id"].to_numpy(),
        "country": df["country"].fillna("").astype(str).str.strip().str.lower().to_numpy(),
        "norm_name": nn.to_numpy(dtype=object),
        "addr_raw": na.to_numpy(dtype=object),
    })
    out["core_name"] = [name_core(x) for x in out["norm_name"]]
    out["addr_c"] = [addr_canon(x) for x in out["addr_raw"]]
    out["dom"] = [domain_stem(x) for x in raw_lower.to_numpy(dtype=object)]
    return out.drop(columns=["addr_raw"])


if __name__ == "__main__":
    demo = pd.DataFrame({
        "entity_id": ["S1-1", "S2-1", "S3-1", "S2-2"],
        "business_name": ["General Printing Worldwide", "6eneral Printing Wórldwide (Co)",
                          "Isha Limited Private India) - 7473931487", "indriyaclub.com"],
        "business_address": ["1087 Cr 705, West Columbia, TX", "087 Cr 705, West Columbia, Texas",
                             "H.NO - 0083-231/A/11 S K NAGAR, YOUSUFGUDA", None],
        "country": ["US", "US", "India", "India"],
    })
    p = prepare_frame(demo)
    for r in p.itertuples():
        print(r.entity_id, "|", r.core_name, "|", r.addr_c, "|", r.dom)
        print("   ", sorted(blocking_tokens(r.core_name, r.addr_c, r.dom)))
