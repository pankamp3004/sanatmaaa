"""
Parse user queries to extract structured intent:
  - whether the query is casual chit-chat (skip retrieval)
  - which scripture namespace to search (future: multi-scripture routing)
  - chapter / verse numbers for Pinecone metadata filtering
  - language detection (Hindi vs English)
  - whether the user is asking for the original Sanskrit text
"""

import re
from dataclasses import dataclass, field
from typing import Optional

# ── Chit-chat / greeting detection ───────────────────────────────────────
# Matches messages that need no scripture retrieval — greetings, identity
# questions, and simple acknowledgements.  Everything else goes through RAG.
_CHITCHAT_RE = re.compile(
    r"^("
    r"hi+|hello+|hey+|hy|hii+|helo|namaste|namaskar|howdy"
    r"|good\s+(morning|afternoon|evening|night|day)"
    r"|how\s+are\s+you|how\s+r\s+u|how\s+do\s+you\s+do"
    r"|what\s*'?s\s+up|sup|yo"
    r"|who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do"
    r"|tell\s+me\s+about\s+your(self)?"
    r"|ok(ay)?|k|oke|sure|got\s+it"
    r"|thanks?(\s+you)?|thank\s+you|dhanyavaad|shukriya"
    r"|great|nice|cool|awesome|wow|wonderful|good"
    r"|bye|goodbye|see\s+you|take\s+care"
    r")\W*$",
    re.IGNORECASE,
)


_VOWELS = set("aeiouAEIOUअआइईउऊएऐओऔ")


def _is_gibberish(text: str) -> bool:
    """
    Detect meaningless single-token input without hardcoded word lists.

    Three independent signals — any one is sufficient:

    Signal A — no vowels at all:
        Catches pure consonant clusters ("qwrt", "zxcvb", "hjkl").

    Signal B — single stranded vowel at the word boundary only:
        Exactly one vowel AND it sits at position 0 or the last position.
        Catches "asdfh" ('a' only at start) while sparing "stress" ('e' is
        at position 3, embedded).  Real words with a single vowel almost
        always have it in the middle (e.g. "stress", "strength", "duty").

    Signal C — repetitive / low character diversity:
        More than 2 alpha chars AND fewer than 50 % are distinct.
        Catches "fadfafafa" (3 unique / 9 = 33 %), "ababab" (2/6 = 33 %),
        "aaaaaa" (1/6 = 17 %).
        Spares real words: "dharma" (83 %), "success" (57 %), "banana" (50 %).

    Guards that keep real queries safe:
    • Multi-word input (any space) → always goes to RAG.
    • Token longer than 12 characters → skip (not typical keyboard-mashing).
    """
    stripped = text.strip()
    if " " in stripped:
        return False
    if len(stripped) > 12:
        return False
    alpha = [c for c in stripped if c.isalpha()]
    if not alpha:
        return False

    n = len(alpha)
    vowel_indices = [i for i, c in enumerate(alpha) if c in _VOWELS]

    # Signal A: zero vowels
    if len(vowel_indices) == 0:
        return True

    # Signal B: lone boundary vowel — real words embed their vowel(s) inside
    if len(vowel_indices) == 1 and vowel_indices[0] in (0, n - 1):
        return True

    # Signal C: repetitive low-diversity pattern
    if n > 2 and (len(set(alpha)) / n) < 0.50:
        return True

    return False


def is_chitchat(query: str) -> bool:
    """
    Return True if the query needs no scripture retrieval.

    Covers:
    - Greetings, acknowledgements, identity questions (regex match).
    - Gibberish / keyboard-mashing (single short token with almost no vowels).
    """
    q = query.strip()
    return bool(_CHITCHAT_RE.match(q)) or _is_gibberish(q)


# ── Namespace routing (future: detect scripture from query keywords) ───────
# Currently only one namespace is populated (bhagavad-gita).  When additional
# scriptures are ingested, extend this mapping and the keyword list below.
_SCRIPTURE_NAMESPACE_MAP: dict[str, str] = {
    # keyword → pinecone namespace
    "upanishad": "upanishads",
    "mundaka": "upanishads",
    "chandogya": "upanishads",
    "kena": "upanishads",
    "isha": "upanishads",
    "veda": "vedas",
    "rigveda": "vedas",
    "samaveda": "vedas",
    "yajurveda": "vedas",
}

_DEFAULT_NAMESPACE_SENTINEL = "bhagavad-gita"


def detect_namespace(query: str, default: str = _DEFAULT_NAMESPACE_SENTINEL) -> str:
    """
    Detect which Pinecone namespace to search based on query keywords.

    Currently all data lives in 'bhagavad-gita'; the mapping above is a stub
    that will route correctly once other scriptures are ingested.
    """
    q = query.lower()
    for keyword, namespace in _SCRIPTURE_NAMESPACE_MAP.items():
        if keyword in q:
            return namespace
    return default


# ── Devanagari Unicode range ──────────────────────────────────────────────
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# ── Patterns for chapter/verse extraction ─────────────────────────────────

_PATTERNS = [
    # "BG 2.47", "BG 2:47", "BG-2-47", "bg2.47"
    re.compile(
        r"(?:bg|BG|Bg)[- .]?(\d{1,2})[.:/-](\d{1,3})", re.IGNORECASE
    ),
    # "chapter 2 verse 47", "chapter 2, verse 47", "ch 2 v 47"
    re.compile(
        r"(?:chapter|ch\.?)\s*(\d{1,2})\s*[,;]?\s*(?:verse|shloka|sloka|v\.?|श्लोक|श्लोक)\s*(\d{1,3})",
        re.IGNORECASE,
    ),
    # "verse 47 chapter 2" (reversed order)
    re.compile(
        r"(?:verse|shloka|sloka|v\.?|श्लोक)\s*(\d{1,3})\s*[,;]?\s*(?:chapter|ch\.?|अध्याय)\s*(\d{1,2})",
        re.IGNORECASE,
    ),
    # Hindi: "अध्याय 2 श्लोक 47"
    re.compile(
        r"अध्याय\s*(\d{1,2})\s*[,;]?\s*(?:श्लोक|verse|shloka)\s*(\d{1,3})",
    ),
    # "chapter 18 verse 6" already covered above; standalone chapter: "chapter 2"
]

_CHAPTER_ONLY_PATTERNS = [
    re.compile(r"(?:chapter|ch\.?)\s*(\d{1,2})\b", re.IGNORECASE),
    re.compile(r"अध्याय\s*(\d{1,2})\b"),
]

# Keywords that indicate the user wants the Sanskrit original
_SANSKRIT_KEYWORDS = [
    "sanskrit", "संस्कृत", "original verse", "mool shlok",
    "मूल श्लोक", "devanagari", "देवनागरी", "shloka in sanskrit",
    "original shloka", "exact verse", "exact shlok",
]


@dataclass
class ParsedQuery:
    raw_query: str
    chapter: Optional[int] = None
    verse: Optional[int] = None
    language: str = "en"  # "hi" | "en"
    want_sanskrit: bool = False
    clean_query: str = field(default="", init=False)

    def __post_init__(self):
        self.clean_query = self.raw_query


def parse_query(query: str) -> ParsedQuery:
    result = ParsedQuery(raw_query=query)

    # ── Language detection ────────────────────────────────────────────────
    devanagari_chars = len(_DEVANAGARI_RE.findall(query))
    ascii_alpha = sum(1 for c in query if c.isascii() and c.isalpha())
    if devanagari_chars > ascii_alpha:
        result.language = "hi"

    # ── Sanskrit demand ───────────────────────────────────────────────────
    query_lower = query.lower()
    if any(kw in query_lower or kw in query for kw in _SANSKRIT_KEYWORDS):
        result.want_sanskrit = True

    # ── Chapter + verse extraction ────────────────────────────────────────
    for pattern in _PATTERNS:
        m = pattern.search(query)
        if m:
            groups = m.groups()
            # Reversed pattern: verse capture group comes before chapter in the regex text.
            # Only compare indices when BOTH literals exist (Hindi patterns use अध्याय, not "chapter").
            pat = pattern.pattern
            reversed_order = (
                "verse" in pat
                and "chapter" in pat
                and pat.index("verse") < pat.index("chapter")
            )
            if reversed_order:
                result.verse = int(groups[0])
                result.chapter = int(groups[1])
            else:
                result.chapter = int(groups[0])
                result.verse = int(groups[1])
            break

    # ── Chapter-only fallback ─────────────────────────────────────────────
    if result.chapter is None:
        for pattern in _CHAPTER_ONLY_PATTERNS:
            m = pattern.search(query)
            if m:
                result.chapter = int(m.group(1))
                break

    return result
