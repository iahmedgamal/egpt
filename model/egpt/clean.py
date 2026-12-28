"""Text normalisation and filtering for Egyptian Arabic tweets.

Each rule here was chosen from an actual measurement on the corpus, not from
taste. The numbers in the comments come from a 400k-tweet sample of
firebaseData.json (11.0M tweets total) and are reproduced by `python -m
egpt.inspect`.
"""

from __future__ import annotations

import re
import unicodedata

# --- character classes -----------------------------------------------------
ARABIC = r"\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"
ARABIC_RE = re.compile(f"[{ARABIC}]")

# Tashkeel (short-vowel diacritics) and the tatweel elongation character.
# Tweets use them inconsistently -- the same word appears with and without --
# so stripping them collapses spellings instead of splitting the model's
# attention across variants.
TASHKEEL_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED\u0640]")

URL_RE = re.compile(r"https?://\S+|www\.\S+|t\.co/\S+")          # 25.0% of tweets
MENTION_RE = re.compile(r"@\w+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
# Phone numbers. 0.1% of the corpus is advertising spam carrying live mobile
# numbers ("لطلب والحجز 01113612308"). They are personal data, this repo is
# public, and a language model learns nothing from a digit string -- so any run
# of 7+ digits goes. Short numbers survive: years, prices, "112 سنه".
LONG_DIGITS_RE = re.compile(r"\d{7,}")
# What is left of an Instagram/Twitter location tag once MENTION_RE has run:
# "@ قنا المنشيه" keeps a bare @ that belongs to no word.
BARE_AT_RE = re.compile(r"(?<!\w)@(?!\w)")
HASHTAG_RE = re.compile(r"#(\w+)")
# Collapse 4+ repeats of a character to 2: "ههههههههه" -> "هه". Laughter and
# stretched vowels otherwise invent hundreds of distinct "words".
REPEAT_RE = re.compile(r"(.)\1{3,}")
WS_RE = re.compile(r"\s+")
# Invisible characters. Measured on the full corpus: U+FE0F (variation
# selector-16, the "render the previous character as emoji" marker) appears
# 652,318 times, and the bidi isolates U+2066/U+2069 another 196,000. They are
# invisible, so a model that learns to emit them produces text that looks
# correct and is not. Also caught: zero-width joiners, invisible separators,
# Hangul fillers used as blank padding, and the Unicode tag block.
INVISIBLE_RE = re.compile(
    "["
    "\u00ad"                 # soft hyphen
    "\u061c"                 # Arabic letter mark
    "\u115f\u1160\u3164"     # Hangul fillers -- used as invisible padding
    "\u17b4\u17b5"           # Khmer inherent vowels
    "\u180e"                 # Mongolian vowel separator
    "\u200b-\u200f"          # zero-width space/joiner/non-joiner, LRM, RLM
    "\u202a-\u202e"          # bidi embedding/override
    "\u2060-\u2064"          # word joiner, invisible times/separator/plus
    "\u2066-\u2069"          # bidi isolates
    "\ufe00-\ufe0f"          # variation selectors
    "\ufeff"                 # BOM / zero-width no-break space
    "\U000e0000-\U000e007f"  # tag characters
    "]"
)

# Combining marks that survive the tashkeel strip: enclosing keycaps, stray
# Latin diacritics from mojibake, Arabic marks outside the tashkeel range.
# Anything in Mn/Me that is not wanted gets dropped by category below, so this
# is handled in normalise() rather than by a regex.

# Alef and other letters have several Unicode spellings that Egyptians use
# interchangeably. Folding them is standard Arabic NLP practice.
FOLD = str.maketrans({
    "\u0622": "\u0627", "\u0623": "\u0627", "\u0625": "\u0627", "\u0671": "\u0627",  # آأإٱ -> ا
    "\u0649": "\u064a",                                                             # ى -> ي
    "\u0629": "\u0647",                                                             # ة -> ه (how Masri is written)
    "\u0624": "\u0648", "\u0626": "\u064a",                                         # ؤئ
    "\u06a9": "\u0643",                                                             # ک -> ك
    "\u0660": "0", "\u0661": "1", "\u0662": "2", "\u0663": "3", "\u0664": "4",
    "\u0665": "5", "\u0666": "6", "\u0667": "7", "\u0668": "8", "\u0669": "9",
})


def normalise(text: str, *, keep_emoji: bool = True) -> str:
    """Clean one tweet. Returns "" if nothing usable survives."""
    text = unicodedata.normalize("NFKC", text)
    text = INVISIBLE_RE.sub("", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = BARE_AT_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)      # keep the word, drop the '#'
    text = TASHKEEL_RE.sub("", text)
    text = text.translate(FOLD)
    # After FOLD, so Arabic-Indic digits (٠١٢…) are caught too.
    text = LONG_DIGITS_RE.sub(" ", text)
    if not keep_emoji:
        text = "".join(c for c in text if unicodedata.category(c) != "So")
    # Drop remaining combining marks (Mn/Me) and format characters (Cf).
    # Tashkeel is already gone; what is left is mojibake diacritics, enclosing
    # keycaps and the like. Done by Unicode category rather than by listing
    # code points, so new noise does not need a new regex.
    text = "".join(c for c in text if unicodedata.category(c) not in ("Mn", "Me", "Cf", "Cs", "Co"))
    text = REPEAT_RE.sub(r"\1\1", text)
    text = WS_RE.sub(" ", text).strip()
    return text


def arabic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if ARABIC_RE.match(c)) / len(letters)


def is_usable(
    text: str,
    *,
    min_chars: int = 20,
    max_chars: int = 400,
    min_arabic_ratio: float = 0.8,
    min_words: int = 4,
) -> bool:
    """Decide whether a cleaned tweet joins the training corpus.

    Why these thresholds:
      * min_arabic_ratio 0.8 -- 38.8% of the corpus has more Latin letters than
        Arabic. v1 is Arabic-script only, so those go. 0.8 rather than 1.0
        keeps sentences with a stray English brand name in them.
      * min_chars 20 / min_words 4 -- 4.1% of tweets are nothing but mentions
        and links, and once stripped they are empty. Very short fragments also
        teach the model little beyond "tweets are short".
      * max_chars 400 -- longer than a tweet means it is probably a paste or a
        scraping artefact.
    """
    if not (min_chars <= len(text) <= max_chars):
        return False
    if len(text.split()) < min_words:
        return False
    if arabic_ratio(text) < min_arabic_ratio:
        return False
    return True
