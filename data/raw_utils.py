import re
import urllib.request

import pysbd

# clean=False: split only, don't let pysbd normalize the text (we control cleaning, whitespace only)
SEGMENTER = pysbd.Segmenter(language="en", clean=False)


# split text into sentences (shared segmenter for all raw-corpus readers)
def segment(text: str) -> list[str]:
    return SEGMENTER.segment(text)  # type: ignore


# collapse whitespace/newlines into a single space (only allowed text touch, case/apostrophe/punctuation untouched)
def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# True if the sentence has a word with 2+ alphabetic chars (drops abbreviation fragments like "r ." and punct-only)
def has_real_word(sentence: str) -> bool:
    return any(sum(c.isalpha() for c in w) >= 2 for w in sentence.split())


# download raw bytes from a URL (readers fetch their own source with this)
def fetch(url: str) -> bytes:
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url) as resp:
        data = resp.read()
    print(f"  {len(data) / 1024:.1f} KB")
    return data
