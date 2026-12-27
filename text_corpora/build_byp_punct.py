# -*- coding: utf-8 -*-
"""
Rebuild the BYP (Ben-Yehuda Project) sentence corpus under the punctuation rules.

Old BYP (textGrabber/sentences_clean.txt, 720,996 lines) kept Hebrew letters only. The new
rules are the same as the LLM corpus (openai_batch_sentences_punct.py, sentences_llm3.txt):
Hebrew letters, digits and exactly the 12 marks the participant fonts can draw --
    ! ( ) , - . / : ; ?  ׳ ״
and nothing Latin.

What differs from the old extraction, and why:
  - Sentences keep their final mark. The old extractor split on . ! ? and threw them away.
  - Wrapped lines are joined within a paragraph before splitting. The Ben-Yehuda texts are
    hard-wrapped (92% of in-paragraph lines end mid-sentence), so the old newline split
    produced fragments cut at arbitrary wrap points, which with punctuation would end in
    stray commas and dashes.
  - A sentence with anything outside the rules (Latin, Cyrillic, %, =, [ ], ...) is
    REJECTED, not patched: deleting a character from literary text leaves a broken
    sentence that the recognizer would learn as-is.
  - Boilerplate is removed: the title line, the license footer at the end of every file
    (the only source of Latin text), footnote bodies (&nbsp;↩︎), section breaks (* * *).
  - Footnote reference numbers glued to a word (בַּיָּם1) reject the sentence -- they are
    not digits in the text. A single prefix letter + number (ב1903) is legitimate Hebrew.
  - Verse numbers of poetry translations (a bare multiple of 5 below 1000 ending the raw
    line, …ויען: 280) are removed before lines are joined.
  - Unmatched quotes are stripped. Dialogue quotes open in one sentence and close in a
    later one, so after splitting ~8% of lines carried a lone ״. A ״ between two letters is
    gershayim (תרנ״ה, צה״ל), not a quote, and is never counted or touched.
  - Max 12 words, the same cap as the LLM corpus (old BYP used 10).

Folds, identical to the LLM cleaner (FOLD imported from openai_batch_sentences_punct):
  " “ ” „ -> ״   ' ‘ ’ -> ׳   – — − -> -   plus here: maqaf ־ -> -, « » -> ״, … -> ...

Usage:
    python build_byp_punct.py \
        [--in $FILES/benyehuda_texts] \
        [--out sentences_byp_punct.txt] [--max-words 12] [--no-dedup]
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse
import collections
import glob
import os
import re

from openai_batch_sentences_punct import FOLD, PUNCT

HEB = "אבגדהוזחטיכךלמםנןסעפףצץקרשת"
ALLOWED_CHARS = set(HEB + "0123456789 " + PUNCT)

EXTRA_FOLD = {
    "־": "-",                     # maqaf
    "«": "״", "»": "״",
    "…": "...",
    "׃": ".",                     # sof pasuq
    "‐": "-", "‑": "-", "˗": "-", "⁻": "-",
}
DELETE = re.compile("[֑-ֽֿ-ׇ­‎‏​️]")  # niqqud, soft hyphen, bidi marks
WS = re.compile(r"\s+")
FOOTER = re.compile(r"את הטקסט\[ים\] לעיל הפיקו")
# a sentence ends at . ! ? (runs, e.g. ... or ?!), optionally followed by closing quotes/paren
SENT = re.compile(r"[^.!?]*[.!?]+[״׳)]*|[^.!?]+$")
SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?)])")
SPACE_AFTER_OPEN = re.compile(r"\(\s+")
GLUED_NUMBER = re.compile(r"[א-ת]{2,}\d|\d[א-ת]")     # footnote refs / OCR junk; ב1903 is fine
HAS_HEB = re.compile(r"[א-ת]")
VERSE_NUMBER = re.compile(r"(?<=[א-ת,;:!?.״)])\s+(\d{1,3})$")
GERSHAYIM = re.compile(r"(?<=[א-ת])״(?=[א-ת])")


def normalize(text):
    for a, b in FOLD.items():
        text = text.replace(a, b)
    for a, b in EXTRA_FOLD.items():
        text = text.replace(a, b)
    return DELETE.sub("", text)


def strip_verse_number(line):
    """Poetry translations number every 5th or 10th verse at the end of the line (…ויען: 280).
    Drop a bare trailing number that is a multiple of 5 below 1000 -- years (אפריל 2007)
    and numbers closing a sentence (לבוב, 4.) are kept."""
    m = VERSE_NUMBER.search(line)
    if m and int(m.group(1)) % 5 == 0 and int(m.group(1)) < 1000:
        return line[:m.start()].rstrip()
    return line


def paragraphs(text):
    m = FOOTER.search(text)
    if m:
        text = text[:m.start()]
    lines = text.split("\n")[1:]                  # line 1 is "<title> מאת <author>"
    para = []
    for line in lines + [""]:
        if line.strip():
            para.append(strip_verse_number(line.strip()))
        elif para:
            yield " ".join(para)
            para = []


def sentences(para):
    for m in SENT.finditer(para):
        s = WS.sub(" ", m.group()).strip()
        s = SPACE_BEFORE_PUNCT.sub(r"\1", s)
        s = SPACE_AFTER_OPEN.sub("(", s)
        s = strip_unmatched_quotes(s.lstrip(",;:)").strip())
        if s:
            yield s.strip()


def strip_unmatched_quotes(s):
    """Drop lone quote marks until they pair up: a leading one (possibly after a dialogue
    dash) when the quote was opened in an earlier sentence, otherwise the last one -- it
    either closes a quote opened earlier or opens one that closes after the split."""
    while True:
        quotes = [i for i, ch in enumerate(s) if ch == "״" and not GERSHAYIM.match(s, i)]
        if len(quotes) % 2 == 0:
            return s
        i = quotes[0] if re.fullmatch(r"[-\s(]*", s[:quotes[0]]) else quotes[-1]
        s = WS.sub(" ", s[:i] + s[i + 1:]).strip()
        s = SPACE_BEFORE_PUNCT.sub(r"\1", s)


def n_words(s):
    # every whitespace token, a standalone dash included -- the LLM corpus's definition
    # (openai_batch_sentences_punct.py: len(c.split()) <= MAX_WORDS)
    return len(s.split())


def main(args):
    files = sorted(glob.glob(os.path.join(args.infile, "*.txt")))
    stats = collections.Counter()
    seen = set()
    with open(args.out, "w", encoding="utf-8") as fout:
        for f in files:
            text = normalize(open(f, encoding="utf-8", errors="ignore").read())
            for para in paragraphs(text):
                if "&nbsp;" in para or "↩" in para:
                    stats["footnote paragraph"] += 1
                    continue
                for s in sentences(para):
                    stats["candidates"] += 1
                    if not HAS_HEB.search(s):
                        stats["no Hebrew (separators, numbers)"] += 1
                    elif any(ch not in ALLOWED_CHARS for ch in s):
                        stats["disallowed char (Latin, symbols, [ ])"] += 1
                    elif GLUED_NUMBER.search(s):
                        stats["glued footnote number"] += 1
                    elif not (1 <= n_words(s) <= args.max_words):
                        stats[f"> {args.max_words} words"] += 1
                    elif len(s) < 4:
                        stats["< 4 chars"] += 1
                    elif not args.no_dedup and s in seen:
                        stats["duplicate"] += 1
                    else:
                        seen.add(s)
                        fout.write(s + "\n")
                        stats["kept"] += 1

    print(f"files: {len(files):,}")
    for k in ["candidates", "kept"]:
        print(f"  {k:<40} {stats.pop(k, 0):>10,}")
    print("  dropped:")
    for k, v in stats.most_common():
        print(f"    {k:<38} {v:>10,}")
    print(f"output: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="infile",
                   default=(FILES + "/benyehuda_texts"))
    p.add_argument("--out", default=(FILES + "/sentences_byp_punct.txt"))
    p.add_argument("--max-words", type=int, default=12,
                   help="same cap as the LLM corpus (old BYP used 10)")
    p.add_argument("--no-dedup", action="store_true")
    main(p.parse_args())
