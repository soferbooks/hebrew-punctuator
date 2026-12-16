"""Putting punctuation marks into a Hebrew text without touching anything else in it.

Only marks are ever added: the letters, the nikud, the tags and the marks already there stay as they are (``add``
checks it, and raises if they do not).  No model here: plain Python, tested in the quick suite."""
from __future__ import annotations

import re
from typing import NamedTuple

TAG = r"<[^>]*>"
# (a word: everything up to a space that is not inside a tag; a line's or paragraph's end parts words as a space does)
BREAK = r"<(?:br|/?p|/?div)\b[^>]*>"
TOKEN = re.compile(rf"{BREAK}|(?:(?!{BREAK}){TAG}|[^\s<]|<(?![^>]*>))+")
NOT_LETTERS = re.compile("[֑-׉‎‏]")
STOPS = ",.:;?!׃"
QUOTE = "\"״“”„«»"
# (the start of a word: tags and brackets before it; its end: the marks there, and the tags and brackets that close)
START = re.compile(rf"^(?:{TAG}|[(\[])*")
END = re.compile(rf"((?:{TAG}|[\s{STOPS}{QUOTE})\]])*)$")


class Sign(NamedTuple):
    """What goes round a word."""
    mark: str = ""
    opens: bool = False
    closes: bool = False
    dash: bool = False


class Word(NamedTuple):
    start: int
    end: int
    bare: str       # (as the model reads it: no tags, nikud, or marks and quotation marks at its edges)
    marked: bool    # (has a stop of its own already)


def bare(token: str) -> str:
    word = NOT_LETTERS.sub("", re.sub(TAG, "", token)).replace("־", "-").replace("״", '"').replace("׳", "'")
    close = ")" if word.rstrip(STOPS + QUOTE).endswith(")") else ""
    word = word.strip(QUOTE) if not close else word.lstrip(QUOTE)
    return word.rstrip(STOPS + QUOTE + ")") + close if close else word.rstrip(STOPS + QUOTE)


def words(text: str) -> list[Word]:
    """Each word of a passage; a dash alone and the like left out."""
    out = []
    for m in TOKEN.finditer(text):
        if re.match(BREAK, m[0]):
            continue
        word = bare(m[0])
        if re.search("[א-ת0-9A-Za-z]", word):
            out.append(Word(m.start(), m.end(), word, bool(re.search(rf"[{STOPS}][){QUOTE}]*$", re.sub(TAG, "", m[0])))))
    return out


def paired(signs: list[Sign], longest: int = 60) -> tuple[list[Sign], list[int]]:
    """The quotations that open and close, and the words where one half had no other (taken off)."""
    out, lost, opened = list(signs), [], None
    for i, s in enumerate(signs):
        if opened is not None and i - opened > longest:
            lost.append(opened)
            out[opened] = out[opened]._replace(opens=False)
            opened = None
        if s.opens:
            if opened is not None:
                lost.append(i)
                out[i] = out[i]._replace(opens=False)
            else:
                opened = i
        if s.closes:
            if opened is None:
                lost.append(i)
                out[i] = out[i]._replace(closes=False)
            else:
                opened = None
    if opened is not None:
        lost.append(opened)
        out[opened] = out[opened]._replace(opens=False)
    return out, lost


def add(text: str, signs: list[Sign]) -> str:
    """*text* with each word's marks: a stop after a bracket that closes there and before a tag that does; a word with a
    stop of its own keeps it.  A quotation closes before the stop (״...״.), as Hebrew books print it."""
    found = words(text)
    if len(found) != len(signs):
        raise ValueError(f"{len(signs)} signs for {len(found)} words")
    quote = "״" if "״" in text else '"'
    out, at = [], 0
    for w, s in zip(found, signs):
        token = text[w.start:w.end]
        if s.opens and not set(token[:START.match(token).end() + 1]) & set(QUOTE):
            place = w.start + START.match(token).end()
            out.append(text[at:place] + quote)
            at = place
        new = (quote if s.closes else "") + (s.mark if not w.marked else "")
        tail = END.search(token)
        if s.closes and (set(re.sub(TAG, "", tail[1])) & set(QUOTE)):
            new = new.replace(quote, "")
        if new:
            place = w.start + tail.start() + max(tail[1].rfind(")"), tail[1].rfind("]")) + 1
            out.append(text[at:place] + new)
            at = place
        if s.dash and w is not found[-1] and not re.match(r"\s*[–—-]\s", text[w.end:]):
            out.append(text[at:w.end] + " –")
            at = w.end
    out.append(text[at:])
    done = "".join(out)
    i = 0
    for c in done:
        if i < len(text) and c == text[i]:
            i += 1
        elif c not in STOPS + QUOTE + " –":
            raise ValueError("more than punctuation changed")
    if i != len(text):
        raise ValueError("something of the text was lost")
    return done


def mend(text: str, old: str, new: str) -> str:
    """*text* with the marks of one place put right: *old* and *new* are its words with no nikud or tags, the same but
    for their marks.  The place must be in the text once."""
    letters = [i for i, c in enumerate(text) if not NOT_LETTERS.match(c)]
    inside = {i for m in re.finditer(TAG, text) for i in range(m.start(), m.end())}
    letters = [i for i in letters if i not in inside]
    plain = "".join(text[i] for i in letters)
    if plain.count(old) != 1:
        raise ValueError(f"{plain.count(old)} times in the text: {old}")
    at = plain.index(old)
    ends = letters[1:] + [len(text)]
    out, k = [], 0
    for c in new:
        if k < len(old) and c == old[k]:
            i = letters[at + k]
            out.append(text[i:ends[at + k]])
            k += 1
            continue
        while k < len(old) and old[k] in STOPS + QUOTE and c != old[k]:      # (a mark taken out; a tag after it stays)
            out.append(text[letters[at + k] + 1:ends[at + k]])
            k += 1
        if k < len(old) and c == old[k]:
            out.append(text[letters[at + k]:ends[at + k]])
            k += 1
        elif c in STOPS + QUOTE:
            # (before a tag that closes after the word, when there is one)
            tail = re.search(rf"(?:{TAG})+$", out[-1]) if out else None
            if tail and tail[0].startswith("</"):
                out[-1] = out[-1][:tail.start()] + c + tail[0]
            else:
                out.append(c)
        else:
            raise ValueError(f"more than marks differ: {old} / {new}")
    for j in range(k, len(old)):
        if old[j] not in STOPS + QUOTE:
            raise ValueError(f"more than marks differ: {old} / {new}")
        out.append(text[letters[at + j] + 1:ends[at + j]])
    return text[:letters[at]] + "".join(out) + text[ends[at + len(old) - 1]:]
