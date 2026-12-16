"""Reading a punctuated text: its words, the marks round each, and the style of the whole."""
import json
import re
from pathlib import Path

MARKS = " ,.:;?!"
# what a sefer's punctuation has: each 0 / 1, then how heavy it is (marks a word, 0 to 1)
STYLE = ["comma", "colon_inside", "semicolon", "question", "exclamation", "quotes", "dash", "weight"]
TRAIL = re.compile(r"""^(["“”„«]?)(.*?)(["“”»]?)([,.:;?!׃]*)(\)?)(["“”»]?)([,.:;?!׃]*)$""")


def lesson(s):
    s = re.sub(r"<i data-[^>]*></i>|<sup.*?</sup>|<i class=\"footnote\">.*?</i>", " ", s)
    s = re.sub("<[^>]+>", lambda m: " " if m[0].startswith("<br") else "", s)
    s = s.replace("־", "-").replace("״", '"').replace("׳", "'").replace("&nbsp;", " ").replace("''", '"')
    s = re.sub("[֑-׉‎‏]", "", s)
    s = re.sub(r"\s+([,.:;?!])", r"\1", s)
    w, y, q, d = [], [], [], []
    for t in s.split():
        if re.fullmatch("[-–—]+", t):
            if d:
                d[-1] = 1
            continue
        if t[-1] in "–—" and len(t) > 2:
            t, dash = t.rstrip("–—"), 1
        else:
            dash = 0
        m = TRAIL.match(t)
        a = (m[4] + m[7]).replace("׃", ":")
        b = m[2] + m[5]
        if not re.search("[א-ת0-9a-zA-Z]", b):
            if a and y and y[-1] == 0:
                y[-1] = MARKS.find(a[0])
            continue
        # (an abbreviation's own mark is inside the word: only a mark at its edge is a quotation)
        w.append(b), y.append(MARKS.find(a[0]) if a else 0), d.append(dash)
        q.append((1 if m[1] else 0) + (2 if m[3] or m[6] else 0))
    return w, y, q, d


def leaves(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, (list, dict)):
        for v in (x.values() if isinstance(x, dict) else x):
            yield from leaves(v)


def style_of(lessons):
    """The style of a sefer from its own passages (the last mark of a passage does not count)."""
    n = sum(len(l[0]) for l in lessons) or 1
    count = lambda k: 1000 * sum(v == k for l in lessons for v in l[1][:-1]) / n
    pairs = 1000 * min(sum(v & 1 for l in lessons for v in l[2]), sum(v >> 1 for l in lessons for v in l[2])) / n
    dash = 1000 * sum(sum(l[3]) for l in lessons) / n
    weight = sum(v > 0 for l in lessons for v in l[1][:-1]) / n
    return [int(count(1) > 15), int(count(3) > 1.5), int(count(4) > .7), int(count(5) > .7), int(count(6) > .25),
            int(pairs > 1), int(dash > .7), round(min(1.0, weight / .3), 2)]


def ends(lessons):
    """The mark most passages of the sefer end with."""
    last = [l[1][-1] for l in lessons]
    return MARKS[max(set(last), key=last.count)].strip() if last else ""


def passages(path):
    """(all passages of a text file, its style)."""
    ls = [lesson(s) for s in leaves(json.loads(Path(path).read_text(encoding="utf-8-sig"))["text"])]
    ls = [l for l in ls if len(l[0]) >= 12]
    return ls, style_of(ls)
