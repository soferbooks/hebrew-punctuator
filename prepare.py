"""Lessons for training, from a folder of punctuated Hebrew texts:

    python prepare.py <folder> [--per-book 15000] [--keep-out 8]

Every .json under the folder is one text: {"text": lists and dictionaries of any depth, "license": "..."} - the format
of Sefaria's export.  A text whose licence is non-commercial, copyrighted or unknown is left out, and so is one that is
hardly punctuated.  Writes data/train.jsonl, dev.jsonl and test.jsonl, a passage a line: "w" the words, "y" the mark
after each, "q" 1 a quotation opens before it / 2 closes after it / 3 both, "d" 1 a dash after it, "s" the style of its
text (style.py).  ``--keep-out``: whole texts kept out of the lessons, to test on."""
import argparse
import json
import random
import re
from pathlib import Path

from style import MARKS, STYLE, passages  # noqa: F401

OUT = Path(__file__).parent / "data"
FREE = re.compile(r"^(public domain|pd|cc0|cc[- ]by([- ]sa)?)([- ]?\d.*)?$", re.I)


def lessons(path, most):
    """The well punctuated passages of one text, up to ``most`` words; [] when its licence or punctuation will not do."""
    if not FREE.match(str(json.loads(Path(path).read_text(encoding="utf-8-sig")).get("license") or "").strip()):
        return []
    found, style = passages(path)
    words = sum(len(p[0]) for p in found)
    rate = lambda *marks: sum(v in marks for p in found for v in p[1][:-1]) / max(1, words)
    comma, stop = rate(1), rate(2, 3, 4)
    # (with commas; or the old way, periods and colons alone)
    if words < 3000 or not (.07 < comma < .22 and stop > .02 or comma < .012 and stop > .04):
        return []
    random.Random(Path(path).name).shuffle(found)
    out, n = [], 0
    for w, y, q, d in found:
        # (a passage with a long stretch of no mark is not really punctuated)
        gap = max((len(g) for g in "".join("x" if v else "o" for v in y).split("x")), default=0)
        if gap > (35 if style[0] else 60) or not any(y[:-1]):
            continue
        out.append({"w": w, "y": y, "q": q if style[5] else [0] * len(q), "d": d, "s": style, "set": Path(path).stem})
        n += len(w)
        if n >= most:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--per-book", type=int, default=15000, help="words taken from one text at most")
    ap.add_argument("--keep-out", type=int, default=8)
    a = ap.parse_args()
    books = [b for b in (lessons(f, a.per_book) for f in sorted(a.folder.rglob("*.json"))) if b]
    random.Random(7).shuffle(books)
    if len(books) <= a.keep_out:
        raise SystemExit(f"only {len(books)} well punctuated, free texts found: too few to teach from")
    out, rest = books[:a.keep_out], books[a.keep_out:]
    sets = {"train": [p for b in rest for p in b], "test": [p for b in out for p in b[:60]],
            "dev": [p for b in out for p in b[60:75]] or [p for b in out for p in b[:8]]}
    random.Random(2).shuffle(sets["train"])
    OUT.mkdir(exist_ok=True)
    for name, rows in sets.items():
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(name, len(rows), "passages", sum(len(r["w"]) for r in rows), "words")


if __name__ == "__main__":
    main()
