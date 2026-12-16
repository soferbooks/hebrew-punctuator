"""Add punctuation to a Hebrew text on your own computer (README.md).

    python punctuate.py in.json out.json --style sefer [--doubts doubts.txt]
    ... in.txt out.txt --like punctuated.json      (a passage a line)

The style is the sefer's to have, and a mark it does not have is never added:
    old      . and : alone
    sefer    , . and : (most sefarim)
    sefer?   the same and ?
    modern   , . : ; ? ! quotation marks and dashes
    --like   the marks, and how many of them, of a .json text ({"text": ...}) that is punctuated already
``--heavy`` 0 to 1: how many marks (a style's own: 0.5).  ``--end``: the mark every passage ends with (a colon in most
sefarim; --like takes the file's own).  A JSON file may be lists and dictionaries of any depth; every Hebrew string is a
passage (``--key text``: only what is under that key).  Nikud, tags and marks already there stay; only marks are added
(marks.py checks).  The places the model was not sure of go to ``--doubts`` - those are what a person reads."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import marks as M  # noqa: E402
import style as S  # noqa: E402

#            comma colon ; ? ! quotes dash weight
STYLES = {"old": [0, 1, 0, 0, 0, 0, 0, .35], "sefer": [1, 1, 0, 0, 0, 0, 0, .5], "sefer?": [1, 1, 0, 1, 0, 0, 0, .5],
          "modern": [1, 1, 1, 1, 1, 1, 1, .6]}
QUOTE = .65             # (how sure it must be of a quotation mark)
SIGN = {"!": "!", ",": ",", ".": ".", ":": ":", ";": ";", "?": "?", "O": ""}


def punctuate(passages: list[str], style: list, end: str = "", doubt: float = 0.7) -> tuple[list[str], list[tuple[int, str]]]:
    """Each passage with its marks, and [(passage number, a doubtful place)]."""
    import model
    net = model.load()
    read = [M.words(p) for p in passages]
    probs = model.probs(net, [[w.bare for w in r] for r in read], [style] * len(read))
    done, doubts = [], []
    for n, (text, found, scores) in enumerate(zip(passages, read, probs)):
        signs, unsure = [], {}
        for i, (word, p) in enumerate(zip(found, scores)):
            last = i == len(found) - 1
            if p is None:
                signs.append(M.Sign(end if last else ""))
                continue
            chance, (opens, closes, dash) = p
            best = int(chance.argmax())
            mark = SIGN[model.LAB[best]]
            if not last and not word.marked and float(chance[best]) < doubt:
                second = int(chance.topk(2).indices[1])
                unsure[i] = f"{mark or 'none'} {float(chance[best]):.2f} / {SIGN[model.LAB[second]] or 'none'} {float(chance[second]):.2f}"
            signs.append(M.Sign((end or mark) if last else mark, bool(style[5]) and opens > QUOTE, bool(style[5]) and closes > QUOTE,
                                bool(style[6]) and dash > .5))
        signs, lost = M.paired(signs)
        for i in lost:
            unsure[i] = unsure.get(i, "") + " a quotation opens or closes here?"
        bare = [w.bare for w in found]
        for i, why in sorted(unsure.items()):
            doubts.append((n, f"{' '.join(bare[max(0, i - 7):i])} **{bare[i]}{signs[i].mark or '_'}** {' '.join(bare[i + 1:i + 8])}   [{why}]"))
        done.append(M.add(text, signs))
    return done, doubts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source"), ap.add_argument("out")
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--style", choices=STYLES), how.add_argument("--like")
    ap.add_argument("--heavy", type=float), ap.add_argument("--end"), ap.add_argument("--doubts"), ap.add_argument("--key")
    ap.add_argument("--doubt", type=float, default=0.7, help="list what the model is less sure of than this")
    a = ap.parse_args()
    if a.like:
        lessons, style = S.passages(a.like)
        end = S.ends(lessons) if a.end is None else a.end
    else:
        style, end = list(STYLES[a.style]), a.end or ""
    if a.heavy is not None:
        style[7] = a.heavy
    print("style:", ", ".join(f"{k} {v}" for k, v in zip(S.STYLE, style)), "| ends with", end or "what fits")
    raw = Path(a.source).read_text(encoding="utf-8-sig")
    passages, where = [], []

    def walk(x, path=()):
        if isinstance(x, str):
            if len(re.findall("[א-ת]{2,}", M.NOT_LETTERS.sub("", x))) >= 3:
                passages.append(x), where.append(path)
        elif isinstance(x, (list, dict)):
            for k, v in (x.items() if isinstance(x, dict) else enumerate(x)):
                walk(v, path + (k,))

    is_json = a.source.lower().endswith(".json")
    data = json.loads(raw) if is_json else raw.split("\n")
    walk(data[a.key] if a.key else data, (a.key,) if a.key else ())
    done, doubts = punctuate(passages, style, end, a.doubt)
    for path, text in zip(where, done):
        x = data
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = text
    Path(a.out).write_text(json.dumps(data, ensure_ascii=False, indent=1) if is_json else "\n".join(data), encoding="utf-8")
    if a.doubts:
        Path(a.doubts).write_text("\n".join(f"{':'.join(str(k) for k in where[n])}  {d}" for n, d in doubts), encoding="utf-8")
    print(f"{len(passages)} passages, {sum(len(M.words(p)) for p in passages)} words, {len(doubts)} places to read again")


if __name__ == "__main__":
    main()
