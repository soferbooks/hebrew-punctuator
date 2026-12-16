"""The punctuator: BEREL 3.0 (Dicta's model of rabbinic Hebrew, Apache 2.0) as Joshua2/talmud-punctuator-D-sefaria-quotes
taught it the Gemara's punctuation (MIT), taught further on about 900 sefarim and articles (train.py), each with its own style."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoTokenizer, BertConfig, BertModel

D = Path(__file__).resolve().parent
MODEL = D / "model"                   # (downloaded the first time: fetch)
WEIGHTS = MODEL / "punctuator-1.1.safetensors"
RELEASE = "https://github.com/soferbooks/hebrew-punctuator/releases/download/v1.1/"
FILES = {"punctuator-1.1.safetensors": "9904116460242732cc1775635f1b9f972cd4355a5006668a28c46e9861953048", "config.json": "7beedcbed84e15a82f8b7baa3d9a2790489ef69c4cadf67bdde0d3acf7317c2a", "tokenizer.json": "5db459259c6061f2dffb3663d6046bea5145411585453b6ea384e0d748ac8be3", "tokenizer_config.json": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAB = ["!", ",", ".", ":", ";", "?", "O"]
O = 6
OURS = {0: O, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 0}       # (prepare.py's " ,.:;?!")
NSTYLE = 8
# which of a style's yes / no each mark hangs on
NEEDS = {1: 0, 3: 1, 4: 2, 5: 3, 0: 4}


def fetch():
    """Download the model (about 370 MB) the first time, each file checked against its fingerprint."""
    MODEL.mkdir(exist_ok=True)
    for name, sha in FILES.items():
        to = MODEL / name
        if to.exists():
            continue
        print(f"downloading {name} ...", flush=True)
        part = to.with_suffix(to.suffix + ".part")
        digest = hashlib.sha256()
        with urlopen(RELEASE + name) as web, open(part, "wb") as f:
            while block := web.read(1 << 20):
                f.write(block)
                digest.update(block)
        if digest.hexdigest() != sha:
            part.unlink()
            raise RuntimeError(f"{name} did not download whole: try again")
        part.replace(to)


class Punct(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel(BertConfig.from_pretrained(MODEL))
        self.drop = nn.Dropout(.1)
        self.classifier = nn.Linear(768, 7)
        self.open_quote_classifier = nn.Linear(768, 1)
        self.close_quote_classifier = nn.Linear(768, 1)
        self.dash = nn.Linear(768, 1)
        self.style = nn.Linear(NSTYLE, 768)
        nn.init.normal_(self.style.weight, std=.01), nn.init.zeros_(self.style.bias)

    def forward(self, ids, mask, style):
        e = self.bert.embeddings.word_embeddings(ids) + self.style(style * 2 - 1)[:, None]
        h = self.drop(self.bert(inputs_embeds=e, attention_mask=mask).last_hidden_state)
        return self.classifier(h), torch.cat([self.open_quote_classifier(h), self.close_quote_classifier(h), self.dash(h)], -1)


def load(path=WEIGHTS):
    m = Punct()
    path = Path(path)
    weights = load_file(path) if path.suffix == ".safetensors" else torch.load(path, weights_only=True, map_location="cpu")
    # (a checkpoint without the style and dash parts may be the start of training)
    m.load_state_dict(weights, strict=path == WEIGHTS)
    return m.to(DEVICE)


fetch()
tok = AutoTokenizer.from_pretrained(MODEL)


def enc(words):
    """(the pieces, the first piece of each word, the last piece of each)."""
    e = tok(words, is_split_into_words=True, add_special_tokens=False)
    first, last = {}, {}
    for i, w in enumerate(e.word_ids()):
        first.setdefault(w, i)
        last[w] = i
    return e["input_ids"], [first.get(i) for i in range(len(words))], [last.get(i) for i in range(len(words))]


def windows(words, size=200, over=40):
    """A passage in pieces short enough for the model, overlapping: [(first word, words)]."""
    out, i = [], 0
    while True:
        out.append((i, words[i:i + size]))
        if i + size >= len(words):
            return out
        i += size - over


@torch.no_grad()
def probs(m, passages, styles, bs=16):
    """For each word of each passage (the chance of each of LAB, [opens a quotation, closes one, dash after])."""
    m.eval()
    items = [(p, a, *enc(ws)) for p, w in enumerate(passages) if w for a, ws in windows(w)]
    items.sort(key=lambda x: len(x[2]))
    res = [[None] * len(w) for w in passages]
    for b in range(0, len(items), bs):
        B = items[b:b + bs]
        n = min(510, max(len(x[2]) for x in B))
        ids = torch.zeros(len(B), n + 2, dtype=torch.long)
        mk = torch.zeros_like(ids)
        for r, x in enumerate(B):
            t = [tok.cls_token_id] + x[2][:n] + [tok.sep_token_id]
            ids[r, :len(t)] = torch.tensor(t)
            mk[r, :len(t)] = 1
        st = torch.tensor([styles[x[0]] for x in B], dtype=torch.float)
        with torch.autocast(DEVICE):
            lg, ex = m(ids.to(DEVICE), mk.to(DEVICE), st.to(DEVICE))
        lg, ex = lg.float().cpu(), ex.float().sigmoid().cpu()
        for r, (p, a, _, first, last) in enumerate(B):
            off = [k for k, need in NEEDS.items() if not styles[p][need]]
            for i, (f, q) in enumerate(zip(first, last)):
                # (where two pieces overlap, the later one's once it has 20 words before it)
                if q is not None and q < n and (res[p][a + i] is None or i >= 20):
                    row = lg[r, q + 1].clone()
                    row[off] = -1e4
                    res[p][a + i] = (row.softmax(-1), [float(ex[r, f + 1, 0]), float(ex[r, q + 1, 1]), float(ex[r, q + 1, 2])])
    return res


def score(m, rows):
    pr = probs(m, [r["w"] for r in rows], [r["s"] for r in rows])
    tp = fp = fn = ex = 0
    qq = {k: [0, 0, 0] for k in ("open", "close", "dash")}
    per = {}
    for r, ps in zip(rows, pr):
        for i, (y, p) in enumerate(zip(r["y"], ps)):
            if p is None:
                continue
            for k, (name, g) in enumerate((("open", r["q"][i] & 1), ("close", r["q"][i] >> 1), ("dash", r["d"][i]))):
                h = p[1][k] > .5
                qq[name][0] += bool(g) and h
                qq[name][1] += h
                qq[name][2] += bool(g)
            if i == len(ps) - 1:
                continue
            g, q = OURS[y], int(p[0].argmax())
            tp += g != O and q != O
            fp += g == O and q != O
            fn += g != O and q == O
            ex += g != O and g == q
            c = per.setdefault(LAB[g], {})
            c[LAB[q]] = c.get(LAB[q], 0) + 1
    P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"place_right": round(P, 3), "found": round(R, 3), "f1": round(2 * P * R / max(1e-9, P + R), 3),
            "same_mark": round(ex / max(1, tp), 3), "quotes": qq, "table": per}


def rows(n):
    return [json.loads(l) for l in open(D / "data" / f"{n}.jsonl", encoding="utf-8")]
