"""Teach the punctuator more texts (after prepare.py): python train.py 1.5
(the number: how many times over the lessons) from the model there is.
Writes model/trained.pt; `python train.py --use` puts it in place of the model.  Needs an NVIDIA graphics card (8 GB)."""
import random
import sys
import time

from model import MODEL, OURS, WEIGHTS, enc, load, rows, score, tok, torch
from safetensors.torch import save_file
from torch import nn

random.seed(0)
torch.manual_seed(0)
NEW = MODEL / "trained.pt"
if "--use" in sys.argv:
    save_file({k: v.contiguous() for k, v in torch.load(NEW, weights_only=True).items()}, WEIGHTS)
    sys.exit("the new model is in use")
m = load().float()
dev = rows("dev")
BS = 16
ex = []
for r in rows("train"):
    for a in range(0, len(r["w"]), 180):
        ws = r["w"][a:a + 180]
        if len(ws) < 8:
            continue
        ids, first, last = enc(ws)
        lab, two = [-100] * len(ids), [[-1, -1, -1] for _ in ids]
        final = a + 180 >= len(r["w"])
        for i, (f, q) in enumerate(zip(first, last)):
            if q is None:
                continue
            if not (final and i == len(ws) - 1):
                lab[q] = OURS[r["y"][a + i]]
            two[f][0] = r["q"][a + i] & 1
            two[q][1] = r["q"][a + i] >> 1
            two[q][2] = r["d"][a + i]
        ex.append((ids[:350], lab[:350], two[:350], r["s"]))
steps = int(float(sys.argv[1]) * len(ex) / BS)
print(len(ex), "pieces", steps, "steps", flush=True)
dec = [p for p in m.parameters() if p.ndim > 1]
nod = [p for p in m.parameters() if p.ndim <= 1]
opt = torch.optim.AdamW([{"params": dec, "weight_decay": .01}, {"params": nod, "weight_decay": 0}], lr=3e-5)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * max(0.02, 1 - s / steps))
sc = torch.amp.GradScaler("cuda")
ce = nn.CrossEntropyLoss(ignore_index=-100)
bce = nn.BCEWithLogitsLoss(reduction="none")
def step(B):
    n = -(-(max(len(x[0]) for x in B) + 2) // 32) * 32
    ids = torch.zeros(len(B), n, dtype=torch.long)
    mk, lb, tw = torch.zeros_like(ids), torch.full_like(ids, -100), torch.full((len(B), n, 3), -1.)
    for r, (a, l, t, _) in enumerate(B):
        ids[r, :len(a) + 2] = torch.tensor([tok.cls_token_id] + a + [tok.sep_token_id])
        mk[r, :len(a) + 2] = 1
        lb[r, 1:len(l) + 1] = torch.tensor(l)
        tw[r, 1:len(t) + 1] = torch.tensor(t, dtype=torch.float)
    st = torch.tensor([x[3] for x in B], dtype=torch.float)
    tw = tw.cuda()
    with torch.autocast("cuda"):
        lg, ot = m(ids.cuda(), mk.cuda(), st.cuda())
    known = tw >= 0
    loss = ce(lg.view(-1, 7).float(), lb.cuda().view(-1)) + 2 * (bce(ot.float(), tw.clamp(min=0)) * known).sum() / known.sum()
    sc.scale(loss).backward()
    sc.unscale_(opt)
    nn.utils.clip_grad_norm_(m.parameters(), 1.)
    sc.step(opt), sc.update(), opt.zero_grad()
    return loss.item()


best, t0, s, run = 0, time.time(), 0, 0
while s < steps:
    random.shuffle(ex)
    # (pieces of like length together, the batches in a mixed order)
    order = []
    for c in range(0, len(ex), BS * 50):
        z = sorted(ex[c:c + BS * 50], key=lambda x: len(x[0]))
        while z:         # (the long ones fewer at a time)
            k = min(BS, max(1, 3000 // len(z[-1][0])))
            order.append(z[-k:])
            del z[-k:]
    random.shuffle(order)
    for B in order:
        m.train()
        try:
            run += step(B)
        except RuntimeError as e:           # (the card is full: this batch is left out)
            if "out of memory" not in str(e):
                raise
            opt.zero_grad()
            torch.cuda.empty_cache()
            print("a batch left out: no memory", flush=True)
        sch.step()
        s += 1
        if s % 100 == 0:
            torch.cuda.empty_cache()
        if s % 1000 == 0 or s == steps:
            q = score(m, dev)
            print(s, steps, round(run / 1000, 4), f"{time.time() - t0:.0f}s", {k: q[k] for k in list(q)[:5]}, flush=True)
            run = 0
            if q["f1"] * q["same_mark"] > best:
                best = q["f1"] * q["same_mark"]
                torch.save({k: v.half() for k, v in m.state_dict().items()}, NEW)
        if s >= steps:
            break
m = load(NEW)
test = rows("test")
for name in dict.fromkeys(r["set"] for r in test):
    print("TEST", name, score(m, [r for r in test if r["set"] == name]))
print("DONE")
