"""Label the failure pattern on a wafer map with a small neural network.

Trained on defective wafers only: it cannot answer "no pattern".

    python -m fabmind.labeller train wm811k_defects.npz models/labeller.pt
    python -m fabmind.labeller test  wm811k_defects.npz models/labeller.pt
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def split(label, group, seed=0):
    """70/15/15 by group, chosen so rare classes appear in every part."""
    rng = np.random.default_rng(seed)
    part = np.full(len(label), -1)
    n_c = label.max() + 1
    groups = rng.permutation(np.unique(group))
    count = np.zeros((group.max() + 1, n_c), int)
    np.add.at(count, (group, label), 1)
    total = count.sum(0)
    want = np.outer([0.70, 0.15, 0.15], total).astype(float)
    # Place groups holding the rarest classes first, where the need is greatest.
    rare = (count[groups] / total).max(1)
    for g in groups[np.argsort(-rare, kind="stable")]:
        c = count[g]
        need = (want / np.maximum(want.sum(0), 1e-9) * c / total).sum(1)
        p = int(np.argmax(need))
        part[group == g] = p
        want[p] = np.maximum(want[p] - c, 0)
    return part


def encode(maps: torch.Tensor) -> torch.Tensor:
    return torch.stack([(maps == 2).float(), (maps == 1).float()], 1)


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))


class Net(nn.Module):
    def __init__(self, classes=8):
        super().__init__()
        self.f = nn.Sequential(block(2, 24), block(24, 48), block(48, 96))
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(192, classes))

    def forward(self, x):
        x = self.f(x)
        return self.out(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))


def turn(x):
    """Random quarter turns and mirror images; the labels do not depend on them."""
    k = int(torch.randint(4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    return x.flip(3) if torch.rand(1) < 0.5 else x


def macro_f1(y, p, n=8):
    f = []
    for c in range(n):
        tp = np.sum((y == c) & (p == c))
        f.append(2 * tp / max(np.sum(y == c) + np.sum(p == c), 1))
    return float(np.mean(f)), [round(float(v), 3) for v in f]


@torch.no_grad()
def predict(net, x, average=True):
    net.eval()
    out = []
    for b in x.split(512):
        views = [b, b.flip(3), torch.rot90(b, 1, (2, 3)), torch.rot90(b, 2, (2, 3))] if average else [b]
        out.append(sum(net(v).softmax(1) for v in views) / len(views))
    return torch.cat(out).numpy()


def load(path):
    d = np.load(path)
    return d["maps"], d["label"], d["group"], [str(c) for c in d["classes"]]


def train(data, model_path, epochs=14, seed=0, log=print):
    maps, y, group, classes = load(data)
    part = split(y, group)
    assert not set(group[part == 0]) & set(group[part == 1])
    torch.manual_seed(seed)
    x, t = encode(torch.from_numpy(maps)), torch.from_numpy(y).long()
    tr, va = np.flatnonzero(part == 0), np.flatnonzero(part == 1)
    w = torch.tensor(1 / np.sqrt(np.bincount(y[tr], minlength=len(classes))), dtype=torch.float32)
    w = w / w.mean()
    net = Net(len(classes))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    bs = 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(tr) // bs))
    best = -1.0
    for e in range(epochs):
        t0 = time.time()
        net.train()
        perm = torch.from_numpy(tr)[torch.randperm(len(tr))]
        for i in range(len(tr) // bs):
            b = perm[i * bs:(i + 1) * bs]
            loss = F.cross_entropy(net(turn(x[b])), t[b], weight=w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        f, _ = macro_f1(y[va], predict(net, x[va], average=False).argmax(1))
        if f > best:
            best = f
            torch.save(dict(state=net.state_dict(), classes=classes, validation_macro_f1=f), model_path)
        log(f"epoch {e + 1}/{epochs}  validation macro F1 {f:.3f}  {time.time() - t0:.0f}s", flush=True)
    return best


def load_model(path):
    d = torch.load(path, weights_only=True)
    net = Net(len(d["classes"]))
    net.load_state_dict(d["state"])
    return net.eval(), d["classes"]


def test(data, model_path):
    maps, y, group, classes = load(data)
    te = split(y, group) == 2
    net, _ = load_model(model_path)
    p = predict(net, encode(torch.from_numpy(maps[te]))).argmax(1)
    f, each = macro_f1(y[te], p)
    print(f"test wafers {te.sum()}  macro F1 {f:.3f}  accuracy {np.mean(p == y[te]):.3f}")
    for c, v, n in zip(classes, each, np.bincount(y[te], minlength=len(classes))):
        print(f"  {c:10s} F1 {v:.3f}  n={n}")


if __name__ == "__main__":
    {"train": train, "test": test}[sys.argv[1]](sys.argv[2], sys.argv[3])
