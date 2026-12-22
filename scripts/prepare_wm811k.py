"""Turn WM811K.pkl into a small, clean file of labelled defect maps.

    python -I scripts/prepare_wm811k.py WM811K.pkl wm811k_defects.npz

Get the data from http://mirlab.org/dataSet/public/MIR-WM811K.zip and cite it
as its readme asks. Pickles can run code, so only pandas and numpy types load.
"""
import hashlib
import pickle
import sys

import numpy as np

CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
ALLOWED = {("pandas.core.frame", "DataFrame"), ("pandas.core.internals.managers", "BlockManager"),
           ("pandas._libs.internals", "_unpickle_block"), ("numpy.core.multiarray", "_reconstruct"),
           ("numpy.core.numeric", "_frombuffer"), ("numpy", "ndarray"), ("numpy", "dtype"),
           ("pandas.core.indexes.base", "Index"), ("pandas.core.indexes.base", "_new_Index"),
           ("pandas.core.indexes.range", "RangeIndex"), ("numpy.core.multiarray", "scalar"), ("builtins", "slice")}


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return super().find_class(module, name)


def text(x):
    while isinstance(x, (np.ndarray, list, tuple)):
        if len(x) == 0:
            return ""
        x = x[0]
    return str(x)


def resize(m, side):
    """Nearest neighbour, so the 0/1/2 die codes stay codes."""
    r = (np.arange(side) + 0.5) * m.shape[0] / side
    c = (np.arange(side) + 0.5) * m.shape[1] / side
    return m[r.astype(int)][:, c.astype(int)]


def main(src, dst, side=40):
    with open(src, "rb") as f:
        df = Safe(f).load()
    print(len(df), "wafers;", list(df.columns))
    label = df["failureType"].map(text)
    print(label.value_counts().to_string())
    d = df[label.isin(CLASSES)]
    label = label[d.index]
    digest = [hashlib.sha256(repr(m.shape).encode() + np.asarray(m, np.uint8).tobytes()).hexdigest() for m in d["waferMap"]]
    lots = d["lotName"].map(text)
    by: dict[str, set] = {}
    for h, l in zip(digest, label):
        by.setdefault(h, set()).add(l)
    keep = np.array([len(by[h]) == 1 for h in digest])
    print("dropped, same map with different labels:", int((~keep).sum()))
    # Wafers from one lot, or with identical maps, must stay on one side of a split.
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for h, l in zip(digest, lots):
        parent[find("m" + h)] = find("l" + l)
    group = np.unique([find("l" + l) for l in lots], return_inverse=True)[1]
    np.savez_compressed(dst, maps=np.stack([resize(np.asarray(m, np.uint8), side) for m in d["waferMap"][keep]]),
                        label=np.array([CLASSES.index(x) for x in label])[keep], group=group[keep], classes=CLASSES)
    print("kept", int(keep.sum()), "wafers in", len(np.unique(group[keep])), "groups")


if __name__ == "__main__":
    main(*sys.argv[1:3])
