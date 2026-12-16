from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


COHORTS = ("ROSMAP", "BRCA", "LUAD", "THCA", "UCEC", "LGG")
ASSAYS = ("mRNA", "DNAm", "miRNA")
SEEDS = (139, 263, 571, 809, 1061)
RATES = (30, 50, 70)
PANELS = {
    "full": (1, 1, 1),
    "no_mrna": (0, 1, 1),
    "no_dnam": (1, 0, 1),
    "no_mirna": (1, 1, 0),
    "mrna_only": (1, 0, 0),
    "dnam_only": (0, 1, 0),
    "mirna_only": (0, 0, 1),
}
SIZES = {
    "ROSMAP": (245, 106, 2),
    "BRCA": (612, 263, 5),
    "LUAD": (259, 112, 2),
    "THCA": (320, 138, 2),
    "UCEC": (248, 107, 2),
    "LGG": (357, 153, 2),
}


def _tensor_data(folder):
    from numpy._core.multiarray import _reconstruct

    source = folder / "data.pt"
    if not source.is_file():
        with ZipFile(folder / "data.zip.001") as archive:
            source = BytesIO(archive.read("data.pt"))
    allowed = [(_reconstruct, "numpy.core.multiarray._reconstruct"),
               np.ndarray, np.dtype, type(np.dtype("f8"))]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(source, map_location="cpu", weights_only=True)
    return [(np.asarray(payload[s + "_omic"]), np.asarray(payload[s + "_labels"]))
            for s in ("tr", "te")]


def _csv_data(folder, cohort):
    arrays = []
    for suffix, split in (("tr", "train"), ("te", "test")):
        if (folder / f"1_{suffix}.csv").is_file():
            x = np.hstack([np.loadtxt(folder / f"{m}_{suffix}.csv", delimiter=",", ndmin=2)
                           for m in (1, 2, 3)])
            y = np.loadtxt(folder / f"labels_{suffix}.csv", delimiter=",")
        else:
            name = (f"mogo-lgg2000-{suffix}.csv" if cohort == "LGG"
                    else f"{cohort.lower()}_{split}.csv")
            frame = pd.read_csv(folder / name, header=None)
            x = frame.iloc[:, 1:-1].to_numpy(dtype=np.float64)
            y = frame.iloc[:, -1].to_numpy(dtype=np.float64)
        arrays.append((x, y))
    return arrays


def load_cohort(root, cohort):
    folder = Path(root) / cohort
    if not folder.is_dir():
        folder = Path(root) / "in-house data" / cohort
    if (folder / "data.pt").is_file() or (folder / "data.zip.001").is_file():
        pairs = _tensor_data(folder)
    else:
        pairs = _csv_data(folder, cohort)
    n_train, n_test, classes = SIZES[cohort]
    widths = {"BRCA": (1000, 1000, 503), "LGG": (2000, 2000, 548)}.get(cohort, (200,) * 3)
    blocks = []
    for (x, y), n in zip(pairs, (n_train, n_test)):
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y).reshape(-1)
        if x.shape != (n, sum(widths)) or y.size != n or not np.isfinite(x).all():
            raise ValueError(f"Unexpected input shape or missing values in {cohort}")
        if not np.array_equal(np.unique(y), np.arange(classes)):
            raise ValueError(f"Expected {classes} zero-based class labels in {cohort}")
        blocks.append((np.split(x, np.cumsum(widths)[:-1], axis=1), y.astype(np.int64)))
    return tuple(blocks)


def fingerprints(X):
    return np.array([sha256(b"".join(row.tobytes() for row in rows)).hexdigest()
                     for rows in zip(*X)])


def folds(X, y):
    groups = fingerprints(X)
    if len(np.unique(groups)) < len(y):
        return StratifiedGroupKFold(5, shuffle=True, random_state=417).split(y, y, groups)
    return StratifiedKFold(5, shuffle=True, random_state=417).split(y, y)


def brca_subsets(train, test, labels):
    known = set(fingerprints(train))
    keys = fingerprints(test)
    clean = np.flatnonzero([key not in known for key in keys])
    groups = {}
    for i in clean:
        groups.setdefault(keys[i], []).append(i)
    unique = [idx[0] for idx in groups.values() if len(np.unique(labels[idx])) == 1]
    return {"no_train_match": clean, "unique_consistent": np.asarray(unique, dtype=int)}


def nonempty_mask(n, seed):
    mask = np.ones((n, 3), dtype=bool)
    remaining = np.full(n, 3)
    remove = int(np.floor(0.30 * mask.size + 0.5))
    order = np.argsort(np.random.default_rng(seed).exponential(size=mask.size), kind="stable")
    for entry in order:
        i, j = divmod(entry, 3)
        if remaining[i] > 1:
            mask[i, j] = False
            remaining[i] -= 1
            remove -= 1
            if remove == 0:
                break
    return mask


def training_mask(n, fold=5):
    return nonempty_mask(n, 417 + 100 * (fold + 1))


def query_masks(n, cohort, seed, fold=5):
    stream = [COHORTS.index(cohort), fold, seed]
    rng = np.random.default_rng(np.random.SeedSequence([781053, *stream]))
    order = rng.permutation(3 * n)
    masks = {}
    for rate in RATES:
        mask = np.ones((n, 3), dtype=bool)
        mask.flat[order[:int(np.floor(rate * mask.size / 100 + 0.5))]] = False
        masks[f"random{rate}"] = mask
    for name, panel in PANELS.items():
        masks[name] = np.tile(np.asarray(panel, dtype=bool), (n, 1))
    masks["mcar30"] = nonempty_mask(n, np.random.SeedSequence([341705, *stream]))
    return masks


class Preprocessor:
    def fit(self, X, mask):
        self.columns, self.means, self.scales = [], [], []
        for j, x in enumerate(X):
            observed = np.asarray(x)[mask[:, j]].astype(np.float64)
            if len(observed) < 2 or not np.isfinite(observed).all():
                raise ValueError(f"Expected finite observations for {ASSAYS[j]}")
            var = observed.var(axis=0)
            valid = np.flatnonzero(var > 0)
            if not len(valid):
                raise ValueError(f"No variable features for {ASSAYS[j]}")
            idx = np.sort(valid[np.argsort(-var[valid], kind="stable")[:200]])
            self.columns.append(idx)
            self.means.append(observed.mean(axis=0)[idx].astype(np.float32))
            self.scales.append(np.sqrt(var[idx]).astype(np.float32))
        return self

    def transform(self, X, mask):
        result = []
        for j, idx in enumerate(self.columns):
            z = np.zeros((len(mask), len(idx)), dtype=np.float32)
            seen = mask[:, j]
            values = np.asarray(X[j])[seen][:, idx].astype(np.float32)
            z[seen] = (values - self.means[j]) / self.scales[j]
            result.append(z)
        return result
