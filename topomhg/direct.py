import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.svm import SVC
from sklearn.utils.extmath import softmax


_ENSEMBLES = {
    f"{base}_prior{gamma:g}": (base, gamma)
    for base in ("lr_c01", "lr_c1", "rbf", "lr_rbf")
    for gamma in (0.0, 0.5)
}
_KERNELS = {
    f"c{c}-bal{balanced}": (c, balanced)
    for c in (0.25, 2.0)
    for balanced in (0.0, 1.0)
}
DIRECT_NAMES = (*_ENSEMBLES, *_KERNELS)


def _normalize(p):
    return p / p.sum(axis=1, keepdims=True)


def _expand(mask):
    codes = np.arange(1, 8)[:, None]
    patterns = (codes & (1 << np.arange(3))) != 0
    valid = (mask[:, None, :] | ~patterns).all(axis=2)
    rows, subsets = np.nonzero(valid)
    return rows, patterns[subsets], 1.0 / valid.sum(axis=1)[rows]


def _polynomial(gram, left, right):
    gram /= np.sqrt(left.sum(axis=1)[:, None] * right.sum(axis=1)[None, :])
    return 0.75 * gram + 0.25 * gram**2


class _SubsetKernel:
    def fit(self, X, mask, y, names):
        rows, self.panels, weights = _expand(mask)
        gram = np.zeros((len(rows), len(rows)))
        self.references = []
        for j, x in enumerate(X):
            visible = np.flatnonzero(mask[:, j])
            if not len(visible):
                continue
            ref = x[visible]
            d2 = euclidean_distances(ref, squared=True)
            upper = d2[np.triu_indices(len(ref), k=1)]
            positive = upper[upper > 0]
            scale = max(1e-6, float(np.median(positive))) if len(positive) else 1.0
            cols = np.flatnonzero(self.panels[:, j])
            source = np.searchsorted(visible, rows[cols])
            kernel = np.exp(-d2 / scale)
            gram[np.ix_(cols, cols)] += kernel[np.ix_(source, source)]
            self.references.append((j, ref, scale, cols, source))

        gram = _polynomial(gram, self.panels, self.panels)
        counts = np.bincount(y)
        targets = [1] if len(counts) == 2 else range(len(counts))
        inverse = len(y) / (len(counts) * counts[y[rows]])
        self.models = {}
        for name in names:
            c, balanced = _KERNELS[name]
            w = weights * inverse if balanced else weights
            self.models[name] = [
                SVC(kernel="precomputed", C=c).fit(gram, y[rows] == t, sample_weight=w)
                for t in targets
            ]
        return self

    def predict(self, X, mask, prior):
        nonempty = np.flatnonzero(mask.any(axis=1))
        out = {
            name: np.broadcast_to(prior, (len(mask), len(prior))).copy()
            for name in self.models
        }
        if not len(nonempty):
            return out
        panels = mask[nonempty]
        gram = np.zeros((len(nonempty), len(self.panels)))
        for j, ref, scale, cols, source in self.references:
            rows = np.flatnonzero(panels[:, j])
            if len(rows):
                d2 = euclidean_distances(X[j][nonempty[rows]], ref, squared=True)
                gram[np.ix_(rows, cols)] += np.exp(-d2 / scale)[:, source]
        gram = _polynomial(gram, panels, self.panels)
        for name, models in self.models.items():
            margins = np.column_stack([m.decision_function(gram) for m in models])
            if len(prior) == 2:
                margins = np.hstack((-margins, margins))
            out[name][nonempty] = softmax(2 * margins)
        return out


def _inputs(X, mask):
    X = tuple(np.asarray(x) for x in X)
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[1] != 3 or len(X) != 3:
        raise ValueError("Expected three assays and an n-by-3 mask")
    if any(x.ndim != 2 or len(x) != len(mask) for x in X):
        raise ValueError("Each assay must have one row per patient")
    return X, mask


class DirectBranch:
    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, mask, y, names=None):
        X, mask = _inputs(X, mask)
        y = np.asarray(y)
        if y.shape != (len(mask),) or not mask.any(axis=1).all():
            raise ValueError("Each training row requires a label and at least one assay")
        self.classes_, y, counts = np.unique(y, return_inverse=True, return_counts=True)
        if len(counts) < 2:
            raise ValueError("Training requires at least two classes")
        self.prior = counts / counts.sum()
        self.names = DIRECT_NAMES if names is None else tuple(names)
        if not self.names or not set(self.names).issubset(DIRECT_NAMES):
            raise ValueError(f"Choose one or more of {DIRECT_NAMES}")
        kernels = [name for name in self.names if name in _KERNELS]
        self.kernel = _SubsetKernel().fit(X, mask, y, kernels) if kernels else None
        bases = {_ENSEMBLES[name][0] for name in self.names if name in _ENSEMBLES}
        if "lr_rbf" in bases:
            bases.remove("lr_rbf")
            bases.update(("lr_c01", "rbf"))
        self.bases = sorted(bases)
        self.models = []
        for j, x in enumerate(X):
            seen = mask[:, j]
            freq = np.unique(y[seen], return_counts=True)[1]
            if len(freq) < 2:
                continue
            models = {}
            for base in self.bases:
                if base == "rbf":
                    model = SVC(C=2.0, kernel="rbf", class_weight="balanced",
                                probability=True, random_state=self.seed)
                else:
                    model = LogisticRegression(C=0.1 if base == "lr_c01" else 1.0,
                                               class_weight="balanced", solver="lbfgs",
                                               max_iter=2000, random_state=self.seed)
                models[base] = model.fit(x[seen], y[seen])
            self.models.append((j, freq / freq.sum(), models))
        return self

    def _ensemble_predictions(self, X, mask):
        k = len(self.prior)
        total = {base: np.zeros((len(mask), k)) for base in self.bases}
        count = np.zeros(len(mask), dtype=int)
        for j, freq, models in self.models:
            visible = mask[:, j]
            if not visible.any():
                continue
            count[visible] += 1
            for base, model in models.items():
                p = model.predict_proba(X[j][visible])
                if base == "rbf":
                    p = _normalize(p / freq)
                aligned = np.full((len(p), k), 1.0 / k)
                aligned[:, model.classes_] = p * (len(freq) / k)
                total[base][visible] += aligned
        for p in total.values():
            p[count > 0] /= count[count > 0, None]
            p[count == 0] = 1.0 / k
        if "lr_c01" in total and "rbf" in total:
            total["lr_rbf"] = 0.5 * (total["lr_c01"] + total["rbf"])
        out = {}
        for name in self.names:
            if name in _ENSEMBLES:
                base, gamma = _ENSEMBLES[name]
                p = _normalize(total[base] * self.prior**gamma)
                p[count == 0] = self.prior
                out[name] = p
        return out

    def predict(self, X, mask):
        X, mask = _inputs(X, mask)
        out = self._ensemble_predictions(X, mask) if self.bases else {}
        if self.kernel is not None:
            out.update(self.kernel.predict(X, mask, self.prior))
        return {name: out[name] for name in self.names}
