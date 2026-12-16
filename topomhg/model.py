import numpy as np
from sklearn.metrics import f1_score

from .baselines import Baseline, baseline_grid
from .calibration import Calibrator, auxiliary
from .data import Preprocessor, RATES, SEEDS, folds, query_masks, training_mask
from .direct import DIRECT_NAMES, DirectBranch
from .graph import GraphBranch, MODES


PAPER = {
    "ROSMAP": ("lr_c01_prior0", 0.10),
    "BRCA": ("c2.0-bal1.0", 0.10),
    "LUAD": ("lr_rbf_prior0", 0.25),
    "THCA": ("rbf_prior0.5", 0.10),
    "UCEC": ("lr_rbf_prior0", 0.10),
    "LGG": ("c2.0-bal1.0", 0.10),
}
BASELINES = ("lr", "hemis", "embracenet", "bwm", "magnet", "deepimv")
BRANCHES = ("direct", "ph_only", "knn_only")
WEIGHTS = (0.25, 0.10, 0.50)
SENSITIVITY_WEIGHTS = (0.05, 0.10, 0.15, 0.25, 0.35, 0.50)


def combine(direct, graph, alpha):
    p = (1 - alpha) * direct + alpha * graph
    return p / p.sum(axis=-1, keepdims=True)


class TopoMHG:
    def __init__(self, head, alpha, mode="ph", seed=139, device="cpu"):
        if head not in DIRECT_NAMES or not 0 <= alpha <= 1:
            raise ValueError("Invalid direct classifier or fusion weight")
        self.head = head
        self.alpha = alpha
        self.direct = DirectBranch(seed)
        self.graph = GraphBranch(seed, mode, device)

    def fit(self, X, mask, y):
        mask = np.asarray(mask, dtype=bool)
        y = np.asarray(y)
        self.prep = Preprocessor().fit(X, mask)
        train = self.prep.transform(X, mask)
        self.direct.fit(train, mask, y, names=[self.head])
        self.graph.fit(train, mask, y)
        return self

    def predict_proba(self, X, mask):
        mask = np.asarray(mask, dtype=bool)
        q = self.prep.transform(X, mask)
        direct = self.direct.predict(q, mask)[self.head]
        p = combine(direct, self.graph.predict(q, mask), self.alpha)
        p[~mask.any(axis=1)] = self.direct.prior
        return p


def _folds(X, y):
    for fold, (train, valid) in enumerate(folds(X, y)):
        mask = training_mask(len(train), fold)
        raw = [x[train] for x in X]
        prep = Preprocessor().fit(raw, mask)
        x = prep.transform(raw, mask)
        q = [v[valid] for v in X]
        yield fold, x, mask, y[train], prep, q, y[valid]


def stack_queries(prep, Q, masks):
    mask = np.concatenate(masks)
    raw = [np.tile(x, (len(masks), 1)) for x in Q]
    return prep.transform(raw, mask), mask


def select_models(X, y, cohort, methods, device, select_head=False):
    grids = {m: baseline_grid(m) for m in methods if m in BASELINES}
    params = {m: grid[0] for m, grid in grids.items()}
    candidates = {m: grid for m, grid in grids.items() if len(grid) > 1}
    choice = PAPER[cohort]
    if select_head:
        candidates["hybrid"] = [(head, alpha) for head in DIRECT_NAMES for alpha in WEIGHTS]
    if not candidates:
        return choice, params
    predictions = {m: [] for m in candidates}
    truth = []
    for fold, x, mask, labels, prep, Q, valid in _folds(X, y):
        seed = SEEDS[0] + 100 * (fold + 1)
        panels = query_masks(len(valid), cohort, SEEDS[0], fold)
        q, seen = stack_queries(prep, Q, [panels["no_dnam"], panels["mcar30"]])
        truth.append(valid)
        for method, grid in candidates.items():
            if method == "hybrid":
                direct = DirectBranch(seed).fit(x, mask, labels).predict(q, seen)
                graph = GraphBranch(seed, "single", device).fit(x, mask, labels).predict(q, seen)
                p = [combine(direct[h], graph, a) for h, a in grid]
            else:
                p = [Baseline(method, config, seed, device).fit(x, mask, labels).predict(q, seen)
                     for config in grid]
            predictions[method].append(np.asarray(p).argmax(-1).reshape(len(grid), 2, -1))
    target = np.concatenate(truth)
    for method, grid in candidates.items():
        labels = np.concatenate(predictions[method], axis=2)
        scores = [np.mean([f1_score(target, pred, average="macro") for pred in pair])
                  for pair in labels]
        best = grid[np.argmax(scores)]
        if method == "hybrid":
            choice = best
        else:
            params[method] = best
    return choice, params


def _out_of_fold(X, y, cohort, head, modes, device, calibrate):
    pieces = []
    for fold, x, mask, labels, prep, Q, valid in _folds(X, y):
        for seed in SEEDS:
            fit_seed = seed + 100 * (fold + 1)
            panels = query_masks(len(valid), cohort, seed, fold)
            q, seen = stack_queries(prep, Q, [panels[f"random{r}"] for r in RATES])
            direct = DirectBranch(fit_seed).fit(x, mask, labels, names=[head])
            rows = {
                "direct": direct.predict(q, seen)[head],
                "mask": seen,
                "fold": np.full(len(seen), fold),
                "seed": np.full(len(seen), seed),
                "rate": np.repeat(RATES, len(valid)),
                "y": np.tile(valid, len(RATES)),
            }
            if calibrate:
                rows["aux"] = auxiliary(x, mask, labels, q, seen)
            for mode in modes:
                graph = GraphBranch(fit_seed, mode, device).fit(x, mask, labels)
                rows[mode] = graph.predict(q, seen)
            pieces.append(rows)
    return {k: np.concatenate([rows[k] for rows in pieces]) for k in pieces[0]}


def _choose_weight(oof, mode):
    subsets = [(oof["rate"] == r) & (oof["seed"] == s) for s in SEEDS for r in RATES]

    def objective(alpha):
        pred = combine(oof["direct"], oof[mode], alpha).argmax(-1)
        return np.mean([f1_score(oof["y"][i], pred[i], average="macro") for i in subsets])

    return max(SENSITIVITY_WEIGHTS, key=objective)


def fit_fusion(X, y, cohort, choice, methods, device, tune_weights=False, calibrate=True):
    head, fixed = choice
    modes = [m for m in methods if m in MODES]
    weights = dict.fromkeys(modes, fixed)
    calibrate = calibrate and cohort in ("LUAD", "UCEC")
    if not modes or not (tune_weights or calibrate):
        return weights, {}
    needed = list(dict.fromkeys([*modes, "single"])) if calibrate else modes
    oof = _out_of_fold(X, y, cohort, head, needed, device, calibrate)
    maps = {}
    for mode in modes:
        if tune_weights and mode != "single":
            weights[mode] = _choose_weight(oof, mode)
        if calibrate:
            raw = combine(oof["direct"], oof[mode], weights[mode])
            reference = combine(oof["direct"], oof["single"], fixed)
            maps[mode] = Calibrator(cohort).fit(
                raw, oof["direct"], oof["aux"], oof["mask"], oof["rate"], oof["y"],
                reference=reference, folds=oof["fold"],
            )
    return weights, maps
