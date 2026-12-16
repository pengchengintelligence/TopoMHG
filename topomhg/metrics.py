import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


METRICS = ("accuracy", "macro_f1", "macro_auroc", "macro_auprc", "brier", "ece")
EXTERNAL = {"lr", "hemis", "embracenet", "bwm", "magnet", "deepimv"}


def score(y, p):
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    classes = np.arange(p.shape[1])
    truth = np.eye(len(classes))[y]
    predicted = p.argmax(axis=1)
    correct = (predicted == y).astype(float)
    confidence = p.max(axis=1)
    bins = np.minimum((10 * confidence).astype(int), 9)
    gaps = np.bincount(bins, weights=correct - confidence, minlength=10)
    complete = len(np.unique(y)) == len(classes)
    return {
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(y, predicted, labels=classes, average="macro", zero_division=0)),
        "macro_auroc": float(roc_auc_score(truth, p, average="macro")) if complete else np.nan,
        "macro_auprc": float(average_precision_score(truth, p, average="macro")) if complete else np.nan,
        "brier": float(np.square(p - truth).sum(axis=1).mean()),
        "ece": float(np.abs(gaps).sum() / len(y)),
    }


def _stratified_f1(y, predicted, rng, draws):
    methods, seeds, rates, n = predicted.shape
    support = np.bincount(y)
    strata = [np.flatnonzero(y == c) for c in range(len(support))]
    indicator = np.eye(len(support), dtype=np.float32)[predicted]
    hits = indicator * (predicted == y)[..., None]
    statistics = np.stack([indicator, hits], axis=-2)
    matrix = np.ascontiguousarray(np.moveaxis(statistics, 3, 0).reshape(n, -1))
    scores = np.empty((draws + 1, methods, rates))
    for start in range(0, draws + 1, 256):
        batch = min(256, draws + 1 - start)
        weights = np.ones((batch, n), dtype=np.float32)
        offset = int(start == 0)
        for rows in strata:
            probabilities = np.full(len(rows), 1.0 / len(rows))
            weights[offset:, rows] = rng.multinomial(len(rows), probabilities, size=batch - offset)
        counts = (weights @ matrix).reshape(batch, methods, seeds, rates, 2, len(support))
        denominator = counts[..., 0, :] + support
        f1 = 2 * counts[..., 1, :] / denominator
        scores[start:start + batch] = f1.mean(axis=(2, 4))
    return scores


def bootstrap(predictions, draws=5000):
    scenarios = ("random30", "random50", "random70", "mean")
    comparators = [name for name in next(iter(predictions.values()))[1] if name != "ph"]
    methods = ["ph", *comparators]
    columns = ["scenario", "comparator", "delta", "low", "high", "sim_low", "sim_high", "family_size", "draws"]
    if not comparators:
        return pd.DataFrame(columns=columns)
    pooled = np.zeros((draws + 1, len(methods), 3))
    rng = np.random.default_rng(792463)
    for cohort in sorted(predictions):
        y, labels = predictions[cohort]
        predicted = np.stack([labels[method] for method in methods])
        pooled += _stratified_f1(np.asarray(y), predicted, rng, draws)
    pooled /= len(predictions)
    difference = pooled[:, :1] - pooled[:, 1:]
    difference = np.concatenate([difference, difference.mean(axis=2, keepdims=True)], axis=2)
    index = pd.MultiIndex.from_product([comparators, scenarios], names=["comparator", "scenario"])
    result = index.to_frame(index=False)
    result["delta"] = difference[0].ravel()
    samples = difference[1:].reshape(draws, -1)
    result[["low", "high"]] = np.quantile(samples, [0.025, 0.975], axis=0).T
    result["sim_low"] = result["sim_high"] = np.nan
    result["family_size"] = 0
    families = result.groupby([result.comparator.isin(EXTERNAL), result.scenario.eq("mean")])
    for rows in families.indices.values():
        tail = 0.025 / len(rows)
        bounds = np.quantile(samples[:, rows], [tail, 1 - tail], axis=0)
        result.loc[rows, ["sim_low", "sim_high"]] = bounds.T
        result.loc[rows, "family_size"] = len(rows)
    result["draws"] = draws
    return result[columns]
