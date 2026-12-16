import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def _logit(p):
    return logit(np.clip(p, 1e-9, 1 - 1e-9))


def _view_margins(x, y, q, seed):
    response = (y == 0).astype(int)
    lr = LogisticRegression(C=0.04, class_weight="balanced", max_iter=500)
    svm = SVC(C=2.0, gamma="scale", class_weight="balanced")
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5])
    forest = ExtraTreesClassifier(
        n_estimators=256, max_features="sqrt", min_samples_leaf=3,
        random_state=seed, n_jobs=1,
    )
    return np.column_stack((
        lr.fit(x, response).decision_function(q),
        svm.fit(x, response).decision_function(q),
        lda.fit(x, response).decision_function(q).clip(-15, 15),
        _logit(forest.fit(x, response).predict_proba(q)[:, 1]) - _logit(response.mean()),
    ))


def _quadratic_evidence(x, y, q):
    groups = [x[y == c] for c in (0, 1)]
    counts = np.array([len(g) for g in groups])
    centers = np.stack([g.mean(axis=0) for g in groups])
    centered = [g - mu for g, mu in zip(groups, centers)]
    cov = np.stack([z.T @ z / (len(z) - 1) for z in centered])
    pooled = cov.mean(axis=0)
    variances = np.diagonal(cov, axis1=1, axis2=2)
    df = (counts - 1)[:, None]
    shrunk = np.maximum((df * variances + 10 * np.diag(pooled)) / (df + 10), 1e-8)
    average = shrunk.mean(axis=0)
    delta = centers[1] - centers[0]
    distance = delta**2 / (8 * average)
    distance += 0.5 * (np.log(average) - 0.5 * np.log(shrunk).sum(axis=0))
    rank = np.argsort(-distance, kind="stable")
    effect = np.abs(delta) / np.sqrt(0.5 * variances.mean(axis=0) + 0.5)
    evidence = []
    for k in (12, 36, 96):
        cols = rank[:k]
        ix = np.ix_(cols, cols)
        for shrinkage in (0.3, 0.8):
            density = []
            for c in (0, 1):
                matrix = 0.75 * pooled[ix] + 0.25 * cov[c][ix]
                matrix = (1 - shrinkage) * matrix + shrinkage * np.eye(len(cols))
                chol = np.linalg.cholesky(matrix * (1 + 1 / counts[c]))
                diff = (q[:, cols] - centers[c, cols]).T
                z = solve_triangular(chol, diff, lower=True, check_finite=False)
                density.append(-np.log(np.diag(chol)).sum() - 0.5 * (z * z).sum(axis=0))
            evidence.append(density[0] - density[1])
    return np.column_stack(evidence), np.argsort(-effect, kind="stable")


def _subset_design(X, rows, mask, ranking, k):
    size = np.sqrt(np.maximum(mask.sum(axis=1), 1))
    parts = []
    for j, order in enumerate(ranking):
        cols = order[:k]
        active = mask[:, j]
        block = np.zeros((len(rows), len(cols)))
        block[active] = X[j][np.ix_(rows[active], cols)] / size[active, None]
        parts.append(block)
    return np.column_stack([*parts, mask.astype(float)])


def _subset_margins(X, mask, y, Q, qmask, ranking):
    patterns = (np.arange(1, 8)[:, None] & (1 << np.arange(3))) != 0
    rows, indices = np.nonzero((~patterns | mask[:, None, :]).all(axis=2))
    panels = patterns[indices]
    counts = panels.sum(axis=1)
    missing = mask[rows].sum(axis=1) - counts
    weights = np.zeros(len(rows))
    for drop in (2 / 7, 4 / 7):
        p = (1 - drop)**counts * drop**missing
        weights += 0.5 * p / np.bincount(rows, weights=p)[rows]
    weights *= len(y) / (2 * np.bincount(y)[y[rows]])
    result = []
    for k in (16, 64, 200):
        train = _subset_design(X, rows, panels, ranking, k)
        query = _subset_design(Q, np.arange(len(qmask)), qmask, ranking, k)
        for c in (0.03, 0.3):
            model = LogisticRegression(C=c, solver="lbfgs", max_iter=1500, tol=1e-8)
            model.fit(train, y[rows], sample_weight=weights)
            result.append(-model.decision_function(query))
    return np.column_stack(result).clip(-10, 10)


def auxiliary(X, mask, y, Q, qmask, seed=1151):
    mask = np.asarray(mask, dtype=bool)
    qmask = np.asarray(qmask, dtype=bool)
    y = np.asarray(y, dtype=int)
    if not np.array_equal(np.unique(y), [0, 1]) or not mask.any(axis=1).all():
        raise ValueError("Expected two training classes and at least one assay per patient")
    values = np.zeros((len(qmask), 25))
    values[:, -1] = np.mean(y == 0)
    if not qmask.any():
        return values
    ranking = []
    for j in range(3):
        train = mask[:, j]
        seen = qmask[:, j]
        labels = y[train]
        if np.bincount(labels, minlength=2).min() < 2:
            ranking.append(np.array([], dtype=int))
            continue
        x = np.asarray(X[j][train], dtype=float)
        q = np.asarray(Q[j][seen], dtype=float)
        evidence, order = _quadratic_evidence(x, labels, q)
        ranking.append(order)
        if seen.any():
            values[seen, 4 * j:4 * j + 4] = _view_margins(x, labels, q, seed + j)
            values[seen, 12:18] += evidence
    count = np.maximum(qmask.sum(axis=1), 1)
    values[:, 12:18] = (values[:, 12:18] / count[:, None]).clip(-15, 15)
    values[:, 18:24] = _subset_margins(X, mask, y, Q, qmask, ranking)
    values[~qmask.any(axis=1), :24] = 0
    return values


def _features(dataset, p, direct, aux, mask):
    count = np.maximum(mask.sum(axis=1), 1)
    s = _logit(p)
    v = aux[:, :12].reshape(-1, 3, 4) / np.array([1.0, 0.6, 4.0, 0.6])
    avg = v.sum(axis=1) / np.sqrt(count[:, None])
    z = np.column_stack((s, (s - _logit(direct)) * 3, (count - 2) * 0.5, mask * 0.5))
    if dataset == "LUAD":
        total = v.mean(axis=2).sum(axis=1) / np.sqrt(count)
        x = np.column_stack((z, v[:, :, 3], avg[:, 3], avg[:, 1], total))
    else:
        base = np.column_stack((z, s[:, None] * mask * 0.5, s * (count - 2) * 0.5))
        qda = aux[:, 12:18] / np.array([3, 3, 5, 5, 7, 7])
        lr = aux[:, 18:24] / np.array([1, 2, 1, 2, 1, 2])
        x = np.column_stack((base, v.reshape(len(p), 12), qda, lr, avg))
    return x.clip(-7, 7)


def _segments(p, prior):
    lower = np.minimum(prior, 0.5)
    upper = np.maximum(prior, 0.5)
    side = (p >= lower).astype(int) + (p >= upper).astype(int)
    left = np.where(p < lower, 0, np.where(p < upper, lower, upper))
    right = np.where(p < lower, lower, np.where(p < upper, upper, 1))
    u = (p - left) / (right - left)
    return side, left, right, u.clip(0, 1)


def _warp(u, a, kind):
    if kind == "quadratic":
        return u + a * u * (1 - u)
    odds = np.exp(a)
    return u * odds / (1 - u + u * odds)


def _fit_map(p, y, prior, kind, penalty, repeats):
    side, left, right, u = _segments(p, prior)
    limit = 0.9 if kind == "quadratic" else 1.65
    coef = np.zeros(3)
    for j in range(3):
        rows = side == j
        if not rows.any():
            continue

        def risk(a):
            q = left[rows] + _warp(u[rows], a, kind) * (right[rows] - left[rows])
            return np.sum((y[rows] - q)**2) / repeats + penalty * np.mean((q - p[rows])**2)

        fit = minimize_scalar(risk, bounds=(-limit, limit), method="bounded",
                              options={"xatol": 1e-7})
        if not fit.success:
            raise RuntimeError("Confidence calibration failed to converge")
        coef[j] = fit.x
    return coef


def _class_zero(probabilities):
    x = np.asarray(probabilities, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("Calibration requires binary class probabilities")
    return x[:, 0] / x.sum(axis=1)


class Calibrator:
    def __init__(self, dataset):
        self.dataset = dataset.upper()
        if self.dataset not in ("LUAD", "UCEC"):
            raise ValueError("Calibration is defined for LUAD and UCEC")
        self.c, self.slope = (0.02, 1.0) if self.dataset == "LUAD" else (2.0, 0.85)
        severe = ("odds", 40.0) if self.dataset == "LUAD" else ("quadratic", 160.0)
        self.settings = (("odds", 2.0, 1.0, 10), (*severe, 0.25, 5))

    def _logistic(self, features, target, rows):
        model = LogisticRegression(C=self.c, solver="lbfgs", max_iter=500, tol=1e-8)
        return model.fit(features[rows], target[rows], sample_weight=np.full(rows.sum(), 0.1))

    def _project(self, p, features, model):
        signal = model.decision_function(features).clip(-12, 12)
        sign = np.where(p >= 0.5, 1.0, -1.0)
        size = 0.3 * np.logaddexp(0, sign * signal / 0.3)
        projected = expit(self.slope * sign * np.maximum(size, 1e-8))
        return np.where(p == 0.5, p, projected)

    def fit(self, raw, direct, aux, mask, rate, y, reference=None, folds=None):
        mask = np.asarray(mask, dtype=bool)
        rate = np.asarray(rate)
        target = (np.asarray(y) == 0).astype(int)
        p, d = _class_zero(raw), _class_zero(direct)
        eligible = mask.any(axis=1)
        moderate = eligible & np.isin(rate, (30, 50))
        severe = eligible & (rate == 70)
        features = _features(self.dataset, p, d, aux, mask)
        self.model = self._logistic(features, target, moderate)
        scores = p.copy() if reference is None else _class_zero(reference)
        design = _features(self.dataset, scores, d, aux, mask)
        if folds is None:
            model = self.model if reference is None else self._logistic(design, target, moderate)
            scores[moderate] = self._project(scores[moderate], design[moderate], model)
        else:
            folds = np.asarray(folds)
            for fold in np.unique(folds[moderate]):
                train = moderate & (folds != fold)
                valid = moderate & (folds == fold)
                model = self._logistic(design, target, train)
                scores[valid] = self._project(scores[valid], design[valid], model)
        self.maps = []
        for rows, setting in zip((moderate, severe), self.settings):
            kind, penalty, fraction, repeats = setting
            coef = _fit_map(scores[rows], target[rows], aux[rows, -1], kind, penalty, repeats)
            self.maps.append((kind, coef, fraction))
        return self

    def predict(self, raw, direct, aux, mask, rate):
        mask = np.asarray(mask, dtype=bool)
        rate = np.asarray(rate)
        p = _class_zero(raw)
        eligible = mask.any(axis=1) & (p != 0.5)
        moderate = eligible & np.isin(rate, (30, 50))
        severe = eligible & (rate == 70)
        if moderate.any():
            design = _features(self.dataset, p, _class_zero(direct), aux, mask)
            p[moderate] = self._project(p[moderate], design[moderate], self.model)
        result = np.array(raw, dtype=float, copy=True)
        for rows, (kind, coef, fraction) in zip((moderate, severe), self.maps):
            rows = rows & (np.abs(p - aux[:, -1]) >= 1e-10)
            side, left, right, u = _segments(p[rows], aux[rows, -1])
            mapped = left + _warp(u, coef[side], kind) * (right - left)
            p[rows] += fraction * (mapped - p[rows])
        use = moderate | severe
        result[use] = np.column_stack((p[use], 1 - p[use]))
        return result
