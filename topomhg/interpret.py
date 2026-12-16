import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from .data import (
    ASSAYS, COHORTS, PANELS, RATES, SEEDS, Preprocessor, folds, load_cohort,
    query_masks, training_mask,
)
from .direct import DirectBranch
from .graph import GraphBranch
from .model import PAPER


def graph_diagnostics(cohort, train, test, seeds, device, out):
    X, y = train
    Q, labels = test
    mask = training_mask(len(y))
    prep = Preprocessor().fit(X, mask)
    views = prep.transform(X, mask)
    shares, purity, silhouettes = [], [], []
    for seed in seeds:
        graph = GraphBranch(seed, mode="single", device=device).fit(views, mask, y)
        edges = graph.model.graph.members[:, 0].cpu().numpy()
        for space, members in zip((*ASSAYS, "joint"), edges):
            fractions = [np.bincount(y[edge]).max() / len(edge) for edge in members]
            purity.append((cohort, seed, space, len(members), np.mean(fractions)))
        masks = query_masks(len(labels), cohort, seed)
        for rate in RATES:
            seen = masks[f"random{rate}"]
            gates = graph.explain(prep.transform(Q, seen), seen)["gates"]
            valid = seen.any(axis=1)
            measured = (gates * seen).sum(axis=1)[valid]
            reconstructed = (gates * ~seen).sum(axis=1)[valid]
            shares.append((cohort, seed, rate, valid.sum(), measured.mean(), reconstructed.mean()))
        for j, name in enumerate(("mrna_only", "dnam_only", "mirna_only")):
            seen = masks[name]
            states = graph.explain(prep.transform(Q, seen), seen)
            for stage in ("encoded", "refined", "fused"):
                values = states[stage] if stage == "fused" else states[stage][:, j]
                score = silhouette_score(values, labels, metric="euclidean")
                silhouettes.append((cohort, seed, name, stage, score))
    for name, records, fields in (
        ("gate_shares", shares, ["rate", "n_nonempty", "measured", "reconstructed"]),
        ("edge_purity", purity, ["space", "n_edges", "purity"]),
        ("silhouettes", silhouettes, ["panel", "stage", "silhouette"]),
    ):
        table = pd.DataFrame(records, columns=["cohort", "seed", *fields])
        table.to_csv(out / f"{name}.csv", index=False)


def _permutation_effects(model, head, query, target, assay, orders):
    n = len(target)
    observed = {
        panel: np.tile(np.asarray(bits, dtype=bool), (n, 1))
        for panel, bits in PANELS.items() if bits[assay]
    }
    reference = {}
    for panel, mask in observed.items():
        p = model.predict(query, mask)[head]
        reference[panel] = np.square(p - target).sum()
    for start in range(0, len(orders), 12):
        columns = np.arange(start, min(start + 12, len(orders)))
        batch = len(columns)
        altered = [np.tile(v, (batch, 1)) for v in query]
        block = altered[assay].reshape(batch, n, -1)
        block[np.arange(batch), :, columns] = query[assay][orders[columns], columns[:, None]]
        for panel, mask in observed.items():
            p = model.predict(altered, np.tile(mask, (batch, 1)))[head].reshape(batch, n, -1)
            changes = np.square(p - target).sum(axis=(1, 2)) - reference[panel]
            yield panel, columns, changes


def direct_importance(cohort, train, seeds, out):
    X, y = train
    head, _ = PAPER[cohort]
    visible = training_mask(len(y))
    retained = Preprocessor().fit(X, visible).columns
    totals = {
        (panel, j): np.zeros((len(seeds), X[j].shape[1]))
        for panel, bits in PANELS.items() for j, included in enumerate(bits) if included
    }
    n_oof = 0
    for fold, (fit, valid) in enumerate(folds(X, y), 1):
        valid = valid[visible[valid].all(axis=1)]
        if len(valid) < 2:
            raise ValueError("Each validation fold needs at least two fully observed rows.")
        n_oof += len(valid)
        raw, mask = [v[fit] for v in X], visible[fit]
        prep = Preprocessor().fit(raw, mask)
        views = prep.transform(raw, mask)
        query = prep.transform([v[valid] for v in X], visible[valid])
        target = np.eye(len(np.unique(y)))[y[valid]]
        model = None
        for i, seed in enumerate(seeds):
            if model is None or model.kernel is None:
                model = DirectBranch(seed + 100 * fold).fit(views, mask, y[fit], names=[head])
            for j, columns in enumerate(prep.columns):
                rng = np.random.default_rng([3291, COHORTS.index(cohort), fold, seed, j])
                orders = np.stack([rng.permutation(len(valid)) for _ in columns])
                for panel, ix, changes in _permutation_effects(model, head, query, target, j, orders):
                    totals[panel, j][i, columns[ix]] += changes
    rows = []
    for (panel, j), change in totals.items():
        for i, seed in enumerate(seeds):
            rows.append(pd.DataFrame(dict(
                cohort=cohort, assay=ASSAYS[j], panel=panel, column=retained[j],
                n_oof=n_oof, seed=seed, delta_brier=change[i, retained[j]] / n_oof,
            )))
    values = pd.concat(rows, ignore_index=True)
    values.to_csv(out / "importance_by_seed.csv", index=False)
    keys = ["cohort", "assay", "panel"]
    scores = values.groupby(keys + ["column", "n_oof"], as_index=False).agg(
        delta_brier_mean=("delta_brier", "mean"), delta_brier_sd=("delta_brier", "std")
    )
    scores = scores.sort_values(["delta_brier_mean", "column"], ascending=[False, True])
    scores["rank"] = scores.groupby(keys).cumcount() + 1
    scores.sort_values(keys + ["rank"]).to_csv(out / "importance.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Single-scale diagnostics and direct feature importance")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cohort", required=True, choices=COHORTS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--part", choices=("all", "graph", "direct"), default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, test = load_cohort(args.data, args.cohort)
    if args.part in ("graph", "all"):
        graph_diagnostics(args.cohort, train, test, args.seeds, args.device, args.out)
    if args.part in ("direct", "all"):
        direct_importance(args.cohort, train, args.seeds, args.out)


if __name__ == "__main__":
    main()
