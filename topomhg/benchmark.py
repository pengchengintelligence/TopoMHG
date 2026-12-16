import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .baselines import Baseline
from .calibration import auxiliary
from .data import COHORTS, RATES, SEEDS, Preprocessor, brca_subsets, load_cohort, query_masks, training_mask
from .direct import DirectBranch
from .graph import MODES, GraphBranch
from .metrics import METRICS, bootstrap, score
from .model import BASELINES, BRANCHES, combine, fit_fusion, select_models, stack_queries


METHODS = (*MODES, *BRANCHES, *BASELINES)


def predict_panels(cohort, train, Q, seed, methods, device, head, params, weights, maps):
    X, y = train
    mask = training_mask(len(y))
    prep = Preprocessor().fit(X, mask)
    x = prep.transform(X, mask)
    n = len(Q[0])
    panels = query_masks(n, cohort, seed)
    q, seen = stack_queries(prep, Q, list(panels.values()))
    prior = np.bincount(y) / len(y)
    predictions = {}
    if weights or "direct" in methods:
        learner = DirectBranch(seed).fit(x, mask, y, names=[head])
        direct = learner.predict(q, seen)[head]
        if "direct" in methods:
            predictions["direct"] = direct
    if maps:
        rate = np.repeat([int(k[6:]) if k.startswith("random") else 0 for k in panels], n)
        features = auxiliary(x, mask, y, q, seen)
    for mode in MODES:
        if mode not in weights and mode + "_only" not in methods:
            continue
        graph = GraphBranch(seed, mode, device).fit(x, mask, y)
        p = graph.predict(q, seen)
        if mode + "_only" in methods:
            predictions[mode + "_only"] = p
        if mode in weights:
            fused = combine(direct, p, weights[mode])
            if mode in maps:
                fused = maps[mode].predict(fused, direct, features, seen, rate)
            predictions[mode] = fused
    ids = [f"PAT{len(y) + i + 1}" if cohort == "LGG" else f"{cohort}_test_{i:04d}" for i in range(n)]
    for method, config in params.items():
        learner = Baseline(method, config, seed, device).fit(x, mask, y)
        predictions[method] = learner.predict(q, seen, ids=np.tile(ids, len(panels)))
    for method in methods:
        p = predictions[method]
        p[~seen.any(axis=1)] = prior
        predictions[method] = p.reshape(len(panels), n, len(prior))
    return panels, predictions


def evaluate(cohort, args, rows):
    train, (Q, target) = load_cohort(args.data, cohort)
    X, y = train
    choice, params = select_models(X, y, cohort, args.methods, args.device, args.select_head)
    weights, maps = fit_fusion(X, y, cohort, choice, args.methods, args.device,
                               args.tune_weights, not args.no_calibration)
    settings = dict(head=choice[0], alpha=weights, calibration=list(maps), baselines=params,
                    seeds=args.seeds, select_head=args.select_head, tune_weights=args.tune_weights)
    (args.out / f"{cohort}.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    subsets = {"official": np.arange(len(target))}
    if cohort == "BRCA":
        subsets.update(brca_subsets(X, Q, target))
    labels = {m: [] for m in args.methods}
    for seed in args.seeds:
        print(f"{cohort}  seed {seed}", flush=True)
        panels, p = predict_panels(cohort, train, Q, seed, args.methods, args.device,
                                  choice[0], params, weights, maps)
        for method, matrix in p.items():
            labels[method].append(matrix[:len(RATES)].argmax(-1))
            for (scenario, seen), prob in zip(panels.items(), matrix):
                for subset, idx in subsets.items():
                    valid = idx[seen[idx].any(axis=1)]
                    for population, use in (("all", idx), ("nonempty", valid)):
                        rows.append(dict(cohort=cohort, seed=seed, method=method,
                                         scenario=scenario, subset=subset, population=population,
                                         n=len(use), **score(target[use], prob[use])))
    return target, {m: np.stack(v) for m, v in labels.items()}


def summarize(rows, output):
    raw = pd.DataFrame(rows)
    keys = ["scenario", "population", "method", "subset"]
    metrics = list(METRICS)
    tables = [raw]
    for subset in raw["subset"].unique():
        keep = raw["subset"].eq(subset) | raw["cohort"].ne("BRCA")
        frame = raw.loc[keep].assign(subset=subset)
        groups = frame.groupby(keys + ["seed"])
        means = groups[metrics].mean().where(groups[metrics].count() == raw["cohort"].nunique())
        means["n"] = groups.n.sum()
        tables.append(means.reset_index().assign(cohort="mean"))
    scores = pd.concat(tables, ignore_index=True)
    scores.to_csv(output / "by_seed.csv", index=False)
    summary = scores.groupby(["cohort", *keys])[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(output / "summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Evaluate TopoMHG on the original cohort splits")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=COHORTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["ph"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--select-head", action="store_true")
    parser.add_argument("--tune-weights", action="store_true")
    parser.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="DRAWS")
    args = parser.parse_args()
    if args.bootstrap and ("ph" not in args.methods or len(args.methods) < 2):
        parser.error("Bootstrap contrasts require ph and at least one comparator.")
    for names in (args.seeds, args.methods, args.cohorts):
        if len(names) != len(set(names)):
            parser.error("Seeds, methods and cohorts must be unique.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    with threadpool_limits(limits=1):
        predictions = {cohort: evaluate(cohort, args, rows) for cohort in args.cohorts}
        summarize(rows, args.out)
        if args.bootstrap:
            intervals = bootstrap(predictions, draws=args.bootstrap)
            intervals.to_csv(args.out / "contrasts.csv", index=False)


if __name__ == "__main__":
    main()
