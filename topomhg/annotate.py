import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
from scipy.stats import false_discovery_control


def read_gmt(path):
    library = defaultdict(set)
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 3 or not fields[0].strip():
                raise ValueError(f"Invalid GMT record on line {number} of {path.name}")
            library[fields[0].strip()].update(g.strip() for g in fields[2:] if g.strip())
    return library


def gene_ranks(importance, mapping):
    keys = ["cohort", "assay", "column"]
    scores = pd.read_csv(importance, usecols=keys + ["panel", "rank", "delta_brier_mean"])
    genes = pd.read_csv(mapping, usecols=keys + ["gene"], dtype={"gene": str}, keep_default_na=False)
    genes["gene"] = genes["gene"].str.strip()
    genes = genes.loc[genes.gene.ne("")].drop_duplicates()
    selected = scores.loc[scores.assay.isin(["mRNA", "DNAm"])]
    mapped = selected.merge(genes, on=keys, how="inner")
    groups = ["cohort", "assay"]
    if set(selected.groupby(groups).groups) != set(mapped.groupby(groups).groups):
        raise ValueError("Supply gene mappings for each cohort and assay in the feature rankings.")
    ordered = mapped.sort_values(["rank", "delta_brier_mean", "column"], ascending=[True, False, True])
    return ordered.drop_duplicates(groups + ["gene"])


def annotate(ranks, libraries):
    rows = []
    for (cohort, assay), block in ranks.groupby(["cohort", "assay"]):
        background = set(block.gene)
        n = len(background)
        if n < 2:
            raise ValueError(f"At least two mapped genes are required for {cohort} {assay}.")
        for library, terms in libraries.items():
            hits = defaultdict(list)
            for term, genes in terms.items():
                overlap = background.intersection(genes)
                if 0 < len(overlap) < n:
                    for gene in overlap:
                        hits[gene].append((term, len(overlap)))
            for feature in block.itertuples(index=False):
                matched = hits[feature.gene]
                if not matched:
                    continue
                p = [k / n for _, k in matched]
                q = false_discovery_control(p, method="bh")
                for (term, k), raw, adjusted in zip(matched, p, q):
                    rows.append((
                        cohort, assay, feature.gene, feature.column, feature.panel, feature.rank,
                        library, term, n, k, len(matched), raw, adjusted,
                    ))
    columns = [
        "cohort", "assay", "gene", "column", "best_panel", "best_rank",
        "library", "term", "N", "K", "n_hit_terms", "p_single", "q_within_gene",
    ]
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["cohort", "assay", "library", "best_rank", "gene", "q_within_gene", "term"]
    )


def main():
    parser = argparse.ArgumentParser(description="GO BP and KEGG single-gene annotation")
    parser.add_argument("--importance", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True,
                        help="CSV with cohort, assay, zero-based column and gene, one mapping per row")
    parser.add_argument("--go", type=Path, required=True)
    parser.add_argument("--kegg", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ranks = gene_ranks(args.importance, args.mapping)
    rows = annotate(ranks, {"GO_BP": read_gmt(args.go), "KEGG": read_gmt(args.kegg)})
    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out / "annotations.csv", index=False)
    rows.loc[rows.q_within_gene < 0.05].to_csv(args.out / "annotations_q005.csv", index=False)


if __name__ == "__main__":
    main()
