# TopoMHG

**Topology-aware multiscale hypergraph learning for incomplete multi-omics integration**

TopoMHG predicts disease classes from any subset of mRNA, DNA methylation (DNAm) and miRNA. The direct branch classifies the observed assays. The hypergraph branch queries a frozen reference bank built from training patients. A query with no observed assay receives the training class prior.

## Installation

Use Python 3.11 or 3.12. Run the commands from the repository root. CPU is the default device. A CUDA-enabled PyTorch installation also supports `--device cuda`.

```bash
python -m pip install -r requirements.txt
```

## Input layout

Supply the original train/test files locally. The loader preserves row order and zero-based class IDs. The repository contains source code only.

| Cohort | Train / test | Classes | Input under `DATA/` |
| --- | ---: | ---: | --- |
| ROSMAP | 245 / 106 | 2 | `ROSMAP/data.pt` |
| BRCA | 612 / 263 | 5 | `BRCA/data.zip.001` or extracted `BRCA/data.pt` |
| LUAD | 259 / 112 | 2 | `in-house data/LUAD/luad_{train,test}.csv` |
| THCA | 320 / 138 | 2 | `in-house data/THCA/thca_{train,test}.csv` |
| UCEC | 248 / 107 | 2 | `in-house data/UCEC/ucec_{train,test}.csv` |
| LGG | 357 / 153 | 2 | `LGG/mogo-lgg2000-{tr,te}.csv` |

Use the [GREMI release](https://github.com/Yaolab-fantastic/GREMI/tree/46e918856a4a059c261aff11934320adb526e8b9) for the first five cohorts. The headerless combined CSVs have an index column, three feature blocks and a final class column. LGG requires the separate published grade II/III split with 2,000, 2,000 and 548 features. Obtain those matrices from the data providers.

The loader also accepts [MOGONET](https://github.com/txWang/MOGONET/tree/32d9066b7fe289b3f7cdb496a5668834079c274c) format under `DATA/<cohort>/`. Supply `1_tr.csv`, `2_tr.csv`, `3_tr.csv`, `labels_tr.csv` and the corresponding `_te.csv` files. Use headerless matrices without index columns. For ROSMAP and BRCA the benchmark uses the GREMI tensors, which take precedence over CSVs and can differ in rounding.

## Evaluation

Start with one cohort and one seed.

```bash
python -m topomhg.benchmark --data DATA --cohorts ROSMAP --seeds 139 --out runs/rosmap
```

Evaluate the six cohorts with all six comparators and paired confidence intervals.

```bash
python -m topomhg.benchmark --data DATA --methods ph lr hemis embracenet bwm magnet deepimv --bootstrap 5000 --out runs/comparison
```

Run the branch and hypergraph ablations. Repeat with independently selected multiscale fusion weights.

```bash
python -m topomhg.benchmark --data DATA --methods ph direct ph_only knn_only single knn sham merge h0 --bootstrap 5000 --out runs/ablation
python -m topomhg.benchmark --data DATA --methods ph direct single knn sham merge h0 --tune-weights --bootstrap 5000 --out runs/weight_cv
```

| Method | Reference structure and prediction |
| --- | --- |
| `ph` | TopoMHG with H₀ merge ordering and H₀/H₁ persistence descriptors |
| `direct` | Selected direct classifier alone |
| `ph_only`, `knn_only` | Multiscale graph branch alone |
| `single` | Single-scale reference with eight members per hyperedge |
| `knn` | Matched multiscale nearest neighbors with geometric descriptors |
| `sham` | Randomized membership and shuffled persistence descriptors |
| `merge` | H₀ merge ordering with geometric descriptors |
| `h0` | H₀ merge ordering and H₀ summaries with geometric features |

### Training and selection

- In each training fold, 30% of patient–assay entries are hidden with at least one assay retained per row. Each assay uses up to 200 nonconstant features ranked by variance and standardized on visible training rows.
- [The multiscale branch](topomhg/graph.py) builds 12 anchors per space in three assay spaces and one joint space. Within each 32-patient pool, H₀ merge thresholds define nested hyperedges of size 4, 8 and 16. Six local persistence summaries modulate top-three attachment and message passing. Scale attention and the coarse-minus-fine contrast refine the observed embeddings. Decoders estimate missing embeddings before reliability-weighted fusion. AdamW trains the branch for 60 full-batch updates.
- [The direct branch](topomhg/direct.py) offers eight per-assay ensembles and four subset-kernel SVMs. By default, [the cohort settings](topomhg/model.py) use the selected head and a fixed graph weight of 0.25 for LUAD and 0.10 elsewhere. `--select-head` repeats the original five-fold selection over 12 heads and three weights with the single-scale reference. The objective averages pooled validation macro-F1 under absent DNAm and nonempty 30% masking.
- `--tune-weights` independently selects multiscale weights from 0.05, 0.10, 0.15, 0.25, 0.35 and 0.50 using training out-of-fold predictions over three rates and five seeds. The direct head stays fixed.
- [Class-preserving calibration](topomhg/calibration.py) uses training out-of-fold predictions for LUAD and UCEC. The logistic adjustment at 30% and 50% uses assay evidence and branch scores. Interval maps use the single-scale reference predictions, with a separate adjustment at 70%. Fixed panels and empty profiles bypass calibration. Use `--no-calibration` for the raw mixture.
- [Comparator implementations](topomhg/baselines.py) include late-fusion logistic regression, tabular HeMIS, EmbraceNet, pattern-specific BWM, inductive MAGNET and DeepIMV. HeMIS, EmbraceNet and BWM each use a 36-configuration search with the same two-condition five-fold objective.

### Outputs and estimates

`by_seed.csv` and `summary.csv` report accuracy, macro-F1, macro-AUROC, macro-average precision, multiclass Brier score and 10-bin expected calibration error. The `mean` rows weight cohorts equally within each seed. The summary reports means and sample standard deviations over seeds. Per-cohort JSON files record the chosen settings.

The five seeds (139, 263, 571, 809, 1061) reuse the published train/test split. Test masks at 30%, 50% and 70% are nested within seed and can hide all assays. The evaluation includes all seven nonempty fixed panels, an additional nonempty 30% mask, and separate all-record and nonempty summaries.

BRCA uses all 263 test records for the primary comparison. Identical three-assay training profiles share a validation fold. Sensitivity summaries exclude exact training matches, then remove discordant-label groups and keep one row per remaining profile. These filters operate on test predictions without refitting.

`--bootstrap 5000` writes `contrasts.csv` with paired macro-F1 differences in score units, pointwise percentile intervals and Bonferroni simultaneous intervals. Sampling is stratified by cohort and class, retaining each sampled row across methods, seeds and missing rates.

## Prediction API

```python
from topomhg import TopoMHG
from topomhg.data import load_cohort, query_masks, training_mask
from topomhg.model import PAPER

cohort = "ROSMAP"
(X, y), (Q, _) = load_cohort("DATA", cohort)
model = TopoMHG(*PAPER[cohort], seed=139).fit(X, training_mask(len(y)), y)
mask = query_masks(len(Q[0]), cohort, 139)["random50"]
probabilities = model.predict_proba(Q, mask)
```

The API returns the raw convex mixture. Each input contains three matrices in mRNA, DNAm, miRNA order and a Boolean availability mask with three columns. The benchmark adds the optional cohort-specific calibration step.

## Interpretation

```bash
python -m topomhg.interpret --data DATA --cohort ROSMAP --out runs/interpret/ROSMAP
python -m topomhg.annotate --importance runs/interpret/ROSMAP/importance.csv --mapping features.csv --go GO_Biological_Process_2023.gmt --kegg KEGG_2021_Human.gmt --out runs/interpret/ROSMAP
```

Single-scale refits produce measured and reconstructed gate shares, training hyperedge purity and held-out silhouette coefficients. Direct-branch importance is the change in out-of-fold Brier score after feature permutation among fully observed training records.

For gene annotation, supply a CSV with `cohort,assay,column,gene` and local [Enrichr](https://maayanlab.cloud/Enrichr/#libraries) GMT libraries. Use `mRNA` or `DNAm` and zero-based column indices within the original assay. Each cohort and assay defines a background of distinct mapped genes. For each gene, a matched term containing K of N background genes has single-gene probability K/N. Benjamini–Hochberg correction is applied over matched terms for that gene within its assay and library. The outputs include all matches and the subset with within-gene q below 0.05.
