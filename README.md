# Functional, Leakage-Free Benchmarking of Computational Predictors for BRCA1 Missense VUS

Analysis code and processed data for a study evaluating seven computational variant-effect
predictors and a calibrated gradient-boosted meta-classifier for reclassifying **BRCA1 missense
variants of uncertain significance (VUS)**, benchmarked against **two multiplexed functional
assays** rather than against the clinical databases that trained them. Both assays are
independent of ClinVar and of the predictors, though not fully of each other — see Limitations.

Author: Rishik Kondadadi, Eastview High School, Apple Valley, MN, USA.
Submitted to the AMIA High School Scholars Symposium.

## Headline result

Near-ceiling ClinVar accuracy is circular and does not survive functional benchmarking. After
removing 177 training variants that leaked into the evaluation set, performance on VUS falls
substantially, the deep-learning advantage is **assay-dependent**, and no tool is reliably
accurate on VUS across both assays.

AUROC:

| Predictor | ClinVar CV | SGE all | SGE VUS | HDR VUS |
|---|---|---|---|---|
| Meta-classifier | 0.994 | 0.880 | 0.785 | 0.594 |
| AlphaMissense | 0.961 | 0.887 | 0.798 | 0.616 |
| ESM-2 | 0.954 | 0.848 | 0.794 | 0.676 |
| REVEL | 0.914 | 0.837 | 0.690 | 0.544 |
| CADD | 0.958 | 0.801 | 0.698 | 0.628 |

Released VUS probabilities are calibrated against ClinVar (Brier 0.027) but **not** against
functional truth (Brier 0.211), so they should be read as ranks, not risks.

## Data sources

All public. Most are queried live; versions are pinned in the manuscript.

| Source | Contribution | Access |
|---|---|---|
| ClinVar VCF GRCh38 (2026-07-20) | 6,350 BRCA1 missense SNVs; 359 clean >=2-star labels; 1,904 VUS | download |
| gnomAD v4 | allele frequencies, homozygote counts | GraphQL API |
| CADD v1.7 | PHRED deleteriousness | remote tabix |
| REVEL v1.3 | ensemble score; also the hg19<->GRCh38 liftover map | download |
| Ensembl VEP REST | SIFT, PolyPhen-2, protein position/aa change (MANE `ENST00000357654`) | REST API |
| UCSC bigWig | phyloP100way, phastCons100way | pyBigWig remote |
| ESM-2 650M | zero-shot log-likelihood ratio over BRCA1 (UniProt P38398) | local torch |
| AlphaMissense hg38 | am_pathogenicity | download + tabix |
| Findlay et al. 2018 SGE | primary functional ground truth (cell fitness) | dms-view mirror |
| Starita et al. 2018 HDR | second assay, different endpoint (DNA-repair reporter) | MaveDB `urn:mavedb:00000081-a-2` |

## Repository layout

```
src/         numbered pipeline scripts, run in order
data/        processed feature tables (large raw downloads are gitignored)
results/     every analysis output as CSV
docs/        manuscript (LaTeX + PDF), figures, AMIA HSSP submission
```

## Pipeline

Run in order from the project root:

```
01_parse_clinvar.py          ClinVar VCF -> labeled BRCA1 missense table
02_fetch_features.py         gnomAD (GraphQL) + CADD (tabix)
03_fetch_vep.py              SIFT + PolyPhen-2 (VEP batch POST)
04_assemble_matrix.py        merge -> data/processed/brca1_matrix.csv
05_train_model.py            calibrated meta-model + VUS predictions
06_functional_validation.py  first pass vs Findlay SGE
07_add_conservation.py       phyloP / phastCons
08_fetch_protein.py          protein position + aa change; UniProt sequence
09_esm_score.py              ESM-2 zero-shot LLR (slow)
10_retrain_expanded.py       11-feature model + cumulative ablation
11_figures.py                figures -> docs/figures/
12_revised_eval.py           leakage-free evaluation, AUPRC, LR baseline
13_robust_stats.py           cluster bootstrap, TOST, operating point
14_external_validation.py    Starita HDR external assay
15_feature_importance.py     permutation importance (in-sample; see caveats)
16_calibration_curves.py     per-predictor calibration vs SGE
17_hdr_significance.py       cluster-bootstrap CIs for the HDR comparisons
18_region_confound.py        is HDR non-replication explained by protein region?
19_multiplicity.py           Bonferroni check on the headline contrasts
```

## Reproducing

```bash
python3 -m venv .venv
./.venv/bin/pip install pandas numpy scikit-learn scipy matplotlib torch transformers openpyxl pyBigWig requests
./.venv/bin/python src/01_parse_clinvar.py   # then 02, 03, ... in order
```

`data/processed/brca1_matrix.csv` is the frozen feature matrix; scripts `10`-`19` reproduce every
number and figure in the manuscript from it without re-querying the live APIs. Scripts `01`-`09`
depend on external services and may drift as those databases are updated.

## Limitations

Stated in full in the manuscript, and deliberately not softened here: this is a single-gene,
confirmatory study; the functionally validated subset is enriched and not representative of the
1,904 released predictions (most are extrapolation); predictors' own training data overlap the
evaluation set (type-1 circularity), and the single-gene design means every predictor has seen other
BRCA1 variants in training (type-2); gnomAD frequencies feed both features and ClinVar labels;
the ClinGen BRCA1 panel already uses SGE evidence; excluding intermediate-function variants
inflates AUROC; and the two functional assays share two authors and a department, so they are
not an arms-length replication of each other.

## License

Code released under the MIT License. Underlying data remain subject to the terms of their
respective sources.
