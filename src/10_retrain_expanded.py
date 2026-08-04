"""
10_retrain_expanded.py
Retrain the meta-classifier with the expanded feature set and quantify, on the
ORTHOGONAL Findlay SGE metric (not the circular ClinVar one), whether the new
features actually help.

Expanded features = original(REVEL,CADD,PolyPhen,SIFT,gnomAD x3)
                    + phyloP100 + phastCons100 + esm_llr + am_pathogenicity

Reports:
  - individual tools (incl. ESM, AlphaMissense) vs SGE
  - meta-model ablation: original -> +conservation -> +ESM -> +AlphaMissense -> all
    evaluated by AUROC vs SGE on all / VUS-only / tool-disagreement subsets
Outputs: results/expanded_functional_comparison.csv
         results/brca1_vus_predictions_v2.csv
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"; R = ROOT / "results"

m = pd.read_csv(P / "brca1_matrix.csv")
m = m.merge(pd.read_csv(P / "brca1_conservation.csv"), on="pos", how="left")
m = m.merge(pd.read_csv(P / "brca1_esm.csv"), on=["pos", "ref", "alt"], how="left")

# AlphaMissense (optional)
am_path = P / "alphamissense_brca1.tsv"
HAS_AM = am_path.exists() and am_path.stat().st_size > 0
if HAS_AM:
    # sliced file has no header row; columns are the AlphaMissense standard order
    am = pd.read_csv(am_path, sep="\t", header=None, comment="#",
                     names=["chrom_am", "pos", "ref", "alt", "genome", "uniprot",
                            "transcript", "protein_variant", "alphamissense", "am_class"])
    am = am[["pos", "ref", "alt", "alphamissense"]].dropna(subset=["alphamissense"])
    am = am.drop_duplicates(["pos", "ref", "alt"])
    m = m.merge(am, on=["pos", "ref", "alt"], how="left")
    print(f"AlphaMissense merged: {m['alphamissense'].notna().sum()} variants")
else:
    print("AlphaMissense not available; skipping that feature.")

BASE = ["revel_score", "cadd_phred", "polyphen_score", "sift_damaging",
        "gnomad_af", "gnomad_popmax_af", "gnomad_hom"]
CONS = ["phyloP100", "phastCons100"]
ESM = ["esm_llr"]
AM = ["alphamissense"] if HAS_AM else []

def prep(df, cols):
    Xf = df[cols].copy()
    for c in ["gnomad_af", "gnomad_popmax_af"]:
        if c in Xf: Xf[c] = np.log10(Xf[c].clip(lower=1e-8))
    if "gnomad_hom" in Xf: Xf["gnomad_hom"] = np.log10(Xf["gnomad_hom"].clip(lower=0) + 1)
    return Xf.to_numpy()

def make():
    b = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
        l2_regularization=1.0, min_samples_leaf=10, random_state=42)
    return CalibratedClassifierCV(b, method="sigmoid", cv=5)

# ---------------------------------------------- Findlay SGE truth (from step 06)
rev = pd.read_csv(P / "revel_brca1.csv").dropna(subset=["grch38_pos"])
lift = {(int(r.hg19_pos), r.ref, r.alt): int(r.grch38_pos)
        for r in rev.itertuples() if pd.notna(r.hg19_pos)}
fd = pd.read_csv(ROOT / "data" / "raw" / "findlay_suppTable1.csv", skiprows=2, low_memory=False)
fd = fd.rename(columns={"position (hg19)": "hg19_pos", "reference": "ref", "alt": "alt",
                        "function.score.mean": "func_score", "func.class": "func_class"})
fd = fd[fd["chromosome"].astype(str).str.replace("chr", "") == "17"].copy()
fd["hg19_pos"] = pd.to_numeric(fd["hg19_pos"], errors="coerce")
fd = fd.dropna(subset=["hg19_pos", "func_score"])
fd["pos"] = fd.apply(lambda r: lift.get((int(r.hg19_pos), r.ref, r.alt)), axis=1)
fd = fd.dropna(subset=["pos"]); fd["pos"] = fd["pos"].astype(int)
fd["sge_lof"] = fd["func_class"].map(lambda c: 1 if "LOF" in str(c).upper()
                                     else (0 if "FUNC" in str(c).upper() else np.nan))

train = m[(m["review_stars"] >= 2) & m["label"].isin(["pathogenic", "benign"])].copy()
ytr = (train["label"] == "pathogenic").astype(int).to_numpy()

# ---- evaluate a feature set: fit on ClinVar clean labels, score SGE variants ----
val = m.merge(fd[["pos", "ref", "alt", "func_score", "sge_lof"]], on=["pos", "ref", "alt"], how="inner")
valb = val.dropna(subset=["sge_lof"]).copy()
yb = valb["sge_lof"].astype(int).to_numpy()
vus_mask = (valb["label"] == "vus").to_numpy()
dis_mask = ((valb["revel_score"] >= 0.5).to_numpy() != (valb["cadd_phred"] >= 20).to_numpy())

def auc_on(scores, mask):
    yy, ss = yb[mask], scores[mask]
    ok = ~np.isnan(ss)
    return roc_auc_score(yy[ok], ss[ok]) if len(np.unique(yy[ok])) == 2 else np.nan

rows = []
# individual tools (incl new ones)
TOOLS = {"REVEL": "revel_score", "CADD": "cadd_phred", "PolyPhen-2": "polyphen_score",
         "SIFT": "sift_damaging", "phyloP100": "phyloP100", "ESM-2 (LLR)": "esm_llr"}
if HAS_AM: TOOLS["AlphaMissense"] = "alphamissense"
for name, col in TOOLS.items():
    s = valb[col].to_numpy().astype(float)
    s = -s if col == "esm_llr" else s   # ESM: lower LLR = more damaging -> flip
    rows.append({"model": name, "type": "tool",
                 "auroc_all": auc_on(s, np.ones(len(yb), bool)),
                 "auroc_VUS": auc_on(s, vus_mask),
                 "auroc_disagree": auc_on(s, dis_mask)})

# meta-model ablation
SETS = [("meta: original", BASE), ("meta: +conservation", BASE + CONS),
        ("meta: +ESM", BASE + CONS + ESM), ("meta: +AlphaMissense (all)", BASE + CONS + ESM + AM)]
for name, cols in SETS:
    mdl = make().fit(prep(train, cols), ytr)
    s = mdl.predict_proba(prep(valb, cols))[:, 1]
    rows.append({"model": name, "type": "meta",
                 "auroc_all": auc_on(s, np.ones(len(yb), bool)),
                 "auroc_VUS": auc_on(s, vus_mask),
                 "auroc_disagree": auc_on(s, dis_mask)})

comp = pd.DataFrame(rows)
comp.to_csv(R / "expanded_functional_comparison.csv", index=False)
pd.set_option("display.width", 200)
print(f"\n=== AUROC vs Findlay SGE (honest metric) | n_all={len(yb)}, "
      f"n_VUS={vus_mask.sum()}, n_disagree={dis_mask.sum()} ===")
print(comp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ---- ClinVar cross-validated AUROC for the full expanded model (for reference) ----
full = BASE + CONS + ESM + AM
aucs = []
for r in range(20):
    skf = StratifiedKFold(5, shuffle=True, random_state=r)
    oof = cross_val_predict(make(), prep(train, full), ytr, cv=skf, method="predict_proba")[:, 1]
    aucs.append(roc_auc_score(ytr, oof))
print(f"\nExpanded model ClinVar CV AUROC: {np.mean(aucs):.3f} "
      f"[{np.percentile(aucs,2.5):.3f}-{np.percentile(aucs,97.5):.3f}]")

# ---- final expanded model -> rescore all VUS ----
final = make().fit(prep(train, full), ytr)
vus = m[m["label"] == "vus"].copy()
vus["path_prob_v2"] = final.predict_proba(prep(vus, full))[:, 1]
keep = ["variation_id", "hgvs_g", "pos", "ref", "alt", "path_prob_v2",
        "revel_score", "cadd_phred", "esm_llr"] + (["alphamissense"] if HAS_AM else []) + ["phyloP100"]
vus[keep].sort_values("path_prob_v2", ascending=False).to_csv(R / "brca1_vus_predictions_v2.csv", index=False)
print(f"\nRescored {len(vus)} VUS with expanded model -> results/brca1_vus_predictions_v2.csv")
