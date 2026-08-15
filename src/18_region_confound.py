"""
18_region_confound.py
Does PROTEIN REGION, rather than assay mechanism, explain why the SGE ranking
fails to replicate on the Starita HDR assay?

Motivation: the two assays do not interrogate the same part of BRCA1. The HDR
data cover only residues 2-302 (the RING domain), whereas the SGE-evaluable set
spans 2-1855 and is dominated by the C-terminal BRCT region (median residue
~1694). Only ~381 variants are measured by both. A naive reading of the
non-replication as "different assay mechanisms disagree" is therefore
confounded with "different protein domains were tested".

This script controls for that by re-scoring the SGE benchmark restricted to the
HDR-covered region and comparing against the unrestricted and complementary
sets. If the SGE numbers collapse to HDR-like values on the RING subset, region
explains the discrepancy; if they stay high, the assay itself does.

Output: results/region_confound.csv
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
R = ROOT / "results"

RING_MAX = 302          # last residue covered by the Starita HDR assay
FULL = ["revel_score","cadd_phred","polyphen_score","sift_damaging","gnomad_af",
        "gnomad_popmax_af","gnomad_hom","phyloP100","phastCons100","esm_llr","alphamissense"]
PRED = {"Meta-classifier":"meta", "AlphaMissense":"alphamissense", "ESM-2":"esm_neg",
        "REVEL":"revel_score", "CADD":"cadd_phred"}

# ------------------------------------------------------------------ features
m = (pd.read_csv(P/"brca1_matrix.csv")
       .merge(pd.read_csv(P/"brca1_conservation.csv"), on="pos", how="left")
       .merge(pd.read_csv(P/"brca1_esm.csv"), on=["pos","ref","alt"], how="left"))
am = pd.read_csv(P/"alphamissense_brca1.tsv", sep="\t", header=None, comment="#",
                 names=["c","pos","ref","alt","g","u","t","pv","alphamissense","cl"])
m = m.merge(am[["pos","ref","alt","alphamissense"]].drop_duplicates(["pos","ref","alt"]),
            on=["pos","ref","alt"], how="left")
prot = pd.read_csv(P/"brca1_protein.csv")[["pos","ref","alt","protein_pos"]].dropna()
prot["protein_pos"] = prot.protein_pos.astype(int)
m = m.merge(prot, on=["pos","ref","alt"], how="left")   # LEFT: train on all 359; region subsets filter later

def prep(df):
    X = df[FULL].copy()
    for c in ["gnomad_af","gnomad_popmax_af"]:
        X[c] = np.log10(X[c].clip(lower=1e-8))
    X["gnomad_hom"] = np.log10(X["gnomad_hom"].clip(lower=0) + 1)
    return X.to_numpy()

train = m[(m.review_stars >= 2) & m.label.isin(["pathogenic","benign"])]
ytr = (train.label == "pathogenic").astype(int).to_numpy()
train_keys = set(zip(train.pos, train.ref, train.alt))
mdl = CalibratedClassifierCV(
    HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                   l2_regularization=1.0, min_samples_leaf=10,
                                   random_state=42),
    method="sigmoid", cv=5).fit(prep(train), ytr)
m["meta"] = mdl.predict_proba(prep(m))[:, 1]
m["esm_neg"] = -m["esm_llr"]

# ------------------------------------------------------------------ SGE truth
rev = pd.read_csv(P/"revel_brca1.csv").dropna(subset=["grch38_pos"])
lift = {(int(r.hg19_pos), r.ref, r.alt): int(r.grch38_pos)
        for r in rev.itertuples() if pd.notna(r.hg19_pos)}
fd = pd.read_csv(ROOT/"data"/"raw"/"findlay_suppTable1.csv", skiprows=2, low_memory=False)
fd = fd.rename(columns={"position (hg19)":"hg19_pos","reference":"ref","alt":"alt",
                        "func.class":"func_class"})
fd = fd[fd.chromosome.astype(str).str.replace("chr","") == "17"].copy()
fd["hg19_pos"] = pd.to_numeric(fd.hg19_pos, errors="coerce")
fd = fd.dropna(subset=["hg19_pos"])
fd["pos"] = fd.apply(lambda r: lift.get((int(r.hg19_pos), r.ref, r.alt)), axis=1)
fd = fd.dropna(subset=["pos"])
fd["pos"] = fd.pos.astype(int)
fd["y"] = fd.func_class.str.upper().map({"LOF":1, "FUNC":0})

val = m.merge(fd[["pos","ref","alt","y"]], on=["pos","ref","alt"], how="inner").dropna(subset=["y"])
val = val[[k not in train_keys for k in zip(val.pos, val.ref, val.alt)]].copy()

# ------------------------------------------------------------------ evaluate
def evaluate(df, tag):
    y = df.y.astype(int).to_numpy()
    row = {"subset": tag, "n": len(df), "prevalence": round(y.mean(), 3)}
    for name, col in PRED.items():
        s = df[col].to_numpy()
        ok = ~np.isnan(s)
        row[name] = round(roc_auc_score(y[ok], s[ok]), 3) if len(np.unique(y[ok])) == 2 else np.nan
    return row

rows = [
    evaluate(val,                              "SGE all (residues 2-1855)"),
    evaluate(val[val.protein_pos <= RING_MAX], f"SGE RING only (<={RING_MAX}) [HDR-matched]"),
    evaluate(val[val.protein_pos >  RING_MAX], f"SGE outside RING (>{RING_MAX})"),
]
vus = val[val.label == "vus"]
rows += [
    evaluate(vus,                              "SGE VUS all"),
    evaluate(vus[vus.protein_pos <= RING_MAX], f"SGE VUS RING only (<={RING_MAX})"),
]

out = pd.DataFrame(rows)
out.to_csv(R/"region_confound.csv", index=False)
pd.set_option("display.width", 200)
print("Region-controlled SGE evaluation (leakage-free).")
print("HDR assay covers residues 2-%d only; SGE spans 2-1855.\n" % RING_MAX)
print(out.to_string(index=False))
print("\nFor comparison, HDR AUROCs on the full held-out set "
      "(results/external_validation.csv): Meta 0.661, AlphaMissense 0.667, "
      "ESM-2 0.677, REVEL 0.606, CADD 0.653.")
print("\nIf the RING-restricted SGE row stays well above those HDR values, the "
      "assay -- not the protein region -- drives the non-replication.")
print(f"\nSaved -> {R/'region_confound.csv'}")
