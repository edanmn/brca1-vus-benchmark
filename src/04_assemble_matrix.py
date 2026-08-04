"""
04_assemble_matrix.py
Merge all feature sources into a single modeling matrix, one row per
BRCA1 missense SNV:

  brca1_features.csv  (ClinVar labels + gnomAD + CADD)
  brca1_vep.csv       (SIFT + PolyPhen-2)
  revel_brca1.csv     (REVEL)

Output: data/processed/brca1_matrix.csv
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"

feat = pd.read_csv(P / "brca1_features.csv")
vep = pd.read_csv(P / "brca1_vep.csv")

# --- REVEL: one score per (pos,ref,alt); collapse duplicate transcript rows ---
revel = pd.read_csv(P / "revel_brca1.csv")
revel.columns = [c.strip() for c in revel.columns]
# expected cols: chr, hg19_pos, grch38_pos, ref, alt, aaref, aaalt, REVEL, Ensembl_transcriptid
revel = revel.rename(columns={"grch38_pos": "pos", "REVEL": "revel_score"})
revel = revel[["pos", "ref", "alt", "revel_score"]].copy()
revel["pos"] = pd.to_numeric(revel["pos"], errors="coerce")
revel = revel.dropna(subset=["pos"])
revel["pos"] = revel["pos"].astype(int)
revel = revel.dropna(subset=["revel_score"]).drop_duplicates(subset=["pos", "ref", "alt"])

# --------------------------------------------------------------------- merges
m = feat.merge(vep, on=["pos", "ref", "alt"], how="left")
m = m.merge(revel, on=["pos", "ref", "alt"], how="left")

# SIFT: lower = more damaging; PolyPhen/REVEL/CADD: higher = more damaging.
# Add a "damaging-oriented" SIFT for convenience (1 - sift).
m["sift_damaging"] = 1 - m["sift_score"]

FEATURE_COLS = ["revel_score", "cadd_phred", "polyphen_score", "sift_damaging",
                "gnomad_af", "gnomad_popmax_af", "gnomad_hom"]

m.to_csv(P / "brca1_matrix.csv", index=False)

print(f"Matrix: {len(m)} rows -> {P/'brca1_matrix.csv'}")
print("\nFeature coverage (non-null):")
for c in FEATURE_COLS:
    print(f"  {c:18s} {m[c].notna().sum():5d} / {len(m)}")

print("\nClean-label (>=2 stars) counts:")
clean = m[(m["review_stars"] >= 2) & (m["label"].isin(["pathogenic", "benign"]))]
print(clean["label"].value_counts().to_string())

print("\nMean feature values by label (clean labels):")
print(clean.groupby("label")[FEATURE_COLS].mean().round(3).T.to_string())
