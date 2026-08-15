"""
17_hdr_significance.py
Uncertainty quantification for the EXTERNAL (Starita HDR) comparisons.

Script 14 reports point-estimate AUROCs on the HDR assay but no confidence
intervals, which makes the small between-predictor gaps (e.g. CADD 0.628 vs
AlphaMissense 0.616 on VUS) impossible to interpret. This script supplies the
missing inference using the same cluster bootstrap as script 13: it resamples
PROTEIN POSITIONS rather than variants, because multiple substitutions at one
residue are not independent observations.

Conclusion it establishes: on HDR, ESM-2 significantly beats REVEL, but the
apparent CADD-over-AlphaMissense reversal on VUS is well within noise and must
not be reported as a finding.

Output: results/hdr_significance.csv
"""
import re, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
R = ROOT / "results"

AA3 = {'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Gln':'Q','Glu':'E','Gly':'G',
       'His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F','Pro':'P','Ser':'S',
       'Thr':'T','Trp':'W','Tyr':'Y','Val':'V'}
FULL = ["revel_score","cadd_phred","polyphen_score","sift_damaging","gnomad_af",
        "gnomad_popmax_af","gnomad_hom","phyloP100","phastCons100","esm_llr","alphamissense"]
B_RESAMPLES = 3000

# ---------------------------------------------------------------- external assay
hdr = pd.read_csv(ROOT / "data" / "raw" / "starita_hdr.csv")

def parse(hp):
    mt = re.match(r"p\.([A-Za-z]{3})(\d+)([A-Za-z]{3})$", str(hp))
    if not mt:
        return (None, None, None)
    return (int(mt.group(2)), AA3.get(mt.group(1)), AA3.get(mt.group(3)))

hdr[["protein_pos","aa_wt","aa_mut"]] = hdr["hgvs_pro"].apply(lambda h: pd.Series(parse(h)))
hdr = hdr.dropna(subset=["protein_pos","aa_wt","aa_mut","score"])
hdr = hdr[hdr.aa_wt != hdr.aa_mut]
hdr["protein_pos"] = hdr.protein_pos.astype(int)
hdr = hdr.groupby(["protein_pos","aa_wt","aa_mut"], as_index=False)["score"].mean()

gm = GaussianMixture(2, random_state=0).fit(hdr[["score"]])
lo_comp = int(np.argmin(gm.means_.ravel()))
hdr["hdr_nonfunc"] = (gm.predict(hdr[["score"]]) == lo_comp).astype(int)

# ---------------------------------------------------------------- features + model
m = (pd.read_csv(P / "brca1_matrix.csv")
       .merge(pd.read_csv(P / "brca1_conservation.csv"), on="pos", how="left")
       .merge(pd.read_csv(P / "brca1_esm.csv"), on=["pos","ref","alt"], how="left"))
am = pd.read_csv(P / "alphamissense_brca1.tsv", sep="\t", header=None, comment="#",
                 names=["c","pos","ref","alt","g","u","t","pv","alphamissense","cl"])
m = m.merge(am[["pos","ref","alt","alphamissense"]].drop_duplicates(["pos","ref","alt"]),
            on=["pos","ref","alt"], how="left")
prot = pd.read_csv(P / "brca1_protein.csv")[["pos","ref","alt","protein_pos","aa_wt","aa_mut"]].dropna()
prot["protein_pos"] = prot.protein_pos.astype(int)
m = m.merge(prot, on=["pos","ref","alt"], how="left")   # LEFT: keep all 359 training labels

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

mm = m.merge(hdr, on=["protein_pos","aa_wt","aa_mut"], how="inner")
mm["in_train"] = [k in train_keys for k in zip(mm.pos, mm.ref, mm.alt)]
heldout = mm[~mm.in_train].copy()
vus = heldout[heldout.label == "vus"].copy()

# ---------------------------------------------------------------- cluster bootstrap
def cluster_boot(df, col_a, col_b, seed=0):
    """95% CI on AUROC(a) - AUROC(b), resampling protein positions (clusters)."""
    rng = np.random.default_rng(seed)
    y, a, b = df.hdr_nonfunc.values, df[col_a].values, df[col_b].values
    pos = df.protein_pos.values
    ok = ~(np.isnan(a) | np.isnan(b))
    y, a, b, pos = y[ok], a[ok], b[ok], pos[ok]
    obs = roc_auc_score(y, a) - roc_auc_score(y, b)
    upos = np.unique(pos)
    idx = {p: np.where(pos == p)[0] for p in upos}
    diffs = []
    for _ in range(B_RESAMPLES):
        samp = rng.choice(upos, len(upos), replace=True)
        ii = np.concatenate([idx[p] for p in samp])
        if len(np.unique(y[ii])) < 2:
            continue
        diffs.append(roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, lo, hi

COMPARISONS = [
    ("VUS",         vus,     "cadd_phred", "alphamissense", "CADD",  "AlphaMissense"),
    ("VUS",         vus,     "cadd_phred", "meta",          "CADD",  "Meta"),
    ("VUS",         vus,     "esm_neg",    "revel_score",   "ESM-2", "REVEL"),
    ("VUS",         vus,     "esm_neg",    "alphamissense", "ESM-2", "AlphaMissense"),
    ("all_heldout", heldout, "esm_neg",    "revel_score",   "ESM-2", "REVEL"),
    ("all_heldout", heldout, "esm_neg",    "meta",          "ESM-2", "Meta"),
]

rows = []
print(f"HDR held-out n={len(heldout)} ({heldout.protein_pos.nunique()} positions); "
      f"VUS n={len(vus)} ({vus.protein_pos.nunique()} positions)")
print("\n=== Cluster bootstrap (by protein position) on HDR AUROC differences ===")
for subset, df, ca, cb, la, lb in COMPARISONS:
    o, lo, hi = cluster_boot(df, ca, cb)
    sig = "yes" if (lo > 0 or hi < 0) else "no"
    rows.append({"subset": subset, "A": la, "B": lb, "n": len(df),
                 "dAUROC": round(o, 3), "ci95_lo": round(lo, 3),
                 "ci95_hi": round(hi, 3), "significant_0.05": sig})
    print(f"  [{subset:11s}] {la:6s} - {lb:14s} d={o:+.3f} 95%CI[{lo:+.3f},{hi:+.3f}] sig={sig}")

pd.DataFrame(rows).to_csv(R / "hdr_significance.csv", index=False)
print(f"\nSaved -> {R / 'hdr_significance.csv'}")
