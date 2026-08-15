"""
19_multiplicity.py
Multiple-comparisons check on the paper's headline contrasts.

Scripts 13 and 17 each report 95% cluster-bootstrap intervals, but across the
two assays roughly a dozen such contrasts are computed and none is corrected
for multiplicity. This script recomputes the key contrasts at a Bonferroni-
adjusted level (alpha/12) so the paper can state plainly which conclusions are
robust to correction and which are only nominally significant.

Result: on SGE, AlphaMissense/ESM-2/meta over CADD and REVEL mostly survive
correction, but AlphaMissense-vs-REVEL specifically becomes marginal; on HDR,
ESM-2 over REVEL is nominally significant yet does NOT survive correction.

Output: results/multiplicity_check.csv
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
P, R = ROOT / "data" / "processed", ROOT / "results"

N_TESTS = 12                      # total interval comparisons reported in the paper
ALPHA = 0.05 / N_TESTS
PCT = [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)]
B_RESAMPLES = 3000
AA3 = {'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Gln':'Q','Glu':'E','Gly':'G',
       'His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F','Pro':'P','Ser':'S',
       'Thr':'T','Trp':'W','Tyr':'Y','Val':'V'}
FULL = ["revel_score","cadd_phred","polyphen_score","sift_damaging","gnomad_af",
        "gnomad_popmax_af","gnomad_hom","phyloP100","phastCons100","esm_llr","alphamissense"]

m = (pd.read_csv(P/"brca1_matrix.csv")
       .merge(pd.read_csv(P/"brca1_conservation.csv"), on="pos", how="left")
       .merge(pd.read_csv(P/"brca1_esm.csv"), on=["pos","ref","alt"], how="left"))
am = pd.read_csv(P/"alphamissense_brca1.tsv", sep="\t", header=None, comment="#",
                 names=["c","pos","ref","alt","g","u","t","pv","alphamissense","cl"])
m = m.merge(am[["pos","ref","alt","alphamissense"]].drop_duplicates(["pos","ref","alt"]),
            on=["pos","ref","alt"], how="left")
prot = pd.read_csv(P/"brca1_protein.csv")[["pos","ref","alt","protein_pos","aa_wt","aa_mut"]].dropna()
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
tk = set(zip(train.pos, train.ref, train.alt))
mdl = CalibratedClassifierCV(
    HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                   l2_regularization=1.0, min_samples_leaf=10,
                                   random_state=42), method="sigmoid", cv=5).fit(prep(train), ytr)
m["meta"] = mdl.predict_proba(prep(m))[:, 1]
m["esm_neg"] = -m["esm_llr"]

# ---- SGE truth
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
fd = fd.dropna(subset=["pos"]); fd["pos"] = fd.pos.astype(int)
fd["y"] = fd.func_class.str.upper().map({"LOF":1, "FUNC":0})
sge = m.merge(fd[["pos","ref","alt","y"]], on=["pos","ref","alt"], how="inner").dropna(subset=["y"])
sge = sge[[k not in tk for k in zip(sge.pos, sge.ref, sge.alt)]]
sge_vus = sge[sge.label == "vus"]

# ---- HDR truth
hdr = pd.read_csv(ROOT/"data"/"raw"/"starita_hdr.csv")
def parse(hp):
    mt = re.match(r"p\.([A-Za-z]{3})(\d+)([A-Za-z]{3})$", str(hp))
    return (int(mt.group(2)), AA3.get(mt.group(1)), AA3.get(mt.group(3))) if mt else (None, None, None)
hdr[["protein_pos","aa_wt","aa_mut"]] = hdr["hgvs_pro"].apply(lambda h: pd.Series(parse(h)))
hdr = hdr.dropna(subset=["protein_pos","aa_wt","aa_mut","score"])
hdr = hdr[hdr.aa_wt != hdr.aa_mut]
hdr["protein_pos"] = hdr.protein_pos.astype(int)
hdr = hdr.groupby(["protein_pos","aa_wt","aa_mut"], as_index=False)["score"].mean()
gm = GaussianMixture(2, random_state=0).fit(hdr[["score"]])
hdr["hdr_nonfunc"] = (gm.predict(hdr[["score"]]) == int(np.argmin(gm.means_.ravel()))).astype(int)
hj = m.merge(hdr, on=["protein_pos","aa_wt","aa_mut"], how="inner")
hj = hj[[k not in tk for k in zip(hj.pos, hj.ref, hj.alt)]]
hj_vus = hj[hj.label == "vus"]

def boot(df, ycol, ca, cb, cluster="pos", seed=0):
    """Cluster bootstrap. `cluster` names the column defining clusters.

    SGE contrasts cluster by GENOMIC position to match script 13 exactly, so
    the point estimates here reproduce those quoted in the results text. HDR
    contrasts cluster by PROTEIN position to match script 17, since the HDR
    join is performed at the level of the protein change.
    """
    rng = np.random.default_rng(seed)
    y = df[ycol].astype(int).values
    a, b, pos = df[ca].values, df[cb].values, df[cluster].values
    ok = ~(np.isnan(a) | np.isnan(b))
    y, a, b, pos = y[ok], a[ok], b[ok], pos[ok]
    obs = roc_auc_score(y, a) - roc_auc_score(y, b)
    up = np.unique(pos); idx = {p: np.where(pos == p)[0] for p in up}
    d = []
    for _ in range(B_RESAMPLES):
        s = rng.choice(up, len(up), replace=True)
        ii = np.concatenate([idx[p] for p in s])
        if len(np.unique(y[ii])) < 2:
            continue
        d.append(roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]))
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), \
           np.percentile(d, PCT[0]), np.percentile(d, PCT[1])

TESTS = [
    ("SGE VUS", sge_vus, "y",           "alphamissense", "revel_score", "AlphaMissense", "REVEL", "pos"),
    ("SGE VUS", sge_vus, "y",           "alphamissense", "cadd_phred",  "AlphaMissense", "CADD",  "pos"),
    ("SGE VUS", sge_vus, "y",           "esm_neg",       "revel_score", "ESM-2",         "REVEL", "pos"),
    ("SGE VUS", sge_vus, "y",           "meta",          "revel_score", "Meta",          "REVEL", "pos"),
    ("HDR VUS", hj_vus,  "hdr_nonfunc", "esm_neg",       "revel_score", "ESM-2",         "REVEL", "protein_pos"),
    ("HDR all", hj,      "hdr_nonfunc", "esm_neg",       "revel_score", "ESM-2",         "REVEL", "protein_pos"),
]

rows = []
print(f"Bonferroni for {N_TESTS} tests -> alpha'={ALPHA:.4f} "
      f"({100*(1-ALPHA):.2f}% intervals)\n")
print(f"{'subset':9s} {'contrast':26s} {'d':>7s}  {'95% CI':>18s}  {'corrected CI':>18s}  survives")
for tag, df, yc, ca, cb, la, lb, clus in TESTS:
    o, l95, h95, lb_, hb_ = boot(df, yc, ca, cb, cluster=clus)
    surv = "yes" if (lb_ > 0 or hb_ < 0) else "no"
    rows.append({"subset": tag, "A": la, "B": lb, "n": len(df), "dAUROC": round(o, 3),
                 "ci95_lo": round(l95, 3), "ci95_hi": round(h95, 3),
                 "bonf_lo": round(lb_, 3), "bonf_hi": round(hb_, 3),
                 "survives_bonferroni": surv})
    print(f"{tag:9s} {la+' - '+lb:26s} {o:+.3f}  [{l95:+.3f},{h95:+.3f}]  "
          f"[{lb_:+.3f},{hb_:+.3f}]  {surv}")

pd.DataFrame(rows).to_csv(R/"multiplicity_check.csv", index=False)
print(f"\nSaved -> {R/'multiplicity_check.csv'}")
