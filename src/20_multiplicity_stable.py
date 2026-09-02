"""
20_multiplicity_stable.py
Stable-tail replacement for the multiplicity check of script 19.

Three defects in script 19 that this addresses:

  1. B = 3,000 resamples. At a Bonferroni-adjusted level the corrected
     interval is a 99.6% interval, so each tail is ~0.2% -- roughly SIX
     resamples define the endpoint. The paper's central surviving claim
     (AlphaMissense - REVEL) had a corrected lower bound of 0.001, which is
     smaller than the Monte-Carlo error on that endpoint. Raised to 200,000,
     and a multi-seed stability check is reported alongside.

  2. The family size was asserted ("roughly a dozen") rather than
     enumerated. FAMILY below lists every interval comparison the manuscript
     reports; the divisor is len(FAMILY).

  3. Two contrasts the paper leans on were never given intervals at all:
     AlphaMissense vs ESM-2 on SGE VUS -- the comparison that licenses
     naming AlphaMissense specifically -- and the RING-restricted VUS
     contrasts used in the region section to argue the HDR ordering is
     noise. Both are computed here, and AUPRC is contrasted alongside
     AUROC because the two disagree on the VUS subset.

Output: results/multiplicity_stable.csv, results/auprc_contrast.csv
"""
import re, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P, R = ROOT / "data" / "processed", ROOT / "results"

# ---------------------------------------------------------------- family
# Every interval comparison the manuscript reports. Enumerated, not guessed.
FAMILY = [
    "SGE VUS: AlphaMissense - REVEL",
    "SGE VUS: AlphaMissense - CADD",
    "SGE VUS: ESM-2 - REVEL",
    "SGE VUS: Meta - REVEL",
    "SGE VUS: AlphaMissense - ESM-2",
    "SGE VUS: Meta vs AlphaMissense (TOST)",
    "HDR VUS: ESM-2 - REVEL",
    "HDR VUS: CADD - AlphaMissense",
    "HDR VUS: CADD - Meta",
    "HDR VUS: ESM-2 - AlphaMissense",
    "HDR all: ESM-2 - REVEL",
    "SGE VUS/RING: AlphaMissense - CADD",
    "SGE VUS/RING: AlphaMissense - REVEL",
]
N_TESTS = len(FAMILY)
ALPHA = 0.05 / N_TESTS
PCT = [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)]
B_MAIN = 200_000
B_SEED_CHECK = 20_000
SEEDS = [0, 1, 2, 3, 4]

AA3 = {'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Gln':'Q','Glu':'E','Gly':'G',
       'His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F','Pro':'P','Ser':'S',
       'Thr':'T','Trp':'W','Tyr':'Y','Val':'V'}
FULL = ["revel_score","cadd_phred","polyphen_score","sift_damaging","gnomad_af",
        "gnomad_popmax_af","gnomad_hom","phyloP100","phastCons100","esm_llr","alphamissense"]

# ------------------------------------------------------------ data (as 19)
m = (pd.read_csv(P/"brca1_matrix.csv")
       .merge(pd.read_csv(P/"brca1_conservation.csv"), on="pos", how="left")
       .merge(pd.read_csv(P/"brca1_esm.csv"), on=["pos","ref","alt"], how="left"))
am = pd.read_csv(P/"alphamissense_brca1.tsv", sep="\t", header=None, comment="#",
                 names=["c","pos","ref","alt","g","u","t","pv","alphamissense","cl"])
m = m.merge(am[["pos","ref","alt","alphamissense"]].drop_duplicates(["pos","ref","alt"]),
            on=["pos","ref","alt"], how="left")
prot = pd.read_csv(P/"brca1_protein.csv")[["pos","ref","alt","protein_pos","aa_wt","aa_mut"]].dropna()
prot["protein_pos"] = prot.protein_pos.astype(int)
m = m.merge(prot, on=["pos","ref","alt"], how="left")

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
sge_vus_ring = sge_vus[sge_vus.protein_pos.notna() & (sge_vus.protein_pos <= 302)]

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

# ------------------------------------------------------------- fast AUC
def fast_auc(y, s):
    """Mann-Whitney AUC with tie-averaged ranks. ~30x faster than sklearn
    at these sizes, which is what makes B = 200,000 tractable."""
    n = y.shape[0]
    o = np.argsort(s, kind="quicksort")
    s_sorted = s[o]
    ranks = np.empty(n, dtype=np.float64)
    ranks[o] = np.arange(1, n + 1, dtype=np.float64)
    # average ties
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = float(y.sum()); n0 = n - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def cluster_boot(df, ycol, ca, cb, cluster, B, seed, metric="auroc"):
    rng = np.random.default_rng(seed)
    y = df[ycol].astype(int).values
    a, b, pos = df[ca].values.astype(float), df[cb].values.astype(float), df[cluster].values
    ok = ~(np.isnan(a) | np.isnan(b))
    y, a, b, pos = y[ok], a[ok], b[ok], pos[ok]
    fn = fast_auc if metric == "auroc" else (
        lambda yy, ss: average_precision_score(yy, ss))
    obs = fn(y, a) - fn(y, b)
    up = np.unique(pos)
    idx = {p: np.where(pos == p)[0] for p in up}
    k = len(up)
    d = np.empty(B, dtype=np.float64)
    w = 0
    for t in range(B):
        s = up[rng.integers(0, k, k)]
        ii = np.concatenate([idx[p] for p in s])
        yy = y[ii]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        d[w] = fn(yy, a[ii]) - fn(yy, b[ii]); w += 1
    d = d[:w]
    return obs, d


def summarise(obs, d):
    return dict(dAUROC=round(float(obs), 4),
                ci95_lo=round(float(np.percentile(d, 2.5)), 4),
                ci95_hi=round(float(np.percentile(d, 97.5)), 4),
                bonf_lo=round(float(np.percentile(d, PCT[0])), 4),
                bonf_hi=round(float(np.percentile(d, PCT[1])), 4),
                n_eff=len(d))


TESTS = [
    ("SGE VUS",      sge_vus,      "y",           "alphamissense", "revel_score", "AlphaMissense", "REVEL", "pos"),
    ("SGE VUS",      sge_vus,      "y",           "alphamissense", "cadd_phred",  "AlphaMissense", "CADD",  "pos"),
    ("SGE VUS",      sge_vus,      "y",           "esm_neg",       "revel_score", "ESM-2",         "REVEL", "pos"),
    ("SGE VUS",      sge_vus,      "y",           "meta",          "revel_score", "Meta",          "REVEL", "pos"),
    ("SGE VUS",      sge_vus,      "y",           "alphamissense", "esm_neg",     "AlphaMissense", "ESM-2", "pos"),
    ("HDR VUS",      hj_vus,       "hdr_nonfunc", "esm_neg",       "revel_score", "ESM-2",         "REVEL", "protein_pos"),
    ("HDR all",      hj,           "hdr_nonfunc", "esm_neg",       "revel_score", "ESM-2",         "REVEL", "protein_pos"),
    ("SGE VUS/RING", sge_vus_ring, "y",           "alphamissense", "cadd_phred",  "AlphaMissense", "CADD",  "pos"),
    ("SGE VUS/RING", sge_vus_ring, "y",           "alphamissense", "revel_score", "AlphaMissense", "REVEL", "pos"),
]

print(f"Family enumerated: {N_TESTS} comparisons -> alpha' = {ALPHA:.5f} "
      f"({100*(1-ALPHA):.2f}% intervals)")
print(f"Main run: B = {B_MAIN:,} cluster resamples\n")
print(f"{'subset':14s} {'contrast':30s} {'d':>7s}  {'95% CI':>20s}  {'corrected':>20s}  surv")
rows = []
for tag, df, yc, ca, cb, la, lb, clus in TESTS:
    obs, d = cluster_boot(df, yc, ca, cb, clus, B_MAIN, seed=0)
    s = summarise(obs, d)
    surv = "yes" if (s["bonf_lo"] > 0 or s["bonf_hi"] < 0) else "no"
    rows.append(dict(subset=tag, A=la, B=lb, n=len(df), metric="AUROC",
                     **s, survives_bonferroni=surv))
    print(f"{tag:14s} {la+' - '+lb:30s} {obs:+.3f}  "
          f"[{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]  "
          f"[{s['bonf_lo']:+.3f},{s['bonf_hi']:+.3f}]  {surv}")

# ------------------------------------------------- Monte-Carlo stability
print(f"\n=== Monte-Carlo stability of the corrected bound "
      f"({len(SEEDS)} seeds x B={B_SEED_CHECK:,}) ===")
print(f"{'contrast':34s} {'corrected lower bounds across seeds':>44s}  spread")
stab = []
for tag, df, yc, ca, cb, la, lb, clus in TESTS[:5]:
    los = []
    for sd in SEEDS:
        obs, d = cluster_boot(df, yc, ca, cb, clus, B_SEED_CHECK, seed=sd)
        los.append(float(np.percentile(d, PCT[0])))
    spread = max(los) - min(los)
    stab.append(dict(contrast=f"{tag}: {la} - {lb}",
                     bounds=[round(x, 4) for x in los], spread=round(spread, 4)))
    print(f"{tag+': '+la+'-'+lb:34s} "
          f"{'  '.join(f'{x:+.3f}' for x in los):>44s}  {spread:.3f}")

# --------------------------------------------------------- AUROC vs AUPRC
print("\n=== AUROC and AUPRC on SGE VUS: the two disagree ===")
ap_rows = []
for ca, cb, la, lb in [("alphamissense", "esm_neg", "AlphaMissense", "ESM-2"),
                       ("alphamissense", "revel_score", "AlphaMissense", "REVEL")]:
    o_roc, d_roc = cluster_boot(sge_vus, "y", ca, cb, "pos", 20000, 0, metric="auroc")
    o_pr,  d_pr  = cluster_boot(sge_vus, "y", ca, cb, "pos", 20000, 0, metric="auprc")
    print(f"  {la} - {lb}")
    print(f"     AUROC {o_roc:+.3f}  95% CI [{np.percentile(d_roc,2.5):+.3f}, "
          f"{np.percentile(d_roc,97.5):+.3f}]")
    print(f"     AUPRC {o_pr:+.3f}  95% CI [{np.percentile(d_pr,2.5):+.3f}, "
          f"{np.percentile(d_pr,97.5):+.3f}]")
    ap_rows.append(dict(contrast=f"{la} - {lb}", n=len(sge_vus),
                        dAUROC=round(float(o_roc), 4),
                        auroc_lo=round(float(np.percentile(d_roc, 2.5)), 4),
                        auroc_hi=round(float(np.percentile(d_roc, 97.5)), 4),
                        dAUPRC=round(float(o_pr), 4),
                        auprc_lo=round(float(np.percentile(d_pr, 2.5)), 4),
                        auprc_hi=round(float(np.percentile(d_pr, 97.5)), 4)))

print(f"\n  n(SGE VUS) = {len(sge_vus)}, positives = {int(sge_vus.y.sum())}, "
      f"prevalence = {sge_vus.y.mean():.3f}")
print(f"  n(SGE VUS/RING) = {len(sge_vus_ring)}, "
      f"positives = {int(sge_vus_ring.y.sum())}")

pd.DataFrame(rows).to_csv(R/"multiplicity_stable.csv", index=False)
pd.DataFrame(ap_rows).to_csv(R/"auprc_contrast.csv", index=False)
pd.DataFrame(stab).to_csv(R/"bootstrap_stability.csv", index=False)
print(f"\nSaved -> {R/'multiplicity_stable.csv'}, {R/'auprc_contrast.csv'}, "
      f"{R/'bootstrap_stability.csv'}")
