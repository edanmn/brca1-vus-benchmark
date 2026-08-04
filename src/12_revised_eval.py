"""
12_revised_eval.py  --  addresses reviewer issues that change the numbers.

Fixes:
  #1 Data leakage: evaluate the meta-classifier ONLY on variants NOT in its
     359-variant training set (held-out functional evaluation).
  #2 Significance: paired bootstrap 95% CIs on AUROC *differences*.
  #3 AUPRC reported alongside AUROC on the functional metric.
  #4 Intermediate-class sensitivity (fold INT into LOF).
  #6 Disagreement subset re-defined WITHOUT the predictors under scrutiny
     (CADD vs PolyPhen), to de-confound REVEL.
  #7 VUS reclassification tiers recomputed with the final 11-feature model.
  + Logistic-regression meta-model baseline (justify GBDT choice).

Outputs: results/revised_functional.csv, results/significance.csv,
         results/vus_tiers_11feat.csv
"""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"; R = ROOT / "results"
rng = np.random.RandomState(42)

# ---------------------------------------------------------------- assemble data
m = pd.read_csv(P / "brca1_matrix.csv")
m = m.merge(pd.read_csv(P / "brca1_conservation.csv"), on="pos", how="left")
m = m.merge(pd.read_csv(P / "brca1_esm.csv"), on=["pos", "ref", "alt"], how="left")
am = pd.read_csv(P / "alphamissense_brca1.tsv", sep="\t", header=None, comment="#",
                 names=["c","pos","ref","alt","g","u","t","pv","alphamissense","cl"])
am = am[["pos","ref","alt","alphamissense"]].drop_duplicates(["pos","ref","alt"])
m = m.merge(am, on=["pos","ref","alt"], how="left")

FULL = ["revel_score","cadd_phred","polyphen_score","sift_damaging",
        "gnomad_af","gnomad_popmax_af","gnomad_hom","phyloP100","phastCons100",
        "esm_llr","alphamissense"]
def prep(df):
    X = df[FULL].copy()
    for c in ["gnomad_af","gnomad_popmax_af"]: X[c] = np.log10(X[c].clip(lower=1e-8))
    X["gnomad_hom"] = np.log10(X["gnomad_hom"].clip(lower=0)+1)
    return X.to_numpy()

train = m[(m.review_stars>=2) & m.label.isin(["pathogenic","benign"])].copy()
ytr = (train.label=="pathogenic").astype(int).to_numpy()
train_keys = set(zip(train.pos, train.ref, train.alt))

gbdt = CalibratedClassifierCV(HistGradientBoostingClassifier(
        max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0,
        min_samples_leaf=10, random_state=42), method="sigmoid", cv=5).fit(prep(train), ytr)
lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                   LogisticRegression(max_iter=2000, C=1.0)).fit(prep(train), ytr)

# --------------------------------------------------------------- Findlay SGE map
rev = pd.read_csv(P/"revel_brca1.csv").dropna(subset=["grch38_pos"])
lift = {(int(r.hg19_pos), r.ref, r.alt): int(r.grch38_pos) for r in rev.itertuples() if pd.notna(r.hg19_pos)}
fd = pd.read_csv(ROOT/"data"/"raw"/"findlay_suppTable1.csv", skiprows=2, low_memory=False).rename(
    columns={"position (hg19)":"hg19_pos","reference":"ref","alt":"alt","func.class":"func_class"})
fd = fd[fd.chromosome.astype(str).str.replace("chr","")=="17"].copy()
fd["hg19_pos"] = pd.to_numeric(fd.hg19_pos, errors="coerce"); fd = fd.dropna(subset=["hg19_pos"])
fd["pos"] = fd.apply(lambda r: lift.get((int(r.hg19_pos), r.ref, r.alt)), axis=1)
fd = fd.dropna(subset=["pos"]); fd["pos"] = fd.pos.astype(int)
fd["cls"] = fd.func_class.str.upper()
val = m.merge(fd[["pos","ref","alt","cls"]], on=["pos","ref","alt"], how="inner").copy()
val["in_train"] = [ (k in train_keys) for k in zip(val.pos,val.ref,val.alt) ]
val["meta"] = gbdt.predict_proba(prep(val))[:,1]
val["lr"] = lr.predict_proba(prep(val))[:,1]

# binary LOF vs FUNC (drop INT); heldout = not in training
b = val[val.cls.isin(["LOF","FUNC"])].copy()
b["y"] = (b.cls=="LOF").astype(int)

SCORES = {"Meta (GBDT, 11-feat)":"meta", "Meta (LR, 11-feat)":"lr",
          "AlphaMissense":"alphamissense", "ESM-2":"esm_llr_neg",
          "REVEL":"revel_score", "CADD":"cadd_phred", "SIFT":"sift_damaging",
          "PolyPhen-2":"polyphen_score", "phyloP100":"phyloP100"}
b["esm_llr_neg"] = -b["esm_llr"]

def auc_ap(y, s):
    ok = ~np.isnan(s)
    if len(np.unique(y[ok])) < 2: return (np.nan, np.nan, int(ok.sum()))
    return roc_auc_score(y[ok], s[ok]), average_precision_score(y[ok], s[ok]), int(ok.sum())

# subsets on the HELD-OUT set (exclude training variants)
ho = b[~b.in_train]
subsets = {
    "all_heldout": ho,
    "VUS": ho[ho.label=="vus"],
    # de-confounded "hard" set: CADD vs PolyPhen disagree (neither is REVEL)
    "hard_CADDvsPP": ho[(ho.cadd_phred>=20) != (ho.polyphen_score>=0.5)],
}

rows = []
for sname, sub in subsets.items():
    y = sub.y.to_numpy()
    for disp, col in SCORES.items():
        auc, ap, n = auc_ap(y, sub[col].to_numpy())
        rows.append({"subset":sname, "method":disp, "n":len(sub),
                     "n_scored":n, "auroc":auc, "auprc":ap,
                     "prevalence":round(y.mean(),3)})
res = pd.DataFrame(rows); res.to_csv(R/"revised_functional.csv", index=False)

pd.set_option("display.width",200)
print("="*70)
print("LEAK-FREE FUNCTIONAL EVALUATION (training variants removed)")
print("="*70)
for sname, sub in subsets.items():
    print(f"\n[{sname}]  n={len(sub)}  LOF prevalence={sub.y.mean():.3f}")
    t = res[res.subset==sname].sort_values("auroc", ascending=False)
    print(t[["method","n_scored","auroc","auprc"]].to_string(index=False, float_format=lambda x:f"{x:.3f}"))

# ------------------------------------------------ paired bootstrap significance
def paired_delta(sub, colA, colB, n=3000):
    y = sub.y.to_numpy(); sA = sub[colA].to_numpy(); sB = sub[colB].to_numpy()
    ok = (~np.isnan(sA)) & (~np.isnan(sB)); y,sA,sB = y[ok],sA[ok],sB[ok]
    idx = np.arange(len(y)); d = []
    for _ in range(n):
        bs = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[bs]))<2: continue
        d.append(roc_auc_score(y[bs],sA[bs]) - roc_auc_score(y[bs],sB[bs]))
    d = np.array(d)
    return roc_auc_score(y,sA)-roc_auc_score(y,sB), np.percentile(d,2.5), np.percentile(d,97.5)

print("\n" + "="*70)
print("PAIRED BOOTSTRAP: AUROC differences on VUS subset (leak-free, n=300)")
print("="*70)
vs = subsets["VUS"]
contrasts = [("AlphaMissense","Meta (GBDT)","alphamissense","meta"),
             ("AlphaMissense","REVEL","alphamissense","revel_score"),
             ("AlphaMissense","CADD","alphamissense","cadd_phred"),
             ("ESM-2","REVEL","esm_llr_neg","revel_score"),
             ("Meta (GBDT)","REVEL","meta","revel_score")]
sig_rows = []
for na, nb, ca, cb in contrasts:
    dd, lo, hi = paired_delta(vs, ca, cb)
    sig = "yes" if (lo>0 or hi<0) else "no"
    sig_rows.append({"subset":"VUS","A":na,"B":nb,"delta_auroc":round(dd,3),
                     "ci_lo":round(lo,3),"ci_hi":round(hi,3),"significant_0.05":sig})
    print(f"  {na:14s} - {nb:12s}  ΔAUROC={dd:+.3f}  95% CI [{lo:+.3f},{hi:+.3f}]  sig={sig}")
pd.DataFrame(sig_rows).to_csv(R/"significance.csv", index=False)

# ---------------------------------------- intermediate-class sensitivity (fold INT->LOF)
b2 = val[val.cls.isin(["LOF","FUNC","INT"])].copy()
b2 = b2[~b2.in_train.astype(bool)]
b2["y"] = (b2.cls.isin(["LOF","INT"])).astype(int)
print("\n" + "="*70)
print(f"INTERMEDIATE SENSITIVITY (INT folded into LOF), all heldout n={len(b2)}, prev={b2.y.mean():.3f}")
for disp,col in [("Meta (GBDT)","meta"),("AlphaMissense","alphamissense"),("REVEL","revel_score"),("CADD","cadd_phred")]:
    a,ap,_ = auc_ap(b2.y.to_numpy(), b2[col].to_numpy()); print(f"  {disp:14s} AUROC={a:.3f}  AUPRC={ap:.3f}")

# ------------------------------------------------ 11-feature VUS tiers (fix Table 6)
vus = m[m.label=="vus"].copy()
vus["p"] = gbdt.predict_proba(prep(vus))[:,1]
def tier(p):
    if p>=0.90: return "likely_pathogenic_lean"
    if p>=0.65: return "pathogenic_supporting"
    if p<=0.10: return "likely_benign_lean"
    if p<=0.35: return "benign_supporting"
    return "uncertain"
vus["tier"] = vus.p.map(tier)
tc = vus.tier.value_counts()
tc.to_csv(R/"vus_tiers_11feat.csv")
print("\n" + "="*70)
print("VUS TIERS — final 11-feature model (fixes Table 6)")
order=["likely_pathogenic_lean","pathogenic_supporting","uncertain","benign_supporting","likely_benign_lean"]
for k in order: print(f"  {k:24s} {int(tc.get(k,0))}")
conf = int(((vus.p>=0.9)|(vus.p<=0.1)).sum())
print(f"  confident (>=0.9 or <=0.1): {conf}   uncertain: {int(tc.get('uncertain',0))}")
