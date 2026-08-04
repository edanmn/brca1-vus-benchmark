"""
13_robust_stats.py  --  round-2 reviewer fixes that change the statistics.

  #2 Positional non-independence: cluster (block) bootstrap resampling by
     genomic position instead of by variant, for all CIs on the functional metric.
  #3 Equivalence: two one-sided tests (TOST) for meta vs AlphaMissense on VUS,
     with a pre-specified margin of 0.05 AUROC.
  #4 Calibration against the functional (SGE) truth, not only circular ClinVar.
  + Operating-point error analysis (sensitivity/specificity at a usable cutoff).

Outputs: results/robust_significance.csv
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]; P = ROOT/"data"/"processed"; R = ROOT/"results"
rng = np.random.RandomState(42)

m = pd.read_csv(P/"brca1_matrix.csv").merge(pd.read_csv(P/"brca1_conservation.csv"),on="pos",how="left").merge(pd.read_csv(P/"brca1_esm.csv"),on=["pos","ref","alt"],how="left")
am = pd.read_csv(P/"alphamissense_brca1.tsv",sep="\t",header=None,comment="#",names=["c","pos","ref","alt","g","u","t","pv","alphamissense","cl"])[["pos","ref","alt","alphamissense"]].drop_duplicates(["pos","ref","alt"])
m = m.merge(am,on=["pos","ref","alt"],how="left")
FULL=["revel_score","cadd_phred","polyphen_score","sift_damaging","gnomad_af","gnomad_popmax_af","gnomad_hom","phyloP100","phastCons100","esm_llr","alphamissense"]
def prep(df):
    X=df[FULL].copy()
    for c in ["gnomad_af","gnomad_popmax_af"]: X[c]=np.log10(X[c].clip(lower=1e-8))
    X["gnomad_hom"]=np.log10(X["gnomad_hom"].clip(lower=0)+1); return X.to_numpy()
tr=m[(m.review_stars>=2)&m.label.isin(["pathogenic","benign"])]; ytr=(tr.label=="pathogenic").astype(int).to_numpy()
tk=set(zip(tr.pos,tr.ref,tr.alt))
mdl=CalibratedClassifierCV(HistGradientBoostingClassifier(max_depth=3,max_iter=200,learning_rate=0.05,l2_regularization=1.0,min_samples_leaf=10,random_state=42),method="sigmoid",cv=5).fit(prep(tr),ytr)

rev=pd.read_csv(P/"revel_brca1.csv").dropna(subset=["grch38_pos"]); lift={(int(r.hg19_pos),r.ref,r.alt):int(r.grch38_pos) for r in rev.itertuples() if pd.notna(r.hg19_pos)}
fd=pd.read_csv(ROOT/"data"/"raw"/"findlay_suppTable1.csv",skiprows=2,low_memory=False).rename(columns={"position (hg19)":"hg19_pos","reference":"ref","alt":"alt","func.class":"func_class"})
fd=fd[fd.chromosome.astype(str).str.replace("chr","")=="17"].copy(); fd["hg19_pos"]=pd.to_numeric(fd.hg19_pos,errors="coerce"); fd=fd.dropna(subset=["hg19_pos"])
fd["pos"]=fd.apply(lambda r:lift.get((int(r.hg19_pos),r.ref,r.alt)),axis=1); fd=fd.dropna(subset=["pos"]); fd["pos"]=fd.pos.astype(int)
fd["y"]=fd.func_class.str.upper().map({"LOF":1,"FUNC":0})
val=m.merge(fd[["pos","ref","alt","y"]],on=["pos","ref","alt"],how="inner").dropna(subset=["y"])
val=val[[k not in tk for k in zip(val.pos,val.ref,val.alt)]].copy()   # leak-free held-out
val["meta"]=mdl.predict_proba(prep(val))[:,1]; val["esm_neg"]=-val.esm_llr
vus=val[val.label=="vus"].copy()

# ------------------------------------------------ cluster bootstrap by position
def cluster_boot_diff(df, cA, cB, n=3000):
    d=df.dropna(subset=[cA,cB]); y=d.y.values.astype(int); sA=d[cA].values; sB=d[cB].values
    groups=list(d.groupby("pos").indices.values()); K=len(groups)
    out=[]
    for _ in range(n):
        samp=np.concatenate([groups[i] for i in rng.randint(0,K,K)])
        yb=y[samp]
        if len(np.unique(yb))<2: continue
        out.append(roc_auc_score(yb,sA[samp])-roc_auc_score(yb,sB[samp]))
    o=np.array(out); pt=roc_auc_score(y,sA)-roc_auc_score(y,sB)
    return pt, np.percentile(o,2.5), np.percentile(o,97.5), np.percentile(o,5), np.percentile(o,95)

print("=== Cluster (by-position) bootstrap, VUS subset (n=%d, %d positions) ==="%(len(vus),vus.pos.nunique()))
contrasts=[("AlphaMissense","meta","alphamissense","meta"),
           ("AlphaMissense","REVEL","alphamissense","revel_score"),
           ("AlphaMissense","CADD","alphamissense","cadd_phred"),
           ("ESM-2","REVEL","esm_neg","revel_score"),
           ("Meta","REVEL","meta","revel_score")]
rows=[]
for na,nb,ca,cb in contrasts:
    pt,lo,hi,lo90,hi90=cluster_boot_diff(vus,ca,cb)
    sig="yes" if (lo>0 or hi<0) else "no"
    rows.append({"A":na,"B":nb,"dAUROC":round(pt,3),"ci95_lo":round(lo,3),"ci95_hi":round(hi,3),"sig":sig})
    print(f"  {na:14s}-{nb:12s} d={pt:+.3f} 95%CI[{lo:+.3f},{hi:+.3f}] sig={sig}")
pd.DataFrame(rows).to_csv(R/"robust_significance.csv",index=False)

# --------------------------------------------------- TOST equivalence (margin 0.05)
MARGIN=0.05
pt,lo,hi,lo90,hi90=cluster_boot_diff(vus,"alphamissense","meta")
equiv = (lo90 > -MARGIN) and (hi90 < MARGIN)
print(f"\n=== TOST equivalence AlphaMissense vs Meta on VUS (margin +/-{MARGIN}) ===")
print(f"  dAUROC={pt:+.3f}  90%CI[{lo90:+.3f},{hi90:+.3f}]  ->  equivalence {'ESTABLISHED' if equiv else 'NOT established (underpowered)'}")

# --------------------------------------------- calibration vs FUNCTIONAL truth
print("\n=== Calibration against SGE functional truth (held-out) vs against ClinVar ===")
brier_sge = brier_score_loss(val.y.astype(int), val.meta)
print(f"  Brier of meta prob vs SGE LOF (all held-out, prev={val.y.mean():.3f}): {brier_sge:.3f}")
# reliability bins
val["bin"]=pd.cut(val.meta,[0,.1,.35,.65,.9,1.0])
rel=val.groupby("bin").agg(n=("y","size"),pred=("meta","mean"),obs=("y","mean"))
print(rel.to_string())

# --------------------------------------------- operating-point error analysis (VUS)
print("\n=== Operating point on VUS (SGE truth): meta p>=0.5, AlphaMissense>=0.564 ===")
for name,col,thr in [("Meta p>=0.5","meta",0.5),("AlphaMissense>=0.564","alphamissense",0.564)]:
    d=vus.dropna(subset=[col]); yhat=(d[col]>=thr).astype(int); yy=d.y.astype(int)
    tn,fp,fn,tp=confusion_matrix(yy,yhat).ravel()
    sens=tp/(tp+fn); spec=tn/(tn+fp); ppv=tp/(tp+fp) if (tp+fp) else float('nan')
    print(f"  {name:22s} sens={sens:.2f} spec={spec:.2f} PPV={ppv:.2f}  (TP{tp} FP{fp} FN{fn} TN{tn})")
