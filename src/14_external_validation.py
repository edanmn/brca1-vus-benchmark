"""
14_external_validation.py
EXTERNAL validation on a second, independent BRCA1 functional assay:
Starita et al. homology-directed-repair (HDR) fluorescence scores
(MaveDB urn:mavedb:00000081-a-2). This assay measures a different molecular
endpoint (HDR reporter) than Findlay saturation genome editing (cell fitness),
so it is independent of ClinVar and of the predictors. NOTE: it is *not* an
arms-length replication -- the Findlay and Starita studies share two authors
(L. M. Starita, J. Shendure) and the same department, so correlated error
between the two assays is possible. See the Limitations section of the paper.

Join is by protein change (position + wild-type/mutant amino acid), using the
VEP-derived protein annotations, so no genomic-coordinate mapping is needed.

Reports, on the leakage-free set and on VUS:
  - Spearman correlation of each predictor with the HDR score (threshold-free)
  - AUROC vs a mixture-model binarization of the HDR assay (functional vs not)
i.e., does the ClinVar-trained model, and the DL>classical ranking, replicate
on an assay it has never seen?
Output: results/external_validation.csv
"""
import re, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]; P = ROOT/"data"/"processed"; R = ROOT/"results"
AA3 = {'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Gln':'Q','Glu':'E','Gly':'G',
       'His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F','Pro':'P','Ser':'S',
       'Thr':'T','Trp':'W','Tyr':'Y','Val':'V'}

# ---------------------------------------------------------- Starita HDR (external)
hdr = pd.read_csv(ROOT/"data"/"raw"/"starita_hdr.csv")
def parse(hp):
    m = re.match(r"p\.([A-Za-z]{3})(\d+)([A-Za-z]{3})$", str(hp))
    if not m: return (None, None, None)
    wt, pos, mut = m.group(1), int(m.group(2)), m.group(3)
    return (pos, AA3.get(wt), AA3.get(mut))
hdr[["protein_pos","aa_wt","aa_mut"]] = hdr["hgvs_pro"].apply(lambda h: pd.Series(parse(h)))
hdr = hdr.dropna(subset=["protein_pos","aa_wt","aa_mut","score"])
hdr = hdr[hdr.aa_wt != hdr.aa_mut]                       # missense only
hdr["protein_pos"] = hdr["protein_pos"].astype(int)
hdr = hdr.groupby(["protein_pos","aa_wt","aa_mut"], as_index=False)["score"].mean()
print(f"Starita HDR missense variants: {len(hdr)}")

# binarize HDR by 2-component Gaussian mixture (lower mean = non-functional)
gm = GaussianMixture(2, random_state=0).fit(hdr[["score"]])
lo_comp = int(np.argmin(gm.means_.ravel()))
hdr["hdr_nonfunc"] = (gm.predict(hdr[["score"]]) == lo_comp).astype(int)
thr = np.mean([hdr[hdr.hdr_nonfunc==1].score.max(), hdr[hdr.hdr_nonfunc==0].score.min()])
print(f"  HDR non-functional fraction: {hdr.hdr_nonfunc.mean():.2f}  (GMM split ~{thr:.2f})")

# ---------------------------------------------------------- our model + features
m = pd.read_csv(P/"brca1_matrix.csv").merge(pd.read_csv(P/"brca1_conservation.csv"),on="pos",how="left").merge(pd.read_csv(P/"brca1_esm.csv"),on=["pos","ref","alt"],how="left")
am = pd.read_csv(P/"alphamissense_brca1.tsv",sep="\t",header=None,comment="#",names=["c","pos","ref","alt","g","u","t","pv","alphamissense","cl"])[["pos","ref","alt","alphamissense"]].drop_duplicates(["pos","ref","alt"])
m = m.merge(am,on=["pos","ref","alt"],how="left")
prot = pd.read_csv(P/"brca1_protein.csv")[["pos","ref","alt","protein_pos","aa_wt","aa_mut"]].dropna()
prot["protein_pos"]=prot.protein_pos.astype(int)
m = m.merge(prot,on=["pos","ref","alt"],how="left")   # LEFT: keep all 359 training labels
FULL=["revel_score","cadd_phred","polyphen_score","sift_damaging","gnomad_af","gnomad_popmax_af","gnomad_hom","phyloP100","phastCons100","esm_llr","alphamissense"]
def prep(df):
    X=df[FULL].copy()
    for c in ["gnomad_af","gnomad_popmax_af"]: X[c]=np.log10(X[c].clip(lower=1e-8))
    X["gnomad_hom"]=np.log10(X["gnomad_hom"].clip(lower=0)+1); return X.to_numpy()
tr=m[(m.review_stars>=2)&m.label.isin(["pathogenic","benign"])]; ytr=(tr.label=="pathogenic").astype(int).to_numpy()
tk=set(zip(tr.pos,tr.ref,tr.alt))
mdl=CalibratedClassifierCV(HistGradientBoostingClassifier(max_depth=3,max_iter=200,learning_rate=0.05,l2_regularization=1.0,min_samples_leaf=10,random_state=42),method="sigmoid",cv=5).fit(prep(tr),ytr)
m["meta"]=mdl.predict_proba(prep(m))[:,1]; m["esm_neg"]=-m["esm_llr"]

# ---------------------------------------------------------- join to external assay
mm = m.merge(hdr,on=["protein_pos","aa_wt","aa_mut"],how="inner")
mm["in_train"]=[k in tk for k in zip(mm.pos,mm.ref,mm.alt)]
ho = mm[~mm.in_train].copy()                             # leak-free for the meta-model
print(f"\nOverlap with our variants: {len(mm)} total; {len(ho)} leak-free; "
      f"{(ho.label=='vus').sum()} are VUS")

PRED={"Meta-classifier":"meta","AlphaMissense":"alphamissense","ESM-2":"esm_neg",
      "REVEL":"revel_score","CADD":"cadd_phred","SIFT":"sift_damaging","PolyPhen-2":"polyphen_score"}
def evalset(df,tag):
    out=[]
    yb=df.hdr_nonfunc.values
    for name,col in PRED.items():
        s=df[col].values; ok=~np.isnan(s)
        rho=spearmanr(df.score.values[ok], s[ok]).statistic          # vs continuous HDR
        auc=roc_auc_score(yb[ok],s[ok]) if len(np.unique(yb[ok]))==2 else np.nan
        out.append({"subset":tag,"predictor":name,"n":int(ok.sum()),
                    "spearman_vs_HDR":round(rho,3),"auroc_vs_HDR":round(auc,3)})
    return out

rows=evalset(ho,"all_heldout")+evalset(ho[ho.label=="vus"],"VUS")
res=pd.DataFrame(rows); res.to_csv(R/"external_validation.csv",index=False)
pd.set_option("display.width",200)
for tag in ["all_heldout","VUS"]:
    sub=res[res.subset==tag].sort_values("auroc_vs_HDR",ascending=False)
    print(f"\n=== EXTERNAL (Starita HDR) | {tag} | n={sub.n.iloc[0]} ===")
    print(sub[["predictor","spearman_vs_HDR","auroc_vs_HDR"]].to_string(index=False))
