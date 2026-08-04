"""
06_functional_validation.py
Validate the meta-classifier against Findlay et al. 2018 saturation genome
editing (SGE) functional data — an ORTHOGONAL, ClinVar-independent ground truth.

This is the non-circular test:
  - the individual tools + our meta-model are trained on ClinVar labels
  - the SGE function scores are wet-lab measurements, independent of ClinVar
If the model predicts SGE outcomes (esp. on VUS and tool-disagreement variants),
that is real evidence, not circularity.

Join path:  Findlay hg19 coords --(REVEL hg19<->GRCh38 map)--> GRCh38 --> our matrix
Outputs:    results/functional_validation.csv  (per-tool AUROC vs SGE LOF/FUNC)
            results/vus_with_functional.csv     (VUS that have SGE evidence)
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
R = ROOT / "results"

# ---------------------------------------------------- liftover map from REVEL
rev = pd.read_csv(P / "revel_brca1.csv")
rev = rev.dropna(subset=["grch38_pos"])
rev["hg19_pos"] = pd.to_numeric(rev["hg19_pos"], errors="coerce")
rev["grch38_pos"] = pd.to_numeric(rev["grch38_pos"], errors="coerce")
lift = {(int(r.hg19_pos), r.ref, r.alt): int(r.grch38_pos)
        for r in rev.itertuples() if pd.notna(r.hg19_pos)}

# ------------------------------------------------------------ Findlay SGE data
fd = pd.read_csv(P.parent / "raw" / "findlay_suppTable1.csv", skiprows=2, low_memory=False)
fd = fd.rename(columns={"position (hg19)": "hg19_pos", "reference": "ref",
                        "alt": "alt", "function.score.mean": "func_score",
                        "func.class": "func_class"})
fd = fd[fd["chromosome"].astype(str).str.replace("chr", "") == "17"].copy()
fd["hg19_pos"] = pd.to_numeric(fd["hg19_pos"], errors="coerce")
fd = fd.dropna(subset=["hg19_pos", "func_score"])
fd["grch38_pos"] = fd.apply(
    lambda r: lift.get((int(r.hg19_pos), r.ref, r.alt)), axis=1)
fd = fd.dropna(subset=["grch38_pos"])
fd["grch38_pos"] = fd["grch38_pos"].astype(int)
# SGE binary truth: LOF (loss of function) vs FUNC (neutral); drop intermediate
fd["sge_lof"] = fd["func_class"].map(lambda c: 1 if "LOF" in str(c).upper()
                                     else (0 if "FUNC" in str(c).upper() else np.nan))
print(f"Findlay variants mapped to GRCh38: {len(fd)}")
print("func.class distribution:\n" + fd["func_class"].value_counts().to_string())

# ---------------------------------------------------------- join to our matrix
m = pd.read_csv(P / "brca1_matrix.csv")
FEATURES = ["revel_score", "cadd_phred", "polyphen_score", "sift_damaging",
            "gnomad_af", "gnomad_popmax_af", "gnomad_hom"]

def prep(df):
    Xf = df[FEATURES].copy()
    for c in ["gnomad_af", "gnomad_popmax_af"]:
        Xf[c] = np.log10(Xf[c].clip(lower=1e-8))
    Xf["gnomad_hom"] = np.log10(Xf["gnomad_hom"].clip(lower=0) + 1)
    return Xf.to_numpy()

# retrain the exact model from step 05 on clean ClinVar labels
train = m[(m["review_stars"] >= 2) & (m["label"].isin(["pathogenic", "benign"]))].copy()
ytr = (train["label"] == "pathogenic").astype(int).to_numpy()
base = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                      l2_regularization=1.0, min_samples_leaf=10, random_state=42)
model = CalibratedClassifierCV(base, method="sigmoid", cv=5).fit(prep(train), ytr)

mm = m.merge(fd[["grch38_pos", "ref", "alt", "func_score", "func_class", "sge_lof"]],
             left_on=["pos", "ref", "alt"], right_on=["grch38_pos", "ref", "alt"], how="inner")
mm["meta_prob"] = model.predict_proba(prep(mm))[:, 1]
print(f"\nMissense SNVs with BOTH our features AND SGE data: {len(mm)}")

# ------------------------------------------------- AUROC vs SGE (LOF vs FUNC)
binm = mm.dropna(subset=["sge_lof"]).copy()
y = binm["sge_lof"].to_numpy().astype(int)
print(f"  binary (LOF vs FUNC) evaluable: {len(binm)}  (LOF={y.sum()}, FUNC={(1-y).sum()})")

scorers = {"Meta-classifier (ours)": binm["meta_prob"], "REVEL": binm["revel_score"],
           "CADD": binm["cadd_phred"], "PolyPhen-2": binm["polyphen_score"],
           "SIFT": binm["sift_damaging"]}

def evalset(mask, tag):
    yy = y[mask]
    if len(np.unique(yy)) < 2:
        return None
    out = []
    for name, s in scorers.items():
        ss = s.to_numpy()[mask]
        ok = ~np.isnan(ss)
        auc = roc_auc_score(yy[ok], ss[ok]) if len(np.unique(yy[ok])) == 2 else np.nan
        rho = spearmanr(binm["func_score"].to_numpy()[mask][ok], ss[ok]).statistic
        out.append({"subset": tag, "model": name, "n": int(ok.sum()),
                    "auroc_vs_SGE": auc, "spearman_func_score": rho})
    return out

all_mask = np.ones(len(binm), bool)
vus_mask = (binm["label"] == "vus").to_numpy()
# tool-disagreement subset: REVEL and CADD disagree on damaging call
dis = ((binm["revel_score"] >= 0.5).to_numpy() != (binm["cadd_phred"] >= 20).to_numpy())

rows = []
for mask, tag in [(all_mask, "all"), (vus_mask, "VUS_only"), (dis, "tool_disagreement")]:
    r = evalset(mask, tag)
    if r: rows.extend(r)

res = pd.DataFrame(rows)
res.to_csv(R / "functional_validation.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== AUROC vs SGE functional truth (higher = better) ===")
for tag in ["all", "VUS_only", "tool_disagreement"]:
    sub = res[res["subset"] == tag].sort_values("auroc_vs_SGE", ascending=False)
    print(f"\n[{tag}]  n={sub['n'].iloc[0]}")
    print(sub[["model", "auroc_vs_SGE", "spearman_func_score"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# --------------------------------- VUS that now have functional SGE evidence
vus_f = mm[mm["label"] == "vus"].copy()
vus_f = vus_f[["variation_id", "hgvs_g", "pos", "ref", "alt", "meta_prob",
               "func_score", "func_class", "sge_lof",
               "revel_score", "cadd_phred"]].sort_values("meta_prob", ascending=False)
vus_f.to_csv(R / "vus_with_functional.csv", index=False)
print(f"\nVUS with orthogonal SGE evidence: {len(vus_f)} -> results/vus_with_functional.csv")
agree = (((vus_f["meta_prob"] >= 0.5) & (vus_f["sge_lof"] == 1)) |
         ((vus_f["meta_prob"] < 0.5) & (vus_f["sge_lof"] == 0))).sum()
n_bin = vus_f["sge_lof"].notna().sum()
print(f"  model/SGE concordance on VUS (binary): {agree}/{n_bin} = {agree/n_bin:.1%}")
