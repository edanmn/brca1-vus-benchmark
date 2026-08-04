"""
05_train_model.py
Train a calibrated meta-classifier for BRCA1 missense pathogenicity and
benchmark it head-to-head against each individual predictor.

Training labels : ClinVar >=2 review stars, Pathogenic/LP=1, Benign/LB=0
Model           : HistGradientBoostingClassifier (handles NaN, scale-free),
                  wrapped in CalibratedClassifierCV (Platt) for real probabilities
Evaluation      : RepeatedStratifiedKFold, out-of-fold AUROC / average precision,
                  compared against REVEL / CADD / PolyPhen / SIFT used alone
Output          : results/cv_performance.csv
                  results/brca1_vus_predictions.csv
                  models/  (final calibrated model)
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

warnings.filterwarnings("ignore")
rng = 42

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
R = ROOT / "results"; R.mkdir(exist_ok=True)

FEATURES = ["revel_score", "cadd_phred", "polyphen_score", "sift_damaging",
            "gnomad_af", "gnomad_popmax_af", "gnomad_hom"]
# individual tools to benchmark against (all damaging-oriented: higher = worse)
TOOLS = {"REVEL": "revel_score", "CADD": "cadd_phred",
         "PolyPhen-2": "polyphen_score", "SIFT": "sift_damaging"}

m = pd.read_csv(P / "brca1_matrix.csv")

# ---------------------------------------------------------------- training set
train = m[(m["review_stars"] >= 2) & (m["label"].isin(["pathogenic", "benign"]))].copy()
train["y"] = (train["label"] == "pathogenic").astype(int)
X = train[FEATURES].to_numpy()
y = train["y"].to_numpy()
print(f"Training variants: {len(train)}  (pathogenic={y.sum()}, benign={(1-y).sum()})")

# log-transform allele frequencies (heavy-tailed); keep NaN handling to the model
def prep(df):
    Xf = df[FEATURES].copy()
    for c in ["gnomad_af", "gnomad_popmax_af"]:
        Xf[c] = np.log10(Xf[c].clip(lower=1e-8))
    Xf["gnomad_hom"] = np.log10(Xf["gnomad_hom"].clip(lower=0) + 1)
    return Xf.to_numpy()

Xp = prep(train)

# ------------------------------------------------------------- model + CV eval
base = HistGradientBoostingClassifier(
    max_depth=3, max_iter=200, learning_rate=0.05,
    l2_regularization=1.0, min_samples_leaf=10, random_state=rng)
model = CalibratedClassifierCV(base, method="sigmoid", cv=5)

# Repeated 5-fold CV: each repeat is a clean partition, so out-of-fold
# probabilities are honest. Aggregate AUROC across repeats for stability.
N_REPEATS = 20
oof_stack = []
aucs = []
for r in range(N_REPEATS):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
    oof_r = cross_val_predict(model, Xp, y, cv=skf, method="predict_proba")[:, 1]
    oof_stack.append(oof_r)
    aucs.append(roc_auc_score(y, oof_r))
oof = np.mean(oof_stack, axis=0)          # averaged OOF prob for calibration/Brier
aucs = np.array(aucs)

def boot_auc(y, s, n=2000):
    rs = np.random.RandomState(rng); out = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rs.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2: continue
        out.append(roc_auc_score(y[b], s[b]))
    return np.percentile(out, [2.5, 97.5])

rows = []
rows.append({"model": "Meta-classifier (ours)", "auroc": aucs.mean(),
             "auroc_lo": np.percentile(aucs, 2.5), "auroc_hi": np.percentile(aucs, 97.5),
             "auprc": average_precision_score(y, oof),
             "brier": brier_score_loss(y, oof)})

for name, col in TOOLS.items():
    s = train[col].to_numpy()
    mask = ~np.isnan(s)
    a = roc_auc_score(y[mask], s[mask]); p = average_precision_score(y[mask], s[mask])
    lo, hi = boot_auc(y[mask], s[mask])
    rows.append({"model": name, "auroc": a, "auroc_lo": lo, "auroc_hi": hi,
                 "auprc": p, "brier": np.nan})

perf = pd.DataFrame(rows).sort_values("auroc", ascending=False)
perf.to_csv(R / "cv_performance.csv", index=False)
print("\n=== Cross-validated performance (out-of-fold) ===")
print(perf.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ------------------------------------------------- fit final model, score VUS
model.fit(Xp, y)
vus = m[(m["label"] == "vus")].copy()
vus["path_prob"] = model.predict_proba(prep(vus))[:, 1]

# tool agreement among REVEL/CADD/PolyPhen/SIFT (damaging vote thresholds)
thr = {"revel_score": 0.5, "cadd_phred": 20.0, "polyphen_score": 0.5, "sift_damaging": 0.95}
def votes(r):
    v = [int(r[c] >= t) for c, t in thr.items() if pd.notna(r[c])]
    return sum(v), len(v)
vv = vus.apply(votes, axis=1, result_type="expand")
vus["dmg_votes"], vus["n_tools"] = vv[0], vv[1]
vus["tools_unanimous"] = vus["dmg_votes"].isin([0]) | (vus["dmg_votes"] == vus["n_tools"])

# calibrated-probability confidence band (ACMG PP3/BP4-style tiers)
def tier(p):
    if p >= 0.90: return "likely_pathogenic_lean"
    if p >= 0.65: return "pathogenic_supporting"
    if p <= 0.10: return "likely_benign_lean"
    if p <= 0.35: return "benign_supporting"
    return "uncertain"
vus["call"] = vus["path_prob"].apply(tier)

out_cols = ["variation_id", "hgvs_g", "pos", "ref", "alt", "review_stars",
            "path_prob", "call", "dmg_votes", "n_tools", "tools_unanimous",
            "revel_score", "cadd_phred", "polyphen_score", "sift_damaging",
            "gnomad_af", "gnomad_popmax_af", "gnomad_hom"]
vus_out = vus[out_cols].sort_values("path_prob", ascending=False)
vus_out.to_csv(R / "brca1_vus_predictions.csv", index=False)

print(f"\nScored {len(vus_out)} VUS -> results/brca1_vus_predictions.csv")
print("\nCall distribution:")
print(vus_out["call"].value_counts().to_string())
print(f"\nConfident calls (prob>=0.9 or <=0.1): {((vus_out.path_prob>=0.9)|(vus_out.path_prob<=0.1)).sum()}")
print(f"Genuinely uncertain (0.35-0.65):        {vus_out['call'].eq('uncertain').sum()}")
