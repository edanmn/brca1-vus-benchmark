"""
15_feature_importance.py
Compute and visualize feature importance for the 11-feature meta-classifier.

Outputs: results/feature_importance.csv
         docs/figures/fig_feature_importance.pdf (if matplotlib available)
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
R = ROOT / "results"
R.mkdir(exist_ok=True)

# Load data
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

FEATURE_NAMES = {
    "revel_score": "REVEL",
    "cadd_phred": "CADD",
    "polyphen_score": "PolyPhen-2",
    "sift_damaging": "SIFT",
    "gnomad_af": "gnomAD AF",
    "gnomad_popmax_af": "gnomAD popmax AF",
    "gnomad_hom": "gnomAD homozygotes",
    "phyloP100": "phyloP (conservation)",
    "phastCons100": "phastCons (conservation)",
    "esm_llr": "ESM-2 (LLR)",
    "alphamissense": "AlphaMissense"
}

def prep(df):
    X = df[FULL].copy()
    for c in ["gnomad_af","gnomad_popmax_af"]:
        X[c] = np.log10(X[c].clip(lower=1e-8))
    X["gnomad_hom"] = np.log10(X["gnomad_hom"].clip(lower=0)+1)
    return X.to_numpy()

# Train model
train = m[(m.review_stars>=2) & m.label.isin(["pathogenic","benign"])].copy()
ytr = (train.label=="pathogenic").astype(int).to_numpy()

base = HistGradientBoostingClassifier(
    max_depth=3, max_iter=200, learning_rate=0.05,
    l2_regularization=1.0, min_samples_leaf=10, random_state=42)

# Train base model (not calibrated for feature importance)
base.fit(prep(train), ytr)

# Get permutation importance (most reliable for HGBT)
print("Computing permutation importance (may take a minute)...")
perm_result = permutation_importance(base, prep(train), ytr,
                                     n_repeats=10, random_state=42, n_jobs=-1)

# Create results dataframe
results = []
for i, feat in enumerate(FULL):
    results.append({
        "feature": FEATURE_NAMES[feat],
        "feature_code": feat,
        "perm_importance_mean": perm_result.importances_mean[i],
        "perm_importance_std": perm_result.importances_std[i]
    })

df_imp = pd.DataFrame(results).sort_values("perm_importance_mean", ascending=False)
df_imp.to_csv(R / "feature_importance.csv", index=False)

print("\n=== Feature Importance (11-feature meta-classifier) ===")
print("Based on permutation importance (10 repeats)")
print(df_imp[["feature", "perm_importance_mean", "perm_importance_std"]]
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print(f"\nResults saved to: {R / 'feature_importance.csv'}")

# Try to create a simple plot if matplotlib is available
try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    y_pos = np.arange(len(df_imp))
    ax.barh(y_pos, df_imp.perm_importance_mean.values,
            xerr=df_imp.perm_importance_std.values,
            align='center', alpha=0.7, color='steelblue')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_imp.feature.values)
    ax.invert_yaxis()
    ax.set_xlabel('Permutation Importance (mean ± std)')
    ax.set_title('Feature Importance: 11-Feature Meta-Classifier')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()

    fig_path = ROOT / "docs" / "figures" / "fig_feature_importance.pdf"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, bbox_inches='tight')
    print(f"Figure saved to: {fig_path}")

except ImportError:
    print("\nMatplotlib not available; skipping figure generation.")
