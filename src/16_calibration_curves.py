"""
16_calibration_curves.py
Generate calibration curves for all predictors against functional ground truth.

Shows how well-calibrated each predictor is (do predicted probabilities match
observed frequencies?) against the SGE assay.

Output: docs/figures/fig_calibration_comparison.pdf
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
R = ROOT / "results"

# Load data
m = pd.read_csv(P / "brca1_matrix.csv")
m = m.merge(pd.read_csv(P / "brca1_conservation.csv"), on="pos", how="left")
m = m.merge(pd.read_csv(P / "brca1_esm.csv"), on=["pos", "ref", "alt"], how="left")
am = pd.read_csv(P / "alphamissense_brca1.tsv", sep="\t", header=None, comment="#",
                 names=["c","pos","ref","alt","g","u","t","pv","alphamissense","cl"])
m = m.merge(am[["pos","ref","alt","alphamissense"]].drop_duplicates(["pos","ref","alt"]),
            on=["pos","ref","alt"], how="left")

FULL = ["revel_score","cadd_phred","polyphen_score","sift_damaging",
        "gnomad_af","gnomad_popmax_af","gnomad_hom","phyloP100","phastCons100",
        "esm_llr","alphamissense"]

def prep(df):
    X = df[FULL].copy()
    for c in ["gnomad_af","gnomad_popmax_af"]:
        X[c] = np.log10(X[c].clip(lower=1e-8))
    X["gnomad_hom"] = np.log10(X["gnomad_hom"].clip(lower=0)+1)
    return X.to_numpy()

# Train meta-classifier
train = m[(m.review_stars>=2) & m.label.isin(["pathogenic","benign"])].copy()
ytr = (train.label=="pathogenic").astype(int).to_numpy()
train_keys = set(zip(train.pos, train.ref, train.alt))

base = HistGradientBoostingClassifier(
    max_depth=3, max_iter=200, learning_rate=0.05,
    l2_regularization=1.0, min_samples_leaf=10, random_state=42)
mdl = CalibratedClassifierCV(base, method="sigmoid", cv=5).fit(prep(train), ytr)

# Load SGE functional data
rev = pd.read_csv(P / "revel_brca1.csv").dropna(subset=["grch38_pos"])
lift = {(int(r.hg19_pos), r.ref, r.alt): int(r.grch38_pos)
        for r in rev.itertuples() if pd.notna(r.hg19_pos)}
fd = pd.read_csv(ROOT / "data" / "raw" / "findlay_suppTable1.csv", skiprows=2, low_memory=False)
fd = fd.rename(columns={"position (hg19)":"hg19_pos","reference":"ref","alt":"alt","func.class":"func_class"})
fd = fd[fd.chromosome.astype(str).str.replace("chr","")=="17"].copy()
fd["hg19_pos"] = pd.to_numeric(fd.hg19_pos, errors="coerce")
fd = fd.dropna(subset=["hg19_pos"])
fd["pos"] = fd.apply(lambda r: lift.get((int(r.hg19_pos), r.ref, r.alt)), axis=1)
fd = fd.dropna(subset=["pos"])
fd["pos"] = fd.pos.astype(int)
fd["y"] = fd.func_class.str.upper().map({"LOF":1, "FUNC":0})

# Join and get held-out set
val = m.merge(fd[["pos","ref","alt","y"]], on=["pos","ref","alt"], how="inner")
val = val.dropna(subset=["y"])
val = val[[k not in train_keys for k in zip(val.pos, val.ref, val.alt)]].copy()
val["meta"] = mdl.predict_proba(prep(val))[:, 1]

y_true = val.y.astype(int).to_numpy()

# Compute calibration curves for each predictor
predictors = {
    "Meta-classifier": val["meta"].to_numpy(),
    "AlphaMissense": val["alphamissense"].to_numpy(),
    "REVEL": val["revel_score"].to_numpy(),
    # CADD PHRED is not a probability. Rescaling by /40 is an arbitrary device
    # purely to place it on a [0,1] axis; PHRED reaches 50 here, so we must clip
    # or brier_score_loss is fed values >1. Its Brier is NOT comparable to the
    # genuinely probabilistic scores and is reported only as a rough reference.
    "CADD (rescaled)": np.clip(val["cadd_phred"].to_numpy() / 40.0, 0, 1),
}

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')

    fig, ax = plt.subplots(figsize=(8, 7))

    colors = {'Meta-classifier': '#d62728', 'AlphaMissense': '#1f77b4',
              'REVEL': '#ff7f0e', 'CADD (rescaled)': '#2ca02c'}

    for name, scores in predictors.items():
        mask = ~np.isnan(scores)
        if mask.sum() < 10:
            continue

        # Compute calibration curve
        prob_true, prob_pred = calibration_curve(
            y_true[mask], scores[mask], n_bins=10, strategy='quantile')

        # Plot
        ax.plot(prob_pred, prob_true, 's-', label=name,
                color=colors.get(name, 'gray'), linewidth=2, markersize=6, alpha=0.8)

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.5, label='Perfect calibration')

    ax.set_xlabel('Predicted probability (binned)', fontsize=12)
    ax.set_ylabel('Observed frequency (SGE LOF)', fontsize=12)
    ax.set_title('Calibration against SGE functional ground truth\n(held-out variants, n={})'.format(len(val)),
                 fontsize=13, pad=15)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')

    plt.tight_layout()

    fig_path = ROOT / "docs" / "figures" / "fig_calibration_comparison.pdf"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, bbox_inches='tight', dpi=300)
    print(f"✓ Calibration figure saved to: {fig_path}")

    # Also compute Brier scores
    print("\n=== Brier Scores vs SGE (lower = better) ===")
    from sklearn.metrics import brier_score_loss
    for name, scores in predictors.items():
        mask = ~np.isnan(scores)
        brier = brier_score_loss(y_true[mask], scores[mask])
        print(f"  {name:20s}: {brier:.3f}")

except ImportError:
    print("Matplotlib not available; skipping figure generation.")
except Exception as e:
    print(f"Error generating calibration figure: {e}")
