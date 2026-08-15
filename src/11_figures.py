"""
11_figures.py
Generate publication figures (vector PDF) from the real analysis outputs.

  fig1_pipeline.pdf        schematic of the annotation/training/evaluation pipeline
  fig2_roc.pdf             ROC vs SGE functional truth (all evaluable variants)
  fig3_auroc_subsets.pdf   AUROC by subset (all / VUS / disagreement) per method
  fig4_calibration.pdf     reliability diagram + calibrated VUS probability histogram

Colors: Okabe-Ito subset, validated colorblind-safe, assigned in fixed order.
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
FIG = ROOT / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.7, "axes.edgecolor": "#5a5a5a",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 8, "axes.labelcolor": "#1a1a1a",
    "axes.titlesize": 8.3, "axes.titleweight": "bold", "axes.titlepad": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.color": "#5a5a5a", "ytick.color": "#5a5a5a",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.fontsize": 6.8, "legend.frameon": False,
    "savefig.dpi": 300, "pdf.fonttype": 42, "figure.constrained_layout.use": True,
})
INK, MUTE, GRID, FAINT = "#1a1a1a", "#6a6a6a", "#c8c8c8", "#eceef0"
C = {"Meta-classifier": "#0072B2", "AlphaMissense": "#D55E00",
     "ESM-2": "#009E73", "REVEL": "#E69F00", "CADD": "#CC79A7",
     "PolyPhen-2": "#7a7a7a"}

def softgrid(ax, axis="both"):
    ax.grid(axis=axis, color=FAINT, lw=0.6)
    ax.set_axisbelow(True)

def panel_label(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left", color=INK)

# ------------------------------------------------------------------ load + model
m = pd.read_csv(P / "brca1_matrix.csv")
m = m.merge(pd.read_csv(P / "brca1_conservation.csv"), on="pos", how="left")
m = m.merge(pd.read_csv(P / "brca1_esm.csv"), on=["pos", "ref", "alt"], how="left")
am = pd.read_csv(P / "alphamissense_brca1.tsv", sep="\t", header=None, comment="#",
                 names=["c", "pos", "ref", "alt", "g", "u", "t", "pv", "alphamissense", "cl"])
am = am[["pos", "ref", "alt", "alphamissense"]].drop_duplicates(["pos", "ref", "alt"])
m = m.merge(am, on=["pos", "ref", "alt"], how="left")

FULL = ["revel_score", "cadd_phred", "polyphen_score", "sift_damaging",
        "gnomad_af", "gnomad_popmax_af", "gnomad_hom",
        "phyloP100", "phastCons100", "esm_llr", "alphamissense"]

def prep(df):
    X = df[FULL].copy()
    for c in ["gnomad_af", "gnomad_popmax_af"]:
        X[c] = np.log10(X[c].clip(lower=1e-8))
    X["gnomad_hom"] = np.log10(X["gnomad_hom"].clip(lower=0) + 1)
    return X.to_numpy()

def make():
    b = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
        l2_regularization=1.0, min_samples_leaf=10, random_state=42)
    return CalibratedClassifierCV(b, method="sigmoid", cv=5)

train = m[(m.review_stars >= 2) & m.label.isin(["pathogenic", "benign"])].copy()
ytr = (train.label == "pathogenic").astype(int).to_numpy()
model = make().fit(prep(train), ytr)

# SGE truth (Findlay) via REVEL liftover
rev = pd.read_csv(P / "revel_brca1.csv").dropna(subset=["grch38_pos"])
lift = {(int(r.hg19_pos), r.ref, r.alt): int(r.grch38_pos)
        for r in rev.itertuples() if pd.notna(r.hg19_pos)}
fd = pd.read_csv(ROOT / "data" / "raw" / "findlay_suppTable1.csv", skiprows=2, low_memory=False)
fd = fd.rename(columns={"position (hg19)": "hg19_pos", "reference": "ref", "alt": "alt",
                        "func.class": "func_class"})
fd = fd[fd.chromosome.astype(str).str.replace("chr", "") == "17"].copy()
fd["hg19_pos"] = pd.to_numeric(fd.hg19_pos, errors="coerce")
fd = fd.dropna(subset=["hg19_pos"])
fd["pos"] = fd.apply(lambda r: lift.get((int(r.hg19_pos), r.ref, r.alt)), axis=1)
fd = fd.dropna(subset=["pos"]); fd["pos"] = fd.pos.astype(int)
fd["sge_lof"] = fd.func_class.map(lambda c: 1 if "LOF" in str(c).upper()
                                  else (0 if "FUNC" in str(c).upper() else np.nan))
val = m.merge(fd[["pos", "ref", "alt", "sge_lof"]], on=["pos", "ref", "alt"], how="inner")
val = val.dropna(subset=["sge_lof"]).copy()
# leak-free: exclude the meta-classifier's training variants from the ROC set
train_keys = set(zip(train.pos, train.ref, train.alt))
val = val[[k not in train_keys for k in zip(val.pos, val.ref, val.alt)]].copy()
val["meta"] = model.predict_proba(prep(val))[:, 1]
y = val.sge_lof.astype(int).to_numpy()

SCORES = {"Meta-classifier": val.meta.to_numpy(),
          "AlphaMissense": val.alphamissense.to_numpy(),
          "ESM-2": -val.esm_llr.to_numpy(),   # lower LLR = more damaging
          "REVEL": val.revel_score.to_numpy(),
          "CADD": val.cadd_phred.to_numpy()}

# =====================================================================  FIGURE 1
def fig1():
    fig, ax = plt.subplots(figsize=(3.5, 4.7))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)

    def box(cx, cy, w, h, title, sub, fc, ec, lw=1.1):
        ax.add_patch(FancyBboxPatch((cx-w/2, cy-h/2), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.10", linewidth=lw,
            edgecolor=ec, facecolor=fc, mutation_aspect=0.62, zorder=3))
        ax.text(cx, cy+h*0.20, title, ha="center", va="center",
                fontsize=6.9, fontweight="bold", color=INK, zorder=4)
        ax.text(cx, cy-h*0.16, sub, ha="center", va="center",
                fontsize=5.5, color="#5c5c5c", linespacing=1.3, zorder=4)

    def arrow(p0, p1):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
            linewidth=1.3, color="#9aa0a6", shrinkA=1, shrinkB=1, zorder=2))

    BLUE_F, BLUE_E = "#e9f2fb", "#5b9bd5"
    PURP_F, PURP_E = "#f0eaf6", "#9575b5"
    GRAY_F, GRAY_E = "#f2f2f2", "#b3b3b3"
    GRN_F,  GRN_E  = "#e5f3ec", "#5cb589"

    box(5, 9.25, 9.0, 1.05, "ClinVar BRCA1 (GRCh38)",
        "6,350 missense SNVs\n359 labeled  ·  1,904 VUS", BLUE_F, BLUE_E)
    arrow((5, 8.72), (5, 8.02))
    box(5, 7.35, 9.4, 1.25, "Feature annotation  (11 features)",
        "gnomAD · CADD · REVEL · SIFT · PolyPhen\nphyloP/phastCons · ESM-2 · AlphaMissense", PURP_F, PURP_E)
    arrow((5, 6.72), (5, 6.02))
    box(5, 5.35, 8.8, 1.1, "Calibrated meta-classifier",
        "gradient-boosted; trained on\n359 high-confidence ClinVar labels", BLUE_F, "#2c7fb8", lw=1.5)
    box(2.5, 3.5, 4.0, 1.25, "Circular eval",
        "ClinVar\ncross-validation", GRAY_F, GRAY_E)
    box(7.5, 3.5, 4.0, 1.25, "Non-circular eval",
        "Findlay SGE  +  Starita HDR\nfunctional truth", GRN_F, GRN_E)
    arrow((3.9, 4.85), (2.9, 4.16))
    arrow((6.1, 4.85), (7.1, 4.16))
    arrow((5, 4.80), (5, 2.02))
    box(5, 1.4, 8.8, 1.05, "1,904 VUS scored",
        "calibrated probabilities  +  abstention tiers", BLUE_F, BLUE_E)
    fig.savefig(FIG / "fig1_pipeline.pdf"); plt.close(fig)

# =====================================================================  FIGURE 2
def fig2():
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    softgrid(ax)
    order = ["Meta-classifier", "AlphaMissense", "ESM-2", "REVEL", "CADD"]
    for name in order:
        s = SCORES[name]; ok = ~np.isnan(s)
        fpr, tpr, _ = roc_curve(y[ok], s[ok]); auc = roc_auc_score(y[ok], s[ok])
        if name == "Meta-classifier":
            ax.fill_between(fpr, tpr, color=C[name], alpha=0.07, zorder=1)
            lw, z = 2.4, 6
        else:
            lw, z = 1.4, 4
        ax.plot(fpr, tpr, color=C[name], lw=lw, label=f"{name} ({auc:.3f})",
                solid_capstyle="round", zorder=z)
    ax.plot([0, 1], [0, 1], color=MUTE, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.002)
    ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC vs SGE truth (held-out, leak-free, $n{=}1{,}760$)", fontsize=7.6)
    leg = ax.legend(loc="lower right", title="AUROC", title_fontsize=6.8,
                    handlelength=1.4, borderpad=0.3, labelspacing=0.35)
    leg.get_title().set_fontweight("bold")
    ax.set_aspect("equal")
    fig.savefig(FIG / "fig2_roc.pdf"); plt.close(fig)

# =====================================================================  FIGURE 3
def fig3():
    comp = pd.read_csv(ROOT / "results" / "revised_functional.csv")
    mmap = {"Meta-classifier": "Meta (GBDT, 11-feat)", "AlphaMissense": "AlphaMissense",
            "ESM-2": "ESM-2", "REVEL": "REVEL", "CADD": "CADD"}
    mmap["PolyPhen-2"] = "PolyPhen-2"
    disp = ["Meta-classifier", "AlphaMissense", "ESM-2", "REVEL", "CADD", "PolyPhen-2"]
    subs = [("all_heldout", "All (held-out)"), ("VUS", "VUS"),
            ("hard_CADDvsPP", "Hard (CADD/PolyPhen\nsplit)")]
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    softgrid(ax, axis="x")
    yb = np.arange(len(subs)); h = 0.13
    # faint band behind alternate groups for readability
    for j in range(len(subs)):
        if j % 2 == 1:
            ax.axhspan(j-0.45, j+0.45, color="#f6f7f8", zorder=0)
    def get(sub, meth):
        return comp[(comp.subset == sub) & (comp.method == mmap[meth])].auroc.iloc[0]
    for i, dname in enumerate(disp):
        vals = [get(s[0], dname) for s in subs]
        ax.barh(yb + (2.5 - i) * h, vals, height=h, color=C[dname], label=dname,
                edgecolor="white", linewidth=0.6, zorder=3)
        for yy, v in zip(yb + (2.5 - i) * h, vals):
            ax.text(v + 0.006, yy, f"{v:.2f}", va="center", ha="left",
                    fontsize=4.9, color="#333", zorder=4)
    ax.axvline(0.5, color=MUTE, lw=0.9, ls=(0, (4, 3)), zorder=2)
    ax.text(0.5, 1.015, "chance", fontsize=6, color=MUTE, ha="center", va="bottom",
            transform=ax.get_xaxis_transform())
    ax.set_yticks(yb); ax.set_yticklabels([s[1] for s in subs], fontweight="bold")
    ax.set_xlim(0.4, 1.0); ax.set_xlabel("AUROC vs SGE functional truth")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3,
              columnspacing=1.0, handletextpad=0.5, handleheight=0.9)
    fig.savefig(FIG / "fig3_auroc_subsets.pdf"); plt.close(fig)

# =====================================================================  FIGURE 4
def fig4():
    # average out-of-fold probabilities over 20 repeats (matches paper's Brier)
    Xtr = prep(train)
    stack = []
    for r in range(20):
        skf = StratifiedKFold(5, shuffle=True, random_state=r)
        stack.append(cross_val_predict(make(), Xtr, ytr, cv=skf, method="predict_proba")[:, 1])
    oof = np.mean(stack, axis=0)
    brier = brier_score_loss(ytr, oof)
    frac, mean = calibration_curve(ytr, oof, n_bins=8, strategy="quantile")
    vus = m[m.label == "vus"].copy()
    vp = model.predict_proba(prep(vus))[:, 1]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 4.6))

    # -- A: reliability --
    softgrid(a1)
    a1.plot([0, 1], [0, 1], color=MUTE, lw=0.8, ls=(0, (4, 3)), zorder=2)
    a1.plot(mean, frac, "-", color=C["Meta-classifier"], lw=1.8, zorder=4)
    a1.plot(mean, frac, "o", color=C["Meta-classifier"], ms=4.5,
            markeredgecolor="white", markeredgewidth=0.7, zorder=5)
    a1.set_xlim(0, 1); a1.set_ylim(0, 1)
    a1.set_xticks([0, .25, .5, .75, 1]); a1.set_yticks([0, .25, .5, .75, 1])
    a1.set_xlabel("Mean predicted probability"); a1.set_ylabel("Observed fraction path.")
    a1.set_title(f"Calibration vs ClinVar (Brier {brier:.3f})", fontsize=7.6)
    a1.set_aspect("equal"); panel_label(a1, "A")

    # -- B: VUS probability distribution, colored by tier --
    softgrid(a2, axis="y")
    BEN, UNC, PAT = "#2c7fb8", "#9a9a9a", "#D55E00"
    counts, edges = np.histogram(vp, bins=30, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    cols = [BEN if c < 0.35 else (PAT if c > 0.65 else UNC) for c in centers]
    a2.bar(centers, counts, width=(edges[1]-edges[0])*0.92, color=cols,
           edgecolor="white", linewidth=0.3, zorder=3)
    a2.set_xlim(0, 1); a2.set_xticks([0, .25, .5, .75, 1])
    a2.set_xlabel("Calibrated pathogenicity probability")
    a2.set_ylabel("Number of VUS")
    a2.set_title("Predicted probabilities for 1,904 VUS", fontsize=7.6)
    from matplotlib.patches import Patch
    a2.legend(handles=[Patch(color=BEN, label="benign-leaning"),
                       Patch(color=UNC, label="uncertain"),
                       Patch(color=PAT, label="path.-leaning")],
              loc="upper center", ncol=3, fontsize=6, handlelength=1.0,
              columnspacing=0.9, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    panel_label(a2, "B")
    fig.savefig(FIG / "fig4_calibration.pdf"); plt.close(fig)

fig1(); fig2(); fig3(); fig4()
print("Figures written to", FIG)
for f in sorted(FIG.glob("*.pdf")):
    print(" ", f.name, f"{f.stat().st_size//1024} KB")
