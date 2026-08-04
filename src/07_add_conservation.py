"""
07_add_conservation.py
Add evolutionary-conservation features (phyloP100way + phastCons100way) to
each BRCA1 missense SNV, read remotely from UCSC bigWig tracks (no download).

Output: data/processed/brca1_conservation.csv  (pos, phyloP100, phastCons100)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pyBigWig

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"

TRACKS = {
    "phyloP100": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phyloP100way/hg38.phyloP100way.bw",
    "phastCons100": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phastCons100way/hg38.phastCons100way.bw",
}

m = pd.read_csv(P / "brca1_features.csv")
lo, hi = int(m["pos"].min()), int(m["pos"].max())
print(f"Fetching conservation for chr17:{lo}-{hi} ({hi-lo} bp)")

cons = pd.DataFrame({"pos": m["pos"].unique()}).sort_values("pos")
for name, url in TRACKS.items():
    bw = pyBigWig.open(url)
    arr = np.array(bw.values("chr17", lo, hi + 1), dtype=float)  # index j -> pos lo+j
    bw.close()
    cons[name] = cons["pos"].map(lambda p: arr[p - lo])
    print(f"  {name}: non-null {cons[name].notna().sum()}/{len(cons)}, "
          f"mean {np.nanmean(cons[name]):.2f}")

cons.to_csv(P / "brca1_conservation.csv", index=False)
print(f"Written: {P/'brca1_conservation.csv'}")

# quick label-separation sanity check
lab = m[["pos", "label", "review_stars"]].merge(cons, on="pos")
clean = lab[(lab.review_stars >= 2) & lab.label.isin(["pathogenic", "benign"])]
print("\nphyloP100 by label (clean):")
print(clean.groupby("label")[["phyloP100", "phastCons100"]].mean().round(3).to_string())
