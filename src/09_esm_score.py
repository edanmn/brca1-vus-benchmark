"""
09_esm_score.py
Compute an ESM-2 zero-shot variant-effect score (log-likelihood ratio) for
every BRCA1 missense SNV.

Method (WT-marginals, standard for zero-shot VEP):
  - tile the 1863-aa BRCA1 protein into overlapping <=1022 windows
  - run each window once through ESM-2, take log-softmax over the 20 AAs
  - for each residue, use the window where it is most central
  - LLR(variant) = logP(mutant_aa) - logP(wild-type_aa)   (more negative = more damaging)

We use the single LLR *score* (not raw 1280-d embeddings) as one model feature:
with only ~359 training labels, high-dimensional embeddings would overfit badly.

Output: data/processed/brca1_esm.csv  (pos, ref, alt, esm_llr)
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
FASTA = ROOT / "data" / "raw" / "brca1_P38398.fasta"
MODEL = os.environ.get("ESM_MODEL", "facebook/esm2_t33_650M_UR50D")

dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {dev} | model: {MODEL}")

seq = "".join(l.strip() for l in FASTA.read_text().splitlines() if not l.startswith(">"))
L = len(seq)
print(f"BRCA1 length: {L} aa")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForMaskedLM.from_pretrained(MODEL).to(dev).eval()

# tile with overlap so every residue gets a near-central window
W = 1000
starts = sorted(set([0] + list(range(0, max(1, L - W + 1), W // 2)) + [max(0, L - W)]))
tiles = [(s, min(s + W, L)) for s in starts]
print(f"Tiles: {tiles}")

# per-residue log-prob vector over amino acids, taken from best (most central) tile
AAs = list("ACDEFGHIKLMNPQRSTVWY")
aa_tok = {a: tok.convert_tokens_to_ids(a) for a in AAs}
logp = np.full((L, len(AAs)), np.nan)
central = np.full(L, -1)  # centrality score of the tile currently assigned

@torch.no_grad()
def run_tile(s, e):
    enc = tok(seq[s:e], return_tensors="pt").to(dev)
    logits = model(**enc).logits[0]              # [tokens, vocab], token 0 = <cls>
    lsm = torch.log_softmax(logits, dim=-1).cpu().numpy()
    for i in range(s, e):
        cen = min(i - s, e - 1 - i)               # distance to nearest tile edge
        if cen > central[i]:
            central[i] = cen
            tpos = 1 + (i - s)                     # +1 for <cls>
            logp[i] = [lsm[tpos, aa_tok[a]] for a in AAs]

for (s, e) in tiles:
    run_tile(s, e)
    print(f"  scored tile {s}-{e}")

aa_idx = {a: k for k, a in enumerate(AAs)}
def llr(ppos, wt, mut):
    if pd.isna(ppos): return np.nan
    i = int(ppos) - 1
    if not (0 <= i < L) or wt not in aa_idx or mut not in aa_idx: return np.nan
    return float(logp[i, aa_idx[mut]] - logp[i, aa_idx[wt]])

prot = pd.read_csv(P / "brca1_protein.csv")
prot["esm_llr"] = prot.apply(lambda r: llr(r.protein_pos, r.aa_wt, r.aa_mut), axis=1)
out = prot[["pos", "ref", "alt", "esm_llr"]]
out.to_csv(P / "brca1_esm.csv", index=False)

print(f"\nWritten: {P/'brca1_esm.csv'}")
print(f"  ESM LLR computed: {out['esm_llr'].notna().sum()} / {len(out)}")

# label separation sanity check
lab = pd.read_csv(P / "brca1_features.csv")[["pos", "ref", "alt", "label", "review_stars"]]
chk = lab.merge(out, on=["pos", "ref", "alt"])
clean = chk[(chk.review_stars >= 2) & chk.label.isin(["pathogenic", "benign"])]
print("\nESM LLR by label (clean, lower=more damaging):")
print(clean.groupby("label")["esm_llr"].mean().round(3).to_string())
