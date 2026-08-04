"""
08_fetch_protein.py
Fetch protein position + amino-acid change for every BRCA1 missense SNV
from the MANE Select transcript (ENST00000357654), via Ensembl VEP REST.

Also downloads the BRCA1 canonical protein sequence (UniProt P38398).

Outputs:
  data/processed/brca1_protein.csv   (pos, ref, alt, protein_pos, aa_wt, aa_mut)
  data/raw/brca1_P38398.fasta
"""
import json, time, urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "processed" / "brca1_features.csv"
OUT = ROOT / "data" / "processed" / "brca1_protein.csv"
FASTA = ROOT / "data" / "raw" / "brca1_P38398.fasta"
MANE = "ENST00000357654"
URL = "https://rest.ensembl.org/vep/human/region"

# --- protein sequence (UniProt P38398, canonical BRCA1, 1863 aa) ---
if not FASTA.exists():
    seq = urllib.request.urlopen("https://rest.uniprot.org/uniprotkb/P38398.fasta", timeout=60).read().decode()
    FASTA.write_text(seq)
aa_seq = "".join(l.strip() for l in FASTA.read_text().splitlines() if not l.startswith(">"))
print(f"BRCA1 protein length: {len(aa_seq)} aa")

df = pd.read_csv(FEAT)
variants = [f'17 {int(r.pos)} . {r.ref} {r.alt}' for r in df.itertuples()]

def post(batch):
    req = urllib.request.Request(URL, data=json.dumps({"variants": batch}).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)

def extract(rec):
    tcs = rec.get("transcript_consequences", [])
    pool = [t for t in tcs if t.get("transcript_id") == MANE] or tcs
    for t in pool:
        if t.get("amino_acids") and "/" in t["amino_acids"] and t.get("protein_start"):
            wt, mut = t["amino_acids"].split("/")[:2]
            return int(t["protein_start"]), wt, mut
    return None, None, None

rows, B = [], 200
for i in range(0, len(variants), B):
    for attempt in range(4):
        try:
            res = post(variants[i:i+B]); break
        except Exception as e:
            print(f"  batch {i//B} retry {attempt}: {e}"); time.sleep(2*(attempt+1))
    else:
        print(f"  batch {i//B} FAILED"); continue
    for rec in res:
        p = rec["input"].split()
        ppos, wt, mut = extract(rec)
        rows.append({"pos": int(p[1]), "ref": p[3], "alt": p[4],
                     "protein_pos": ppos, "aa_wt": wt, "aa_mut": mut})
    print(f"  batch {i//B+1}/{(len(variants)+B-1)//B} ({len(rows)} rows)")
    time.sleep(0.4)

out = pd.DataFrame(rows).drop_duplicates(subset=["pos", "ref", "alt"])
# sanity: does aa_wt match the UniProt sequence at protein_pos?
def check(r):
    if pd.isna(r.protein_pos): return None
    i = int(r.protein_pos) - 1
    return (0 <= i < len(aa_seq)) and (aa_seq[i] == r.aa_wt)
out["wt_matches_seq"] = out.apply(check, axis=1)
out.to_csv(OUT, index=False)
print(f"\nWritten: {OUT} ({len(out)} rows)")
print(f"  with protein annotation: {out['protein_pos'].notna().sum()}")
print(f"  WT aa matches UniProt seq: {out['wt_matches_seq'].sum()} / {out['protein_pos'].notna().sum()}")
