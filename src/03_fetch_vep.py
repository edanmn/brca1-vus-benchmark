"""
03_fetch_vep.py
Fetch SIFT and PolyPhen-2 scores for every BRCA1 missense SNV via the
Ensembl VEP REST API (batch POST, 200 variants/request).

Scores are taken from the BRCA1 MANE Select transcript (ENST00000357654).
Output: data/processed/brca1_vep.csv  (pos, ref, alt, sift_score, polyphen_score)
"""
import json
import time
import urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "processed" / "brca1_features.csv"
OUT = ROOT / "data" / "processed" / "brca1_vep.csv"

MANE = "ENST00000357654"   # BRCA1 MANE Select / canonical transcript
URL = "https://rest.ensembl.org/vep/human/region"

df = pd.read_csv(FEAT)
variants = [f'17 {int(r.pos)} . {r.ref} {r.alt}' for r in df.itertuples()]
print(f"Missense variants to query in VEP: {len(variants)}")


def post_batch(batch):
    payload = json.dumps({"variants": batch}).encode()
    req = urllib.request.Request(
        URL, data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def extract(rec):
    """Return (sift, polyphen) from the MANE transcript, else best missense tc."""
    tcs = rec.get("transcript_consequences", [])
    mane = [t for t in tcs if t.get("transcript_id") == MANE]
    pool = mane if mane else [t for t in tcs if "sift_score" in t or "polyphen_score" in t]
    for t in pool:
        if "sift_score" in t or "polyphen_score" in t:
            return t.get("sift_score"), t.get("polyphen_score")
    return None, None


rows = []
B = 200
for i in range(0, len(variants), B):
    batch = variants[i:i + B]
    for attempt in range(4):
        try:
            res = post_batch(batch)
            break
        except Exception as e:
            print(f"  batch {i//B} retry {attempt}: {e}")
            time.sleep(2 * (attempt + 1))
    else:
        print(f"  batch {i//B} FAILED"); continue
    for rec in res:
        parts = rec["input"].split()
        pos, ref, alt = int(parts[1]), parts[3], parts[4]
        sift, poly = extract(rec)
        rows.append({"pos": pos, "ref": ref, "alt": alt,
                     "sift_score": sift, "polyphen_score": poly})
    print(f"  batch {i//B + 1}/{(len(variants)+B-1)//B} done ({len(rows)} rows)")
    time.sleep(0.4)   # be polite to the API

out = pd.DataFrame(rows).drop_duplicates(subset=["pos", "ref", "alt"])
out.to_csv(OUT, index=False)
print(f"\nWritten: {OUT}  ({len(out)} rows)")
print(f"  have SIFT:     {out['sift_score'].notna().sum()}")
print(f"  have PolyPhen: {out['polyphen_score'].notna().sum()}")
