"""
02_fetch_features.py
Annotate the BRCA1 missense-SNV table with population-frequency and
computational-predictor features.

Sources (all queried live, no bulk downloads):
  - gnomAD v4 (GraphQL API): exome+genome AF, popmax AF, homozygote count
  - CADD v1.7 GRCh38 (remote tabix): raw + PHRED deleteriousness scores

Output: data/processed/brca1_features.csv  (one row per missense SNV)
"""
import json
import subprocess
import urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLINVAR = ROOT / "data" / "processed" / "brca1_clinvar.csv"
GNOMAD_JSON = ROOT / "data" / "raw" / "gnomad_brca1.json"
OUT = ROOT / "data" / "processed" / "brca1_features.csv"

CADD_URL = "https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs.tsv.gz"

# ---------------------------------------------------------------- load variants
df = pd.read_csv(CLINVAR)
mis = df[df["is_missense_snv"]].copy()
print(f"Missense SNVs to annotate: {len(mis)}")

# ------------------------------------------------------------------- gnomAD pull
def fetch_gnomad():
    query = """{ gene(gene_symbol:"BRCA1", reference_genome:GRCh38){
        variants(dataset: gnomad_r4){
            variant_id pos ref alt
            exome{ ac an af homozygote_count populations{ id ac an } }
            genome{ ac an af homozygote_count populations{ id ac an } }
        } } }"""
    req = urllib.request.Request(
        "https://gnomad.broadinstitute.org/api",
        data=json.dumps({"query": query}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.load(r)
    GNOMAD_JSON.write_text(json.dumps(d))
    return d["data"]["gene"]["variants"]

# ancestry groups whose per-population AF we max over for "popmax"
# (exclude bottleneck / small groups per gnomAD convention: keep major continental)
POPMAX_GROUPS = {"afr", "amr", "eas", "nfe", "sas", "fin", "asj", "mid", "remaining"}

def gnomad_row(v):
    ac = an = hom = 0
    pop_af = []
    for src in ("exome", "genome"):
        s = v.get(src)
        if not s:
            continue
        ac += s.get("ac") or 0
        an += s.get("an") or 0
        hom += s.get("homozygote_count") or 0
        for p in (s.get("populations") or []):
            pid = p["id"].lower()
            if pid in POPMAX_GROUPS and (p.get("an") or 0) > 0:
                pop_af.append((p["ac"] or 0) / p["an"])
    global_af = ac / an if an else 0.0
    popmax_af = max(pop_af) if pop_af else 0.0
    return {"gnomad_ac": ac, "gnomad_an": an, "gnomad_af": global_af,
            "gnomad_popmax_af": popmax_af, "gnomad_hom": hom}

print("Fetching gnomAD v4 (BRCA1 gene)...")
gv = fetch_gnomad()
gmap = {}
for v in gv:
    key = (v["pos"], v["ref"], v["alt"])
    gmap[key] = gnomad_row(v)
print(f"  gnomAD variants: {len(gv)}")

# --------------------------------------------------------------------- CADD pull
lo, hi = int(mis["pos"].min()), int(mis["pos"].max())
region = f"17:{lo}-{hi}"
print(f"Fetching CADD v1.7 for {region} via remote tabix...")
out = subprocess.run(["tabix", CADD_URL, region], capture_output=True, text=True, timeout=300)
cadd = {}
for line in out.stdout.splitlines():
    c, pos, ref, alt, raw, phred = line.split("\t")
    cadd[(int(pos), ref, alt)] = (float(raw), float(phred))
print(f"  CADD SNV entries in region: {len(cadd)}")

# ------------------------------------------------------------------------- join
def annotate(r):
    key = (r["pos"], r["ref"], r["alt"])
    g = gmap.get(key, {"gnomad_ac": 0, "gnomad_an": 0, "gnomad_af": 0.0,
                       "gnomad_popmax_af": 0.0, "gnomad_hom": 0})
    craw, cphred = cadd.get(key, (None, None))
    return pd.Series({**g, "cadd_raw": craw, "cadd_phred": cphred,
                      "in_gnomad": key in gmap})

feat = mis.join(mis.apply(annotate, axis=1))
feat.to_csv(OUT, index=False)

print(f"\nWritten: {OUT}  ({len(feat)} rows)")
print(f"  present in gnomAD:      {feat['in_gnomad'].sum()}")
print(f"  have CADD score:        {feat['cadd_phred'].notna().sum()}")
print(f"  gnomAD AF > 0:          {(feat['gnomad_af'] > 0).sum()}")
print("\nCADD PHRED by label (mean):")
print(feat.groupby('label')['cadd_phred'].mean().round(2).to_string())
print("\ngnomAD AF by label (mean):")
print(feat.groupby('label')['gnomad_af'].mean().to_string())
