"""
01_parse_clinvar.py
Parse BRCA1 records out of the ClinVar GRCh38 VCF into a clean labeled table.

Output columns:
  chrom, pos, ref, alt, allele_id, variation_id, hgvs_g,
  clnsig_raw, review_status, review_stars, consequence,
  label      -> {pathogenic, benign, vus, other}
  is_missense_snv (bool)
"""
import gzip
import re
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VCF = ROOT / "data" / "raw" / "clinvar.vcf.gz"
OUT = ROOT / "data" / "processed" / "brca1_clinvar.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ClinVar review status -> star rating (ACMG/ClinVar convention)
STARS = {
    "practice_guideline": 4,
    "reviewed_by_expert_panel": 3,
    "criteria_provided,_multiple_submitters,_no_conflicts": 2,
    "criteria_provided,_conflicting_classifications": 1,
    "criteria_provided,_conflicting_interpretations": 1,
    "criteria_provided,_single_submitter": 1,
    "no_assertion_criteria_provided": 0,
    "no_assertion_provided": 0,
    "no_classification_provided": 0,
    "no_classifications_from_unflagged_records": 0,
}


def parse_info(info: str) -> dict:
    d = {}
    for field in info.split(";"):
        if "=" in field:
            k, v = field.split("=", 1)
            d[k] = v
        else:
            d[field] = True
    return d


def label_of(clnsig: str) -> str:
    s = clnsig.lower()
    # order matters: check VUS / conflicting first
    if "conflicting" in s:
        return "other"  # conflicting -> not a clean training label
    if "uncertain_significance" in s or s == "uncertain_risk_allele":
        return "vus"
    has_path = "pathogenic" in s          # matches pathogenic & likely_pathogenic
    has_benign = "benign" in s            # matches benign & likely_benign
    if has_path and not has_benign:
        return "pathogenic"
    if has_benign and not has_path:
        return "benign"
    return "other"


def consequence_of(info: dict) -> str:
    mc = info.get("MC", "")
    # MC looks like SO:0001583|missense_variant,SO:0001627|intron_variant
    terms = re.findall(r"\|([a-z_]+)", mc)
    return terms[0] if terms else ""


rows = []
with gzip.open(VCF, "rt") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        if "GENEINFO=BRCA1:" not in line:
            continue
        cols = line.rstrip("\n").split("\t")
        chrom, pos, vid, ref, alt = cols[0], cols[1], cols[2], cols[3], cols[4]
        info = parse_info(cols[7])
        clnsig = info.get("CLNSIG", "")
        review = info.get("CLNREVSTAT", "")
        cons = consequence_of(info)
        vc = info.get("CLNVC", "")
        is_snv = vc == "single_nucleotide_variant"
        rows.append({
            "chrom": chrom,
            "pos": int(pos),
            "ref": ref,
            "alt": alt,
            "allele_id": info.get("ALLELEID", ""),
            "variation_id": vid,
            "hgvs_g": info.get("CLNHGVS", ""),
            "clnsig_raw": clnsig,
            "review_status": review,
            "review_stars": STARS.get(review, 0),
            "consequence": cons,
            "label": label_of(clnsig),
            "is_missense_snv": is_snv and cons == "missense_variant",
        })

rows.sort(key=lambda r: r["pos"])
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# ---- summary ----
from collections import Counter
print(f"Total BRCA1 records parsed: {len(rows)}")
print(f"Written to: {OUT}")

lab = Counter(r["label"] for r in rows)
print("\nLabel breakdown (all variant types):")
for k, v in lab.most_common():
    print(f"  {k:12s} {v}")

mis = [r for r in rows if r["is_missense_snv"]]
print(f"\nMissense SNVs: {len(mis)}")
labm = Counter(r["label"] for r in mis)
for k, v in labm.most_common():
    print(f"  {k:12s} {v}")

print("\nMissense SNVs with >=2 review stars (clean labels for training):")
clean = [r for r in mis if r["review_stars"] >= 2]
labc = Counter(r["label"] for r in clean)
for k, v in labc.most_common():
    print(f"  {k:12s} {v}")
