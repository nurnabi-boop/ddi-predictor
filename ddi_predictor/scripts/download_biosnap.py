"""
Download the BIOSNAP ChChMiner drug-drug interaction dataset.

Source: https://snap.stanford.edu/biodata/datasets/10001/10001-ChChMiner.html
  • 1,514 drugs
  • 48,514 drug-drug interactions (all considered significant)

The script downloads, unzips, and converts the data into the CSV format
expected by data/dataset.py so you can train on the full dataset.

Run
---
    python scripts/download_biosnap.py --out-dir data/biosnap/

Note
----
The BIOSNAP file does not include SMILES.  This script cross-references
DrugBank IDs against PubChem CID to retrieve canonical SMILES via the
PubChem REST API (rate-limited, may take several minutes for 1500+ drugs).
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import time
import zipfile
from pathlib import Path
from typing import Optional

import urllib.request

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

BIOSNAP_URL = (
    "https://snap.stanford.edu/biodata/datasets/10001/files/ChChMiner.zip"
)
PUBCHEM_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/property/CanonicalSMILES/JSON"


def download_biosnap(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "ChChMiner.zip"

    logger.info("Downloading BIOSNAP ChChMiner from %s …", BIOSNAP_URL)
    urllib.request.urlretrieve(BIOSNAP_URL, zip_path)
    logger.info("Downloaded → %s", zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    logger.info("Extracted to %s", out_dir)


def fetch_smiles(drug_name: str) -> Optional[str]:
    """Fetch canonical SMILES from PubChem by drug name."""
    url = PUBCHEM_URL.format(name=urllib.parse.quote(drug_name))
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            import json
            data = json.loads(resp.read())
            return data["PropertyTable"]["Properties"][0]["CanonicalSMILES"]
    except Exception:
        return None


def convert(out_dir: Path) -> None:
    """Convert BIOSNAP TSV files to the project CSV format."""
    import urllib.parse

    # BIOSNAP files
    interaction_file = next(out_dir.glob("*ChChMiner*edges*"), None) or \
                       next(out_dir.glob("*.tsv"), None)
    if interaction_file is None:
        logger.error("Could not find interaction TSV in %s", out_dir)
        return

    drugs_seen: dict[str, str] = {}   # name → smiles
    pairs: list[tuple] = []

    with open(interaction_file) as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            d1, d2 = row[0].strip(), row[1].strip()
            drugs_seen.setdefault(d1, "")
            drugs_seen.setdefault(d2, "")
            pairs.append((d1, d2))

    logger.info("Found %d unique drugs and %d interactions.", len(drugs_seen), len(pairs))

    # Fetch SMILES (rate-limited)
    logger.info("Fetching SMILES from PubChem (this may take a while)…")
    for i, name in enumerate(drugs_seen):
        if drugs_seen[name]:
            continue
        smi = fetch_smiles(name)
        if smi:
            drugs_seen[name] = smi
        if (i + 1) % 50 == 0:
            logger.info("  %d / %d drugs processed…", i + 1, len(drugs_seen))
        time.sleep(0.2)   # PubChem rate limit: 5 req/s

    # Write drugs CSV
    drugs_out = out_dir / "drugs.csv"
    with open(drugs_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["drugbank_id", "name", "smiles", "category"])
        for i, (name, smi) in enumerate(drugs_seen.items()):
            if smi:   # skip drugs without SMILES
                w.writerow([f"BIOSNAP{i:05d}", name, smi, "Unknown"])
    logger.info("Drugs CSV written → %s", drugs_out)

    # Write interactions CSV (all BIOSNAP interactions are significant)
    inter_out = out_dir / "interactions.csv"
    name_to_id = {
        name: f"BIOSNAP{i:05d}"
        for i, name in enumerate(drugs_seen)
        if drugs_seen[name]
    }
    with open(inter_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["drug1_id", "drug2_id", "severity", "description"])
        written = 0
        for d1, d2 in pairs:
            if d1 in name_to_id and d2 in name_to_id:
                w.writerow([name_to_id[d1], name_to_id[d2], 3,
                            "BIOSNAP known DDI"])
                written += 1
    logger.info("Interactions CSV written → %s  (%d pairs)", inter_out, written)
    logger.info(
        "\nTo train on the full dataset, update DEFAULT_DRUGS_CSV and "
        "DEFAULT_INTERACTIONS_CSV in data/dataset.py to point to:\n"
        "  %s\n  %s", drugs_out, inter_out
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BIOSNAP DDI dataset.")
    parser.add_argument("--out-dir", default="data/biosnap", help="Output directory.")
    parser.add_argument("--convert-only", action="store_true",
                        help="Skip download, just convert existing files.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if not args.convert_only:
        download_biosnap(out_dir)

    convert(out_dir)


if __name__ == "__main__":
    main()
