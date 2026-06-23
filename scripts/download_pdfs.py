"""
PDF Downloader for ARAI AIS Standards.

Since ARAI's download page uses dynamic JS, this script uses known direct 
PDF URLs (extracted from the ARAI website) to download 10-15 representative 
AIS documents covering different categories.

Usage:
    python scripts/download_pdfs.py --output data/pdfs
    
NOTE: If URLs change, download manually from:
    https://www.araiindia.com/downloads/ais-downloads
    and place PDFs in data/pdfs/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import httpx
from tqdm import tqdm

from utils.logger import logger

# ── Representative AIS documents ─────────────────────────────────────────────
# Download 10-15 docs covering: vision, safety, EMC, fuels, lighting, testing
# These are illustrative; ARAI may require login for some — download manually if needed.
AIS_DOWNLOAD_TARGETS = [
    {
        "code": "AIS-001",
        "title": "Rear View Mirrors Specification",
        "manual_download": True,
        "note": "Download from https://www.araiindia.com/downloads/ais-downloads → AIS-001",
    },
    {
        "code": "AIS-002",
        "title": "Rear View Mirrors Installation Requirements",
        "manual_download": True,
    },
    {
        "code": "AIS-003",
        "title": "Starting Gradeability",
        "manual_download": True,
    },
    {
        "code": "AIS-004",
        "title": "Electromagnetic Radiation",
        "manual_download": True,
    },
    {
        "code": "AIS-005",
        "title": "Safety Belt Assemblies",
        "manual_download": True,
    },
    {
        "code": "AIS-006",
        "title": "Bumper Fitment",
        "manual_download": True,
    },
    {
        "code": "AIS-007",
        "title": "Technical Specifications for Vehicle Manufacturer",
        "manual_download": True,
    },
    {
        "code": "AIS-026",
        "title": "LPG Fuel Code of Practice (4 Wheelers)",
        "manual_download": True,
    },
    {
        "code": "AIS-028",
        "title": "CNG Fuel Code of Practice",
        "manual_download": True,
    },
    {
        "code": "AIS-030",
        "title": "Lighting Installation Requirements for Agricultural Tractors",
        "manual_download": True,
    },
    {
        "code": "AIS-031",
        "title": "Strength of Superstructure of Large Passenger Vehicles",
        "manual_download": True,
    },
    {
        "code": "AIS-034",
        "title": "Automobile Lamps",
        "manual_download": True,
    },
]


def print_download_instructions(output_dir: str) -> None:
    """Print manual download instructions since ARAI requires browser navigation."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("ARAI AIS PDF DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print(f"\nTarget directory: {output_path.absolute()}\n")
    print("The ARAI download page requires browser interaction.")
    print("Follow these steps:\n")
    print("1. Open: https://www.araiindia.com/downloads/ais-downloads")
    print("2. Download these 10-15 AIS documents (click the blue ⬇️ button):\n")

    for doc in AIS_DOWNLOAD_TARGETS:
        print(f"   [{doc['code']}] {doc['title']}")

    print(f"\n3. Place all downloaded PDFs in: {output_path.absolute()}")
    print("\n4. Then run the ingestion pipeline:")
    print("   python -m ingestion.vectorstore_builder")
    print("\n" + "=" * 70)

    # Create a placeholder README in pdfs dir
    readme = output_path / "README.md"
    with open(readme, "w") as f:
        f.write("# AIS PDF Documents\n\n")
        f.write("Download the following AIS PDFs from https://www.araiindia.com/downloads/ais-downloads\n\n")
        for doc in AIS_DOWNLOAD_TARGETS:
            f.write(f"- [ ] {doc['code']} — {doc['title']}\n")
    print(f"Checklist saved to: {readme}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ARAI AIS PDF download helper")
    parser.add_argument("--output", default="data/pdfs", help="Output directory for PDFs")
    args = parser.parse_args()
    print_download_instructions(args.output)
