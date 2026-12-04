"""
STEP 1: PROJECT SETUP & VERIFY LOCAL FILES
============================================
Run this first. Creates all folders and verifies your local
MIT-BIH AFDB files are accessible. No download needed.

Usage:
    python 01_setup_and_download.py
"""

import sys
import wfdb
from pathlib import Path

# ─────────────────────────────────────────────
# ★ YOUR LOCAL DATASET PATH
# ─────────────────────────────────────────────
RAW_DIR = Path(r"A:\afib_pipeline\mit-bih-atrial-fibrillation-database-1.0.0 (1)\files")

# ─────────────────────────────────────────────
# PROJECT FOLDER STRUCTURE
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent

DIRS = {
    "data/raw": BASE_DIR / "data" / "raw",
    "data/processed": BASE_DIR / "data" / "processed",
    "data/features": BASE_DIR / "data" / "features",
    "data/windows": BASE_DIR / "data" / "windows",
    "models": BASE_DIR / "models",
    "results": BASE_DIR / "results",
    "logs": BASE_DIR / "logs",
}

# ── Record audit (based on your actual files folder) ──────────────────────────
# SKIPPED — no .dat signal file:
#   00735  → only .atr / .hea / .qrs       (no signal data)
#   03665  → only .atr / .hea / .qrs       (no signal data)
#   07859  → only .atr / .qrsc             (no .dat, no .hea)
#   08378  → only .hea / .qrs              (corrupted .atr filename: "n8278 atr")
# ──────────────────────────────────────────────────────────────────────────────
ALL_RECORDS = [
    "04015",
    "04043",
    "04048",
    "04126",
    "04746",
    "04908",
    "04936",
    "05091",
    "05121",
    "05261",
    "06426",
    "06453",
    "06995",
    "07162",
    "07879",
    "07910",
    "08215",
    "08219",
    "08405",
    "08434",
    "08455",
]  # 21 complete records with .dat + .hea + .atr

# Full usable dataset
RECORDS = ALL_RECORDS


def create_folders():
    print("Creating project folder structure...")
    for name, path in DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {name}")
    print()


def verify_local_files():
    print(f"Verifying local dataset at:")
    print(f"  {RAW_DIR}\n")

    if not RAW_DIR.exists():
        print("  ✗ ERROR: Path does not exist!")
        print("  Check that RAW_DIR in this script matches your actual folder path.")
        sys.exit(1)

    good, bad = [], []
    for rec_id in RECORDS:
        dat = RAW_DIR / f"{rec_id}.dat"
        hea = RAW_DIR / f"{rec_id}.hea"
        atr = RAW_DIR / f"{rec_id}.atr"
        ok = dat.exists() and hea.exists() and atr.exists()
        missing = []
        if not dat.exists():
            missing.append(".dat")
        if not hea.exists():
            missing.append(".hea")
        if not atr.exists():
            missing.append(".atr")
        status = "✓" if ok else "✗"
        miss_str = f"  ← missing: {', '.join(missing)}" if missing else ""
        print(f"  {status}  {rec_id}{miss_str}")
        (good if ok else bad).append(rec_id)

    print()
    print(f"  Complete : {len(good)} records")
    if bad:
        print(f"  Broken   : {len(bad)} records — {bad}")
        print("  These will be skipped automatically in script 02.")
    else:
        print(f"  ✓ All {len(good)} records verified. Ready to preprocess!")


def verify_wfdb_version():
    print(f"wfdb version : {wfdb.__version__}")
    major = int(wfdb.__version__.split(".")[0])
    if major < 4:
        print("  WARNING: wfdb >= 4.0.0 recommended. Run: pip install --upgrade wfdb")
    else:
        print("  ✓ wfdb version OK")
    print()


if __name__ == "__main__":
    print("=" * 60)
    print("  AFib Detection Pipeline — Step 1: Setup & Verify")
    print("=" * 60)
    print()

    verify_wfdb_version()
    create_folders()
    verify_local_files()

    print("Next step: run  02_preprocess.py")
