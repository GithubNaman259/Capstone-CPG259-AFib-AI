"""
STEP 1: PROJECT SETUP — SHDB-AF (PhysioNet streaming)
=======================================================
Run this first. Creates all folders and verifies that PhysioNet
is reachable. Records are streamed on-demand in step 2 — you do
NOT need to download the 8 GB dataset locally.

Requirements:
    pip install wfdb requests

Usage:
    python 01_setup_shdb.py
"""

import sys
import wfdb
from pathlib import Path

# ─── PhysioNet streaming base URL ────────────────────────────────────────────
# wfdb.rdrecord / wfdb.rdann accept a full URL prefix; they download only the
# specific record files they need (.hea + .dat + .atr) into a temp cache.
PHYSIONET_DB = "https://physionet.org/files/shdb-af/1.0.1"

# ─── Project folder structure ─────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent

DIRS = {
    "data/windows":  BASE_DIR / "data" / "windows",
    "data/features": BASE_DIR / "data" / "features",
    "models":        BASE_DIR / "models",
    "results":       BASE_DIR / "results",
    "logs":          BASE_DIR / "logs",
}

# ─── 98 records that have .atr rhythm annotations (from dataset file listing) ──
# Records 053 057 058 059 060 061 063 066-069 079-081 083 085 087 088 090
# 092-101 104 etc. have only .qrs (no .atr) — those are the 30 unannotated ones.
ANNOTATED_RECORDS = [
    "001", "002", "003", "004", "005", "006", "007", "008", "009", "010",
    "011", "012", "013", "014", "015", "017", "018", "019", "020", "021",
    "022", "023", "024", "025", "026", "027", "028", "029", "031", "032",
    "033", "034", "035", "036", "037", "038", "039", "040", "041", "042",
    "043", "045", "046", "047", "048", "049", "050", "051", "052", "054",
    "055", "056", "062", "064", "065", "070", "071", "073", "077", "084",
    "086", "102", "103", "105", "106", "107", "108", "109", "110", "111",
    "112", "113", "114", "115", "116", "117", "118", "122", "124", "125",
    "126", "127", "128", "129", "130", "131", "132", "133", "134", "135",
    "136", "137", "138", "139", "140", "141", "142", "143",
]  # 98 records


def create_folders():
    print("Creating project folder structure...")
    for name, path in DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {name}")
    print()


def verify_physionet_connection():
    """Stream a tiny header file to confirm PhysioNet is reachable."""
    print("Verifying PhysioNet connection (streaming test)...")
    try:
        rec = wfdb.rdheader("001", pn_dir="shdb-af/1.0.1")
        print(f"  ✓ Connected — record 001: {rec.n_sig} channels @ {rec.fs} Hz")
        print(f"    Sig names : {rec.sig_name}")
        print(f"    Duration  : {rec.sig_len / rec.fs / 3600:.2f} h")
    except Exception as e:
        print(f"  ✗ Could not reach PhysioNet: {e}")
        print("    Check your internet connection or VPN settings.")
        sys.exit(1)
    print()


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
    print("  SHDB-AF Pipeline — Step 1: Setup & Verify")
    print("=" * 60)
    print()

    verify_wfdb_version()
    verify_physionet_connection()
    create_folders()

    print(f"Dataset    : SHDB-AF v1.0.1 (PhysioNet, streamed on demand)")
    print(f"Records    : {len(ANNOTATED_RECORDS)} annotated records (of 128 total)")
    print(f"No 8 GB download needed — files fetched per-record in step 2.")
    print()
    print("Next step: run  02_preprocess_shdb.py")
