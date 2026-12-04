"""
STEP 2: SIGNAL PREPROCESSING
==============================
Loads ECG from your local MIT-BIH AFDB files,
applies digital filters, detects R-peaks, segments
into 30-second windows, assigns AFib/Normal labels,
and extracts HRV features.

Usage:
    python 02_preprocess.py
"""

import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt
from pathlib import Path
from tqdm import tqdm
import warnings
import json

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# ★ YOUR LOCAL DATASET PATH
# ─────────────────────────────────────────────
RAW_DIR = Path(r"A:\afib_pipeline\mit-bih-atrial-fibrillation-database-1.0.0 (1)\files")

# ─── Output folders ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
WIN_DIR = BASE_DIR / "data" / "windows"
FEAT_DIR = BASE_DIR / "data" / "features"

WIN_DIR.mkdir(parents=True, exist_ok=True)
FEAT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Signal parameters ────────────────────────────────────────────────────────
FS = 250
WINDOW_SEC = 30
WINDOW_SAMP = FS * WINDOW_SEC  # 7500 samples
OVERLAP = 0.5
STEP_SAMP = int(WINDOW_SAMP * (1 - OVERLAP))  # 3750 = 15 sec step
LEAD_INDEX = 1

AFIB_LABEL = 1
NORMAL_LABEL = 0

# 21 records confirmed to have .dat + .hea + .atr
RECORDS = [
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
]


# ─── Filters ──────────────────────────────────────────────────────────────────
def bandpass_filter(signal, fs=FS, low=0.5, high=40.0):
    sos = butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def notch_filter(signal, fs=FS, freq=50.0, Q=30.0):
    b, a = iirnotch(freq, Q, fs)
    return filtfilt(b, a, signal)


def normalize(signal):
    mu, sigma = signal.mean(), signal.std()
    return (signal - mu) / (sigma + 1e-8)


# ─── Annotation helpers ───────────────────────────────────────────────────────
def is_afib_label(raw_label: str) -> bool:
    """
    MIT-BIH AFDB stores rhythm annotations as '(AFIB', '(AFL', '(N', '(J' etc.
    The leading '(' is the PhysioNet rhythm-change marker.
    We match any label that contains 'AFIB' or 'AF' after stripping punctuation.
    """
    cleaned = (
        raw_label.strip().replace("\x00", "").upper().lstrip("(").strip()
    )  # strip null bytes e.g. "AF\x00"
    return cleaned in ("AFIB", "AF", "AFL")  # AFL = atrial flutter, also irregular


def load_rhythm_annotations(record_id):
    """
    Returns (sample_positions, rhythm_labels) arrays.
    Labels are 'AFIB' or 'NORMAL'.
    Prints the unique raw labels found so you can verify.
    """
    ann = wfdb.rdann(str(RAW_DIR / record_id), extension="atr")

    unique_raw = set(ann.aux_note)
    # Filter out empty strings for display
    unique_display = {r for r in unique_raw if r.strip()}
    print(f"     Ann labels  : {unique_display}")

    labels = []
    for raw in ann.aux_note:
        labels.append("AFIB" if is_afib_label(raw) else "NORMAL")

    return ann.sample, np.array(labels)


def get_window_afib_fraction(start, end, ann_samples, ann_labels):
    total = end - start
    afib_n = 0
    for s in range(start, end, FS):
        idx = int(np.searchsorted(ann_samples, s, side="right")) - 1
        if idx >= 0 and ann_labels[idx] == "AFIB":
            afib_n += FS
    return min(afib_n / total, 1.0)


# ─── HRV feature extraction ───────────────────────────────────────────────────
def extract_hrv_features(rpeaks, start, end, fs=FS):
    mask = (rpeaks >= start) & (rpeaks < end)
    rp_win = rpeaks[mask]

    if len(rp_win) < 3:
        return dict(
            rr_mean=np.nan, sdnn=np.nan, rmssd=np.nan, pnn50=np.nan, hr_mean=np.nan
        )

    rr = np.diff(rp_win) / fs * 1000.0
    diffs = np.diff(rr)

    return {
        "rr_mean": float(rr.mean()),
        "sdnn": float(np.std(rr, ddof=1)),
        "rmssd": float(np.sqrt(np.mean(diffs**2))),
        "pnn50": float(np.sum(np.abs(diffs) > 50) / max(len(diffs), 1) * 100),
        "hr_mean": float(60000.0 / rr.mean()),
    }


# ─── Per-record pipeline ──────────────────────────────────────────────────────
def process_record(record_id):
    print(f"\n  ── Record {record_id} ──")

    for ext in [".dat", ".hea", ".atr"]:
        if not (RAW_DIR / f"{record_id}{ext}").exists():
            print(f"     SKIP — {ext} not found")
            return [], [], []

    try:
        record = wfdb.rdrecord(str(RAW_DIR / record_id), channels=[LEAD_INDEX])
        ecg_raw = record.p_signal[:, 0].astype(np.float64)
    except Exception as e:
        print(f"     SKIP — could not read record: {e}")
        return [], [], []

    n = len(ecg_raw)
    print(f"     Samples : {n}  ({n / FS / 3600:.2f} hours)")

    try:
        ann_samples, ann_labels = load_rhythm_annotations(record_id)
    except Exception as e:
        print(f"     SKIP — could not read annotations: {e}")
        return [], [], []

    afib_pct = np.sum(ann_labels == "AFIB") / max(len(ann_labels), 1) * 100
    print(f"     AFib    : {afib_pct:.1f}% of annotated segments")

    ecg_filt = bandpass_filter(notch_filter(ecg_raw))

    try:
        _, peaks_info = nk.ecg_peaks(ecg_filt, sampling_rate=FS, method="pantompkins")
        rpeaks = peaks_info["ECG_R_Peaks"]
        print(f"     R-peaks : {len(rpeaks)}")
    except Exception as e:
        print(f"     SKIP — R-peak detection failed: {e}")
        return [], [], []

    windows_ecg, windows_label, windows_feat = [], [], []

    for start in range(0, n - WINDOW_SAMP + 1, STEP_SAMP):
        end = start + WINDOW_SAMP
        frac = get_window_afib_fraction(start, end, ann_samples, ann_labels)

        if frac >= 0.80:
            label = AFIB_LABEL
        elif frac <= 0.20:
            label = NORMAL_LABEL
        else:
            continue  # skip ambiguous windows

        feats = extract_hrv_features(rpeaks, start, end)
        feats.update(
            {
                "record": record_id,
                "start_sec": round(start / FS, 2),
                "label": label,
                "afib_frac": round(frac, 3),
            }
        )

        windows_ecg.append(normalize(ecg_filt[start:end]).astype(np.float32))
        windows_label.append(label)
        windows_feat.append(feats)

    afib_n = sum(1 for l in windows_label if l == AFIB_LABEL)
    normal_n = sum(1 for l in windows_label if l == NORMAL_LABEL)
    print(
        f"     Windows : {len(windows_label)} total  (AFIB={afib_n}, NORMAL={normal_n})"
    )

    return windows_ecg, windows_label, windows_feat


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  AFib Pipeline — Step 2: Preprocessing")
    print("=" * 60)
    print(f"\nDataset : {RAW_DIR}")
    print(f"Records : {len(RECORDS)} records\n")

    all_ecg, all_labels, all_feats = [], [], []
    skipped = []

    for rec_id in tqdm(RECORDS, desc="Processing records"):
        ecg_w, lbls, feats = process_record(rec_id)
        if not ecg_w:
            skipped.append(rec_id)
            continue
        all_ecg.extend(ecg_w)
        all_labels.extend(lbls)
        all_feats.extend(feats)

    if skipped:
        print(f"\n  Skipped records: {skipped}")

    if not all_ecg:
        print("\nERROR: No windows extracted. Check RAW_DIR path.")
        return

    X_ecg = np.stack(all_ecg, axis=0)
    y = np.array(all_labels, dtype=np.int8)
    feat_df = pd.DataFrame(all_feats)

    print(f"\n{'─'*55}")
    print(f"  Total windows : {len(y)}")
    print(f"  AFib          : {int(y.sum())}  ({y.mean()*100:.1f}%)")
    print(f"  Normal        : {int((1-y).sum())}  ({(1-y.mean())*100:.1f}%)")
    print(f"  ECG array     : {X_ecg.shape}  ({X_ecg.nbytes/1e6:.1f} MB)")
    print(f"{'─'*55}")

    np.save(WIN_DIR / "X_ecg.npy", X_ecg)
    np.save(WIN_DIR / "y.npy", y)
    feat_df.to_csv(FEAT_DIR / "hrv_features.csv", index=False)

    processed = [r for r in RECORDS if r not in skipped]
    with open(WIN_DIR / "metadata.json", "w") as f:
        json.dump(
            {
                "fs": FS,
                "window_sec": WINDOW_SEC,
                "window_samples": WINDOW_SAMP,
                "overlap": OVERLAP,
                "records": processed,
                "skipped": skipped,
                "n_windows": int(len(y)),
                "n_afib": int(y.sum()),
                "n_normal": int((1 - y).sum()),
            },
            f,
            indent=2,
        )

    print(f"\nSaved:")
    print(f"  {WIN_DIR / 'X_ecg.npy'}")
    print(f"  {WIN_DIR / 'y.npy'}")
    print(f"  {FEAT_DIR / 'hrv_features.csv'}")
    print(f"  {WIN_DIR / 'metadata.json'}")
    print(f"\nNext: run  03_train_models.py")


if __name__ == "__main__":
    main()
