"""
STEP 2: SIGNAL PREPROCESSING — SHDB-AF (PhysioNet streaming)
=============================================================
Streams each record directly from PhysioNet (no local 8 GB download),
applies digital filters, detects R-peaks, segments into 30-second
windows, assigns AFib/Normal labels, and extracts HRV features.

Key differences from the MIT-BIH AFDB version
----------------------------------------------
  • Source       : SHDB-AF v1.0.1 (125 Hz, 24-hour Holters, 2 leads)
  • Sampling rate: 200 Hz  (dataset was resampled from 125 Hz to 200 Hz in v1.0.1)
  • Window size  : 30 s × 200 Hz = 6 000 samples  (was 7 500 for MIT-BIH @ 250 Hz)
  • Lead used    : ECG1 (channel 0, modified CC5 lead)
  • Records      : 98 annotated records (3-digit IDs "001"–"143")
  • Streaming    : wfdb pn_dir="shdb-af/1.0.1" — no local download needed

Requirements:
    pip install numpy pandas wfdb neurokit2 scipy tqdm

Usage:
    python 02_preprocess_shdb.py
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
import time

warnings.filterwarnings("ignore")

# ─── PhysioNet streaming identifier ──────────────────────────────────────────
# wfdb uses this string as the remote path prefix when pn_dir is supplied.
PN_DIR = "shdb-af/1.0.1"

# ─── Output folders ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
WIN_DIR  = BASE_DIR / "data" / "windows"
FEAT_DIR = BASE_DIR / "data" / "features"

WIN_DIR.mkdir(parents=True, exist_ok=True)
FEAT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Signal parameters ────────────────────────────────────────────────────────
FS          = 200   # SHDB-AF v1.0.1 resamples to 200 Hz (confirmed by wfdb header)
WINDOW_SEC  = 30
WINDOW_SAMP = FS * WINDOW_SEC             # 6 000 samples per window
OVERLAP     = 0.5
STEP_SAMP   = int(WINDOW_SAMP * (1 - OVERLAP))  # 3 000 samples = 15 s step
LEAD_INDEX  = 0                           # ECG1 = modified CC5

AFIB_LABEL   = 1
NORMAL_LABEL = 0

# ─── 98 annotated records ─────────────────────────────────────────────────────
RECORDS = [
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
    SHDB-AF rhythm labels in aux_note:
        (AFIB   atrial fibrillation   ← positive class
        (AFL    atrial flutter        ← also positive (irregular, same clinical significance)
        (AT     atrial tachycardia
        (PAT    other SVT
        (NOD    intranodal tachycardia
        (N      other / NSR           ← negative class
    We map AFIB and AFL → positive, everything else → negative.
    """
    cleaned = raw_label.strip().replace("\x00", "").upper().lstrip("(").strip()
    return cleaned in ("AFIB", "AF", "AFL")


def load_rhythm_annotations(record_id):
    """
    Streams the .atr file from PhysioNet and returns
    (sample_positions, rhythm_labels) as SPARSE rhythm-change markers.

    SHDB-AF (like MIT-BIH) uses transition-style annotations: only the
    FIRST beat of each rhythm block carries a non-empty aux_note; all
    subsequent beats have aux_note == ''.  We therefore:
      1. Keep only the beats where aux_note is non-empty  →  transition points.
      2. Label each transition 'AFIB' or 'NORMAL'.
      3. Return the sparse (samples, labels) arrays.

    get_window_afib_fraction already uses searchsorted on these sparse
    arrays, so it correctly forward-fills each label until the next
    transition — no further changes needed there.

    Bug that was fixed: the old code built a label for EVERY beat, so the
    ~99.99 % of beats with aux_note=='' were all classified 'NORMAL',
    making afib_pct and window fractions always read 0 %.
    """
    ann = wfdb.rdann(record_id, extension="atr", pn_dir=PN_DIR)

    unique_display = {r for r in ann.aux_note if r.strip()}
    print(f"     Ann labels  : {unique_display}")

    # ── Keep only rhythm-change beats (non-empty aux_note) ────────────────────
    transition_samples = []
    transition_labels  = []
    for sample, raw_label in zip(ann.sample, ann.aux_note):
        if raw_label.strip():                          # skip empty-string beats
            label = "AFIB" if is_afib_label(raw_label) else "NORMAL"
            transition_samples.append(sample)
            transition_labels.append(label)

    if not transition_samples:
        # Fallback: no rhythm markers found — treat entire record as NORMAL
        print(f"     WARNING: no rhythm markers found; treating as all-NORMAL")
        return np.array([0]), np.array(["NORMAL"])

    return np.array(transition_samples), np.array(transition_labels)


def get_window_afib_fraction(start, end, ann_samples, ann_labels):
    """
    Fraction of samples in [start, end) that lie under an AFIB beat annotation.
    Probes every 1-second block; each probe inherits the label of the most
    recent annotation at or before that sample (searchsorted interval lookup).
    Works for both beat-level (SHDB-AF) and rhythm-change (MIT-BIH) annotation styles.
    """
    total   = end - start
    afib_n  = 0
    for s in range(start, end, FS):
        idx = int(np.searchsorted(ann_samples, s, side="right")) - 1
        if idx >= 0 and ann_labels[idx] == "AFIB":
            afib_n += min(FS, end - s)   # don't overshoot the window boundary
    return min(afib_n / total, 1.0)


# ─── HRV feature extraction ───────────────────────────────────────────────────
def extract_hrv_features(rpeaks, start, end, fs=FS):
    mask   = (rpeaks >= start) & (rpeaks < end)
    rp_win = rpeaks[mask]

    if len(rp_win) < 3:
        return dict(rr_mean=np.nan, sdnn=np.nan, rmssd=np.nan,
                    pnn50=np.nan, hr_mean=np.nan)

    rr    = np.diff(rp_win) / fs * 1000.0   # ms
    diffs = np.diff(rr)

    return {
        "rr_mean": float(rr.mean()),
        "sdnn":    float(np.std(rr, ddof=1)),
        "rmssd":   float(np.sqrt(np.mean(diffs**2))),
        "pnn50":   float(np.sum(np.abs(diffs) > 50) / max(len(diffs), 1) * 100),
        "hr_mean": float(60000.0 / rr.mean()),
    }


# ─── Per-record pipeline ──────────────────────────────────────────────────────
def process_record(record_id):
    print(f"\n  ── Record {record_id} ──")

    # ── Stream signal (with retry) ───────────────────────────────────────────
    ecg_raw = None
    for attempt in range(1, 6):
        try:
            record  = wfdb.rdrecord(record_id, pn_dir=PN_DIR, channels=[LEAD_INDEX])
            ecg_raw = record.p_signal[:, 0].astype(np.float64)
            break
        except Exception as e:
            wait = 2 ** attempt          # 2, 4, 8, 16, 32 s
            print(f"     Stream attempt {attempt}/5 failed: {e}")
            if attempt < 5:
                print(f"     Retrying in {wait}s…")
                time.sleep(wait)
    if ecg_raw is None:
        print(f"     SKIP — all 5 stream attempts failed")
        return [], [], []

    n = len(ecg_raw)
    print(f"     Samples : {n}  ({n / FS / 3600:.2f} hours)")

    # ── Stream annotations (with retry) ─────────────────────────────────────
    ann_samples = ann_labels = None
    for attempt in range(1, 6):
        try:
            ann_samples, ann_labels = load_rhythm_annotations(record_id)
            break
        except Exception as e:
            wait = 2 ** attempt
            print(f"     Ann attempt {attempt}/5 failed: {e}")
            if attempt < 5:
                print(f"     Retrying in {wait}s…")
                time.sleep(wait)
    if ann_samples is None:
        print(f"     SKIP — all 5 annotation attempts failed")
        return [], [], []

    # Compute AFib time coverage using the sparse transition arrays.
    # searchsorted finds the most-recent transition at or before each 1-second
    # probe point — identical forward-fill logic to get_window_afib_fraction.
    if len(ann_samples) > 0:
        probe_points  = np.arange(0, n, FS)
        probe_idx     = np.searchsorted(ann_samples, probe_points, side="right") - 1
        # Clamp: probes before the first transition inherit the first label
        probe_idx     = np.clip(probe_idx, 0, len(ann_labels) - 1)
        afib_coverage = np.sum(ann_labels[probe_idx] == "AFIB") / max(len(probe_idx), 1)
        afib_pct      = afib_coverage * 100
    else:
        afib_pct = 0.0
    print(f"     AFib    : {afib_pct:.1f}% of recording time")

    # ── Filter ────────────────────────────────────────────────────────────────
    ecg_filt = bandpass_filter(notch_filter(ecg_raw))

    # ── R-peak detection ──────────────────────────────────────────────────────
    try:
        _, peaks_info = nk.ecg_peaks(ecg_filt, sampling_rate=FS, method="pantompkins")
        rpeaks = peaks_info["ECG_R_Peaks"]
        print(f"     R-peaks : {len(rpeaks)}")
    except Exception as e:
        print(f"     SKIP — R-peak detection failed: {e}")
        return [], [], []

    # ── Window extraction ─────────────────────────────────────────────────────
    windows_ecg, windows_label, windows_feat = [], [], []

    for start in range(0, n - WINDOW_SAMP + 1, STEP_SAMP):
        end  = start + WINDOW_SAMP
        frac = get_window_afib_fraction(start, end, ann_samples, ann_labels)

        if frac >= 0.80:
            label = AFIB_LABEL
        elif frac <= 0.20:
            label = NORMAL_LABEL
        else:
            continue   # skip ambiguous windows

        feats = extract_hrv_features(rpeaks, start, end)
        feats.update({
            "record":    record_id,
            "start_sec": round(start / FS, 2),
            "label":     label,
            "afib_frac": round(frac, 3),
        })

        windows_ecg.append(normalize(ecg_filt[start:end]).astype(np.float32))
        windows_label.append(label)
        windows_feat.append(feats)

    afib_n  = sum(1 for lbl in windows_label if lbl == AFIB_LABEL)
    normal_n = sum(1 for lbl in windows_label if lbl == NORMAL_LABEL)
    print(f"     Windows : {len(windows_label)} total  "
          f"(AFIB={afib_n}, NORMAL={normal_n})")

    return windows_ecg, windows_label, windows_feat


# ─── Batch helpers ────────────────────────────────────────────────────────────
BATCH_SIZE  = 15          # records per batch  (~10-14 min each on a good connection)
BATCH_DIR   = BASE_DIR / "data" / "batches"
BATCH_DIR.mkdir(parents=True, exist_ok=True)

PROGRESS_FILE = BATCH_DIR / "progress.json"   # tracks which batches are done


def batch_path(batch_idx: int):
    return BATCH_DIR / f"batch_{batch_idx:03d}.npz"


def save_batch(batch_idx, ecg_list, label_list, feat_list, record_ids, skipped):
    """Persist one batch to disk immediately after processing."""
    X   = np.stack(ecg_list, axis=0)
    y   = np.array(label_list, dtype=np.int8)
    df  = pd.DataFrame(feat_list)

    path = batch_path(batch_idx)
    np.savez_compressed(path, X_ecg=X, y=y)
    df.to_csv(str(path).replace(".npz", "_feats.csv"), index=False)

    print(f"\n  ✓ Batch {batch_idx:03d} saved → {path.name}  "
          f"({len(y)} windows, AFIB={int(y.sum())}, NORMAL={int((1-y).sum())})")
    return {"records": record_ids, "skipped": skipped,
            "n_windows": int(len(y)), "n_afib": int(y.sum())}


def load_progress():
    if PROGRESS_FILE.exists():
        return json.loads(PROGRESS_FILE.read_text())
    return {"completed_batches": [], "all_skipped": []}


def save_progress(progress):
    PROGRESS_FILE.write_text(json.dumps(progress, indent=2))


def merge_all_batches(progress):
    """
    After all batches finish, merge every .npz and _feats.csv into the
    final X_ecg.npy / y.npy / hrv_features.csv / metadata.json used by
    03_train_models_shdb.py.
    """
    print("\n" + "="*55)
    print("  Merging all batches into final output files…")
    print("="*55)

    all_X, all_y, all_feats = [], [], []
    completed = sorted(progress["completed_batches"])

    for b_idx in completed:
        p = batch_path(b_idx)
        data = np.load(p)
        all_X.append(data["X_ecg"])
        all_y.append(data["y"])
        feat_csv = str(p).replace(".npz", "_feats.csv")
        all_feats.append(pd.read_csv(feat_csv))

    X_ecg   = np.concatenate(all_X,   axis=0)
    y       = np.concatenate(all_y,   axis=0)
    feat_df = pd.concat(all_feats, ignore_index=True)

    print(f"\n  Total windows : {len(y)}")
    print(f"  AFib          : {int(y.sum())}  ({y.mean()*100:.1f}%)")
    print(f"  Normal        : {int((1-y).sum())}  ({(1-y.mean())*100:.1f}%)")
    print(f"  ECG array     : {X_ecg.shape}  ({X_ecg.nbytes/1e6:.1f} MB)")

    np.save(WIN_DIR / "X_ecg.npy", X_ecg)
    np.save(WIN_DIR / "y.npy",     y)
    feat_df.to_csv(FEAT_DIR / "hrv_features.csv", index=False)

    all_skipped   = progress["all_skipped"]
    all_processed = [r for r in RECORDS if r not in all_skipped]
    with open(WIN_DIR / "metadata.json", "w") as f:
        json.dump({
            "dataset":        "shdb-af/1.0.1",
            "fs":             FS,
            "window_sec":     WINDOW_SEC,
            "window_samples": WINDOW_SAMP,
            "overlap":        OVERLAP,
            "lead":           "ECG1 (CC5, channel 0, 200 Hz resampled)",
            "records":        all_processed,
            "skipped":        all_skipped,
            "n_windows":      int(len(y)),
            "n_afib":         int(y.sum()),
            "n_normal":       int((1 - y).sum()),
        }, f, indent=2)

    print(f"\nFinal files saved:")
    print(f"  {WIN_DIR / 'X_ecg.npy'}")
    print(f"  {WIN_DIR / 'y.npy'}")
    print(f"  {FEAT_DIR / 'hrv_features.csv'}")
    print(f"  {WIN_DIR / 'metadata.json'}")
    print(f"\nNext: run  03_train_models_shdb.py")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  SHDB-AF Pipeline — Step 2: Preprocessing (streaming)")
    print("=" * 60)
    print(f"\nSource     : PhysioNet — {PN_DIR}")
    print(f"Records    : {len(RECORDS)} annotated records")
    print(f"Batch size : {BATCH_SIZE} records per batch")
    print(f"Batch dir  : {BATCH_DIR}")
    print(f"FS         : {FS} Hz  |  Window: {WINDOW_SEC}s ({WINDOW_SAMP} samples)")
    print(f"Step       : {STEP_SAMP} samples ({WINDOW_SEC*(1-OVERLAP):.0f}s, {OVERLAP*100:.0f}% overlap)\n")

    progress = load_progress()
    completed = set(progress["completed_batches"])

    # Split RECORDS into fixed batches
    batches = [RECORDS[i:i+BATCH_SIZE] for i in range(0, len(RECORDS), BATCH_SIZE)]
    print(f"Batches    : {len(batches)} total  "
          f"({len(completed)} already done, {len(batches)-len(completed)} remaining)\n")

    for b_idx, batch_records in enumerate(batches):

        if b_idx in completed:
            print(f"  [SKIP] Batch {b_idx:03d} already processed — loading from disk")
            continue

        print(f"\n{'='*60}")
        print(f"  BATCH {b_idx:03d} / {len(batches)-1}  "
              f"({batch_records[0]} – {batch_records[-1]})")
        print(f"{'='*60}")

        batch_ecg, batch_labels, batch_feats, batch_skipped = [], [], [], []

        for rec_id in tqdm(batch_records, desc=f"Batch {b_idx:03d}"):
            ecg_w, lbls, feats = process_record(rec_id)
            if not ecg_w:
                batch_skipped.append(rec_id)
            else:
                batch_ecg.extend(ecg_w)
                batch_labels.extend(lbls)
                batch_feats.extend(feats)

        if not batch_ecg:
            print(f"  WARNING: Batch {b_idx:03d} yielded no windows — "
                  f"all records skipped: {batch_skipped}")
            # Still mark as completed so we don't retry forever;
            # skipped records are logged and can be retried manually.

        else:
            processed_ids = [r for r in batch_records if r not in batch_skipped]
            save_batch(b_idx, batch_ecg, batch_labels, batch_feats,
                       processed_ids, batch_skipped)

        # Update and flush progress immediately so a crash here loses at most
        # this batch, not all prior work.
        progress["completed_batches"].append(b_idx)
        progress["all_skipped"].extend(batch_skipped)
        save_progress(progress)

    # ── All batches done — merge into final files ──────────────────────────────
    if len(progress["completed_batches"]) == len(batches):
        merge_all_batches(progress)
    else:
        remaining = [i for i in range(len(batches))
                     if i not in set(progress["completed_batches"])]
        print(f"\n  Still pending batches: {remaining}")
        print(f"  Re-run the script to continue from where you left off.")


if __name__ == "__main__":
    main()
