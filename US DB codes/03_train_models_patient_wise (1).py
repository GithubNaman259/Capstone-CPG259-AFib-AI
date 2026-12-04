"""
STEP 3: MODEL TRAINING  (Patient-Wise Split — no data leakage)
===============================================================
Trains two models:
  A) Random Forest on HRV features (fast baseline)
  B) CNN-LSTM hybrid on raw ECG + HRV features

KEY CHANGE vs previous version
-------------------------------
Previously: random window-level split → overlapping windows from the same
            patient appeared in both train and test → inflated metrics.
Now:        entire patients go exclusively to train / val / test.
            No window from a test patient ever touches training.

Split (21 patients):
  Train  (15 patients): 04015 04043 04048 04126 04746 04908 05091 05261
                        06426 06453 06995 07162 07879 07910 08215
  Val    ( 3 patients): 08219 08405 05121
  Test   ( 3 patients): 04936 08434 08455

Requirements:
    pip install numpy pandas scikit-learn tensorflow matplotlib seaborn joblib

Usage:
    python 03_train_models.py
"""

import numpy as np
import pandas as pd
import json
import joblib
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
    f1_score, accuracy_score, recall_score, precision_score,
)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers

warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
WIN_DIR   = BASE_DIR / "data" / "windows"
FEAT_DIR  = BASE_DIR / "data" / "features"
MODEL_DIR = BASE_DIR / "models"
RES_DIR   = BASE_DIR / "results"
LOG_DIR   = BASE_DIR / "logs"

for d in [MODEL_DIR, RES_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

HRV_FEATURES = ["rr_mean", "sdnn", "rmssd", "pnn50", "hr_mean"]

# ─── Patient-wise split definition ───────────────────────────────────────────
# Rationale for this grouping:
#   • Test patients were chosen to include one with heavy AFib (04936),
#     one borderline (08434), and one predominantly normal (08455).
#   • Val patients cover a similar range to give stable early-stopping signal.
#   • All remaining 15 patients go to training.
TRAIN_PATIENTS = [
    4015, 4043, 4048, 4126, 4746, 4908,
    5091, 5261, 6426, 6453, 6995, 7162,
    7879, 7910, 8215,
]
VAL_PATIENTS  = [8219, 8405, 5121]
TEST_PATIENTS = [4936, 8434, 8455]


# ─── Plotting helpers ─────────────────────────────────────────────────────────
def plot_confusion_matrix(cm, title, save_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "AFib"],
                yticklabels=["Normal", "AFib"],
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {Path(save_path).name}")


def plot_roc(fpr, tpr, auc, title, save_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2, color="#d62728", label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {Path(save_path).name}")


def plot_training_history(history, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["loss"],     label="Train")
    axes[0].plot(history.history["val_loss"], label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["accuracy"],     label="Train")
    axes[1].plot(history.history["val_accuracy"], label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("CNN-LSTM Training History", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {Path(save_path).name}")


def print_metrics(y_true, y_pred, y_prob, model_name):
    acc  = accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred, zero_division=0)
    spec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_prob)

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  {model_name:<41}│")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  Accuracy      : {acc*100:6.2f}%                │")
    print(f"  │  Sensitivity   : {sens*100:6.2f}%                │")
    print(f"  │  Specificity   : {spec*100:6.2f}%                │")
    print(f"  │  Precision     : {prec*100:6.2f}%                │")
    print(f"  │  F1-Score      : {f1*100:6.2f}%                │")
    print(f"  │  AUC-ROC       : {auc:.4f}                 │")
    print(f"  └─────────────────────────────────────────┘")

    return dict(accuracy=acc, sensitivity=sens, specificity=spec,
                precision=prec, f1=f1, auc=auc)


# ─── Data loading + patient-wise split ────────────────────────────────────────
def load_data():
    print("Loading preprocessed data...")
    X_ecg   = np.load(WIN_DIR / "X_ecg.npy")
    y       = np.load(WIN_DIR / "y.npy")
    feat_df = pd.read_csv(FEAT_DIR / "hrv_features.csv")
    with open(WIN_DIR / "metadata.json") as f:
        meta = json.load(f)
    print(f"  ECG windows  : {X_ecg.shape}")
    print(f"  Labels       : AFib={int(y.sum())}  Normal={int((1-y).sum())}")
    return X_ecg, y, feat_df, meta


def patient_wise_split(feat_df, y):
    """
    Returns boolean index arrays for train / val / test based on the
    'record' column in feat_df (which tracks which patient each window
    came from). No window appears in more than one split.
    """
    records = feat_df["record"].values

    # Validate that every patient in the data is accounted for
    all_defined = set(TRAIN_PATIENTS) | set(VAL_PATIENTS) | set(TEST_PATIENTS)
    found_in_data = set(records)
    unaccounted = found_in_data - all_defined
    if unaccounted:
        raise ValueError(
            f"These patients are in the data but not assigned to any split: "
            f"{sorted(unaccounted)}\n"
            f"Add them to TRAIN_PATIENTS, VAL_PATIENTS, or TEST_PATIENTS."
        )

    tr_mask = np.isin(records, TRAIN_PATIENTS)
    va_mask = np.isin(records, VAL_PATIENTS)
    te_mask = np.isin(records, TEST_PATIENTS)

    print(f"\n  Patient-wise split")
    print(f"  {'Split':<8} {'Patients':<55} {'Windows':>7}  {'AFib':>6}  {'Normal':>6}")
    print(f"  {'─'*8} {'─'*55} {'─'*7}  {'─'*6}  {'─'*6}")
    for name, mask, patients in [
        ("Train", tr_mask, TRAIN_PATIENTS),
        ("Val",   va_mask, VAL_PATIENTS),
        ("Test",  te_mask, TEST_PATIENTS),
    ]:
        n   = mask.sum()
        af  = int(y[mask].sum())
        nor = n - af
        plist = " ".join(str(p) for p in patients)
        print(f"  {name:<8} {plist:<55} {n:>7}  {af:>6}  {nor:>6}")

    return tr_mask, va_mask, te_mask


# ─────────────────────────────────────────────────────────────────────────────
# MODEL A: RANDOM FOREST  (patient-wise split)
# ─────────────────────────────────────────────────────────────────────────────
def train_random_forest(feat_df, y, tr_mask, te_mask):
    print("\n" + "=" * 60)
    print("  MODEL A: Random Forest on HRV Features")
    print("=" * 60)

    X_hrv = feat_df[HRV_FEATURES].copy()

    # Drop rows where any HRV feature is NaN — apply same mask to labels
    valid = X_hrv.notna().all(axis=1).values
    X_hrv = X_hrv.values

    X_tr = X_hrv[tr_mask & valid]
    y_tr = y[tr_mask & valid]
    X_te = X_hrv[te_mask & valid]
    y_te = y[te_mask & valid]

    print(f"  Train windows : {len(y_tr)}  (AFib={y_tr.sum()}, Normal={(1-y_tr).sum()})")
    print(f"  Test  windows : {len(y_te)}  (AFib={y_te.sum()}, Normal={(1-y_te).sum()})")

    print("  Training (100 trees)...")
    rf = RandomForestClassifier(
        n_estimators=100,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)

    y_pred = rf.predict(X_te)
    y_prob = rf.predict_proba(X_te)[:, 1]
    metrics = print_metrics(y_te, y_pred, y_prob, "Random Forest — patient-wise test")

    # Feature importance
    fi_df = pd.DataFrame({
        "feature":    HRV_FEATURES,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)

    print("\n  Feature importances:")
    for _, row in fi_df.iterrows():
        bar = "█" * int(row["importance"] * 40)
        print(f"    {row['feature']:10s} {bar} {row['importance']:.3f}")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(fi_df["feature"], fi_df["importance"], color="#4c72b0")
    ax.set_xlabel("Importance")
    ax.set_title("Random Forest — Feature Importance", fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(RES_DIR / "rf_feature_importance.png", dpi=150)
    plt.close(fig)
    print(f"    Saved: rf_feature_importance.png")

    cm = confusion_matrix(y_te, y_pred)
    plot_confusion_matrix(cm, "Random Forest — Confusion Matrix",
                          RES_DIR / "rf_confusion_matrix.png")
    fpr, tpr, _ = roc_curve(y_te, y_prob)
    plot_roc(fpr, tpr, metrics["auc"], "Random Forest — ROC Curve",
             RES_DIR / "rf_roc.png")

    joblib.dump(rf, MODEL_DIR / "random_forest.pkl")
    print(f"\n  Saved: models/random_forest.pkl")
    return rf, metrics


# ─────────────────────────────────────────────────────────────────────────────
# MODEL B: CNN-LSTM HYBRID  (patient-wise split)
# ─────────────────────────────────────────────────────────────────────────────
def build_cnn_lstm(window_samples, n_hrv):
    # ECG input branch
    ecg_in = layers.Input(shape=(window_samples, 1), name="ecg_input")

    # CNN branch — learns morphology (P-wave absence, f-waves, QRS shape)
    x = layers.Conv1D(32, 7, padding="same", activation="relu")(ecg_in)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(4)(x)

    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(4)(x)

    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    cnn_out = layers.GlobalAveragePooling1D(name="cnn_out")(x)

    # LSTM branch — learns temporal rhythm irregularity (RR variability)
    z = layers.Conv1D(32, 7, padding="same", activation="relu")(ecg_in)
    z = layers.MaxPooling1D(4)(z)
    z = layers.Conv1D(64, 5, padding="same", activation="relu")(z)
    z = layers.MaxPooling1D(8)(z)
    lstm_out = layers.LSTM(64, dropout=0.2, recurrent_dropout=0.1,
                           name="lstm_out")(z)

    # HRV feature branch
    hrv_in  = layers.Input(shape=(n_hrv,), name="hrv_input")
    hrv_out = layers.Dense(16, activation="relu")(hrv_in)

    # Fusion
    fused = layers.Concatenate(name="fusion")([cnn_out, lstm_out, hrv_out])
    fused = layers.Dropout(0.3)(fused)
    fused = layers.Dense(64, activation="relu",
                         kernel_regularizer=regularizers.l2(1e-4))(fused)
    fused = layers.Dropout(0.2)(fused)
    out   = layers.Dense(1, activation="sigmoid", name="output")(fused)

    return models.Model(inputs=[ecg_in, hrv_in], outputs=out, name="CNN_LSTM_AFib")


def train_cnn_lstm(X_ecg, y, feat_df, meta, tr_mask, va_mask, te_mask):
    print("\n" + "=" * 60)
    print("  MODEL B: CNN-LSTM Hybrid (Raw ECG + HRV)")
    print("=" * 60)

    # ── Prepare HRV array ─────────────────────────────────────────────────────
    X_hrv = feat_df[HRV_FEATURES].copy()
    for col in HRV_FEATURES:
        # Compute column mean only from TRAINING windows (no leakage)
        train_mean = X_hrv.loc[tr_mask, col].mean()
        X_hrv[col] = X_hrv[col].fillna(train_mean)

    # Fit scaler ONLY on training windows
    hrv_scaler = StandardScaler()
    hrv_scaler.fit(X_hrv.values[tr_mask])
    X_hrv_sc = hrv_scaler.transform(X_hrv.values).astype(np.float32)

    # ECG: add channel dim for Conv1D
    X_ecg_3d = X_ecg[..., np.newaxis]   # (N, 7500, 1)

    # ── Apply patient-wise masks ───────────────────────────────────────────────
    X_ecg_tr, X_hrv_tr, y_tr = X_ecg_3d[tr_mask], X_hrv_sc[tr_mask], y[tr_mask]
    X_ecg_va, X_hrv_va, y_va = X_ecg_3d[va_mask], X_hrv_sc[va_mask], y[va_mask]
    X_ecg_te, X_hrv_te, y_te = X_ecg_3d[te_mask], X_hrv_sc[te_mask], y[te_mask]

    print(f"\n  Train : {len(y_tr)} windows  (AFib={y_tr.sum()}, Normal={(1-y_tr).sum()})")
    print(f"  Val   : {len(y_va)} windows  (AFib={y_va.sum()}, Normal={(1-y_va).sum()})")
    print(f"  Test  : {len(y_te)} windows  (AFib={y_te.sum()}, Normal={(1-y_te).sum()})")

    # ── Class weights (computed from training only) ────────────────────────────
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
    class_weight = {0: float(cw[0]), 1: float(cw[1])}
    print(f"  Class weights: {class_weight}")

    model = build_cnn_lstm(meta["window_samples"], len(HRV_FEATURES))
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Recall(name="sensitivity"),
        ],
    )

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_auc", mode="max",
            patience=7, restore_best_weights=True, verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4,
            min_lr=1e-6, verbose=1,
        ),
        callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "cnn_lstm_best.keras"),
            monitor="val_auc", mode="max",
            save_best_only=True, verbose=0,
        ),
        callbacks.CSVLogger(str(LOG_DIR / "cnn_lstm_training.csv")),
    ]

    print("\n  Training CNN-LSTM (up to 30 epochs, early stopping on val AUC)...")
    history = model.fit(
        x=[X_ecg_tr, X_hrv_tr], y=y_tr,
        validation_data=([X_ecg_va, X_hrv_va], y_va),
        epochs=30,
        batch_size=16,
        class_weight=class_weight,
        callbacks=cb_list,
        verbose=1,
    )

    print("\n  Evaluating on held-out test patients...")
    y_prob = model.predict([X_ecg_te, X_hrv_te], verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = print_metrics(y_te, y_pred, y_prob, "CNN-LSTM — patient-wise test    ")

    # ── Per-patient breakdown on test set ─────────────────────────────────────
    print("\n  Per-patient results on test set:")
    test_records = feat_df["record"].values[te_mask]
    print(f"  {'Patient':<10} {'Windows':>7}  {'AUC':>6}  {'Sens':>6}  {'Spec':>6}")
    print(f"  {'─'*10} {'─'*7}  {'─'*6}  {'─'*6}  {'─'*6}")
    for pid in TEST_PATIENTS:
        pmask = test_records == pid
        if pmask.sum() == 0:
            continue
        pt_true = y_te[pmask]
        pt_prob = y_prob[pmask]
        pt_pred = y_pred[pmask]
        if pt_true.nunique() if hasattr(pt_true, 'nunique') else len(set(pt_true)) < 2:
            auc_str = "  N/A"
        else:
            auc_str = f"{roc_auc_score(pt_true, pt_prob):.3f}"
        sens = recall_score(pt_true, pt_pred, zero_division=0)
        spec = recall_score(pt_true, pt_pred, pos_label=0, zero_division=0)
        print(f"  {pid:<10} {pmask.sum():>7}  {auc_str:>6}  {sens*100:>5.1f}%  {spec*100:>5.1f}%")

    plot_training_history(history, RES_DIR / "cnn_lstm_training_history.png")
    plot_confusion_matrix(
        confusion_matrix(y_te, y_pred),
        "CNN-LSTM — Confusion Matrix (patient-wise test)",
        RES_DIR / "cnn_lstm_confusion_matrix.png",
    )
    fpr, tpr, _ = roc_curve(y_te, y_prob)
    plot_roc(fpr, tpr, metrics["auc"],
             "CNN-LSTM — ROC Curve (patient-wise test)",
             RES_DIR / "cnn_lstm_roc.png")

    model.save(MODEL_DIR / "cnn_lstm_final.keras")
    joblib.dump(hrv_scaler, MODEL_DIR / "hrv_scaler.pkl")
    print(f"\n  Saved: models/cnn_lstm_final.keras")
    print(f"  Saved: models/hrv_scaler.pkl")

    return model, metrics, hrv_scaler


# ─── Comparison plot ──────────────────────────────────────────────────────────
def plot_comparison(rf_m, dl_m):
    keys   = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc"]
    labels = ["Accuracy", "Sensitivity", "Specificity", "Precision", "F1", "AUC"]
    rf_v   = [rf_m[k] * 100 for k in keys]
    dl_v   = [dl_m[k] * 100 for k in keys]
    x      = np.arange(len(keys))
    w      = 0.35

    fig, ax = plt.subplots(figsize=(10, 4.5))
    b1 = ax.bar(x - w/2, rf_v, w, label="Random Forest", color="#4c72b0")
    b2 = ax.bar(x + w/2, dl_v, w, label="CNN-LSTM",      color="#dd8452")

    ax.axhline(90, ls="--", lw=1, color="red", alpha=0.7, label="90% reference")
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison — Patient-Wise Test Set", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar in [*b1, *b2]:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(RES_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: results/model_comparison.png")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  AFib Pipeline — Step 3: Model Training (Patient-Wise Split)")
    print("=" * 60)

    X_ecg, y, feat_df, meta = load_data()

    # Build boolean index masks — one call, shared by both models
    tr_mask, va_mask, te_mask = patient_wise_split(feat_df, y)

    rf_model, rf_metrics = train_random_forest(feat_df, y, tr_mask, te_mask)

    dl_model, dl_metrics, hrv_scaler = train_cnn_lstm(
        X_ecg, y, feat_df, meta, tr_mask, va_mask, te_mask
    )

    print("\n" + "=" * 60)
    print("  FINAL COMPARISON")
    print("=" * 60)
    plot_comparison(rf_metrics, dl_metrics)

    with open(RES_DIR / "metrics_summary.json", "w") as f:
        json.dump(
            {
                "split_method": "patient_wise",
                "train_patients": TRAIN_PATIENTS,
                "val_patients":   VAL_PATIENTS,
                "test_patients":  TEST_PATIENTS,
                "random_forest":  rf_metrics,
                "cnn_lstm":       dl_metrics,
            },
            f,
            indent=2,
        )
    print(f"  Saved: results/metrics_summary.json")

    print("\n✓ Training complete — metrics are now patient-generalisation estimates.")
    print("  Check the results/ folder for all plots.")
    print("  Next: run  04_inference_demo.py")


if __name__ == "__main__":
    main()
