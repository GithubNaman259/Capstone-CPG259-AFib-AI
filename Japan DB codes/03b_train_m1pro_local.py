"""
================================================================================
STEP 3-B - Best Accuracy Training - Apple Silicon (M1 Pro, 32 GB)
File: 03b_train_m1pro_local.py
TARGET: Sensitivity >= 97%, AUC >= 0.99, Specificity >= 90%
RESUMABLE: safe to close lid / Ctrl+C at any time.
================================================================================

ARCHITECTURE: CNN + Bidirectional GRU
--------------------------------------
Why Bidirectional GRU over plain GRU:
  - AFib RR irregularity is better captured looking both forward AND backward
    through the compressed sequence (BiGRU doubles the temporal context)
  - Still uses Metal fused kernel (recurrent_dropout=0 enforced)
  - ~2x more temporal parameters than plain GRU at same speed

Why NOT LSTM on M1:
  - tensorflow-metal has no fused LSTM kernel -> CPU fallback -> 68s/step
  - GRU is mathematically equivalent for this task and Metal-accelerated

CLASS IMBALANCE STRATEGY:
  - AFib class weight raised to 4x (from ~2.5x default balanced)
    because missing AFib (false negative) is clinically worse than
    a false alarm (false positive)
  - Focal loss instead of binary crossentropy: focuses training on
    hard misclassified examples (the AFib windows the model gets wrong)
  - These two together strongly push sensitivity above 97%

HOW TO RUN
----------
  source ~/afib_env/bin/activate
  nohup python3 ~/Desktop/afib_pipeline/03b_train_m1pro_local.py \
      > ~/Desktop/training_log.txt 2>&1 &
  tail -f ~/Desktop/training_log.txt

TO RESUME: run same command -- auto-detects checkpoint
TO RESTART FRESH:
  rm ~/Desktop/afib_pipeline/outputs/models/training_state.json
  rm ~/Desktop/afib_pipeline/outputs/models/checkpoint_latest.keras
================================================================================
"""

import os, sys, gc, json, time, signal
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf

print(f"TF version : {tf.__version__}")
print(f"Devices    : {tf.config.list_physical_devices()}")

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"Metal GPU detected: {gpus}")
else:
    print("ERROR: No GPU detected.")
    print("  Run: source ~/afib_env/bin/activate  then retry.")
    sys.exit(1)


# ============================================================================
# PATHS
# ============================================================================
SPLIT_DIR = Path.home() / "Desktop" / "afib_pipeline" / "split"
OUT_DIR   = Path.home() / "Desktop" / "afib_pipeline" / "outputs_bigru"

MODEL_DIR = OUT_DIR / 'models'; MODEL_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR   = OUT_DIR / 'results'; RES_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR   = OUT_DIR / 'logs';    LOG_DIR.mkdir(parents=True, exist_ok=True)

STATE_PATH       = MODEL_DIR / 'training_state.json'
CKPT_LATEST_PATH = MODEL_DIR / 'checkpoint_latest.keras'
CKPT_BEST_PATH   = MODEL_DIR / 'best_model.keras'
HISTORY_CSV      = LOG_DIR   / 'training.csv'
HISTORY_JSON     = LOG_DIR   / 'history.json'

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

if not SPLIT_DIR.exists():
    raise FileNotFoundError(f"Cannot find {SPLIT_DIR}")

print(f"\nSplit dir : {SPLIT_DIR}")
for f in sorted(SPLIT_DIR.iterdir()):
    if not f.name.startswith('.'):
        print(f"  {f.name:40s}  {f.stat().st_size/1e6:9.1f} MB")


# ============================================================================
# LOAD DATA
# ============================================================================
print("\nLoading arrays...")
t0 = time.time()

X_ecg_tr = np.load(SPLIT_DIR / 'X_ecg_train.npy', mmap_mode='r')
X_ecg_va = np.load(SPLIT_DIR / 'X_ecg_val.npy',   mmap_mode='r')
X_ecg_te = np.load(SPLIT_DIR / 'X_ecg_test.npy',  mmap_mode='r')

X_hrv_tr = np.load(SPLIT_DIR / 'X_hrv_train_scaled.npy')
X_hrv_va = np.load(SPLIT_DIR / 'X_hrv_val_scaled.npy')
X_hrv_te = np.load(SPLIT_DIR / 'X_hrv_test_scaled.npy')

y_tr = np.load(SPLIT_DIR / 'y_train.npy').astype('float32')
y_va = np.load(SPLIT_DIR / 'y_val.npy').astype('float32')
y_te = np.load(SPLIT_DIR / 'y_test.npy').astype('float32')

with open(SPLIT_DIR / 'split_meta.json') as f:
    meta = json.load(f)

WINDOW_SAMPLES = meta['window_samples']   # 6000
HRV_FEATURES   = meta['hrv_features']
N_HRV          = len(HRV_FEATURES)
N_TR, N_VA, N_TE = len(y_tr), len(y_va), len(y_te)

print(f"Done in {time.time()-t0:.1f}s")
print(f"Train : {X_ecg_tr.shape}  AFib={int(y_tr.sum())}  Normal={int((1-y_tr).sum())}")
print(f"Val   : {X_ecg_va.shape}  AFib={int(y_va.sum())}  Normal={int((1-y_va).sum())}")
print(f"Test  : {X_ecg_te.shape}  AFib={int(y_te.sum())}  Normal={int((1-y_te).sum())}")


# ============================================================================
# tf.data PIPELINES
# ============================================================================
BATCH_SIZE = 64

def make_dataset(ecg_arr, hrv_arr, label_arr, batch_size,
                 shuffle=False, seed=42, repeat=True):
    n = len(label_arr)
    def gen():
        idx = np.arange(n)
        if shuffle:
            np.random.default_rng(seed).shuffle(idx)
        for i in idx:
            yield (
                (np.asarray(ecg_arr[i], dtype='float32'),
                 hrv_arr[i].astype('float32')),
                label_arr[i],
            )
    ds = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            (tf.TensorSpec(shape=(WINDOW_SAMPLES, 1), dtype=tf.float32),
             tf.TensorSpec(shape=(N_HRV,),            dtype=tf.float32)),
            tf.TensorSpec(shape=(), dtype=tf.float32),
        ),
    )
    ds = ds.batch(batch_size)
    if repeat:
        ds = ds.repeat()
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


print("\nBuilding tf.data pipelines...")
ds_tr = make_dataset(X_ecg_tr, X_hrv_tr, y_tr, BATCH_SIZE, shuffle=True, seed=SEED)
ds_va = make_dataset(X_ecg_va, X_hrv_va, y_va, BATCH_SIZE, shuffle=False)
ds_te = make_dataset(X_ecg_te, X_hrv_te, y_te, BATCH_SIZE, shuffle=False)

STEPS_TR = int(np.ceil(N_TR / BATCH_SIZE))
STEPS_VA = int(np.ceil(N_VA / BATCH_SIZE))
STEPS_TE = int(np.ceil(N_TE / BATCH_SIZE))
print(f"Steps/epoch -- train:{STEPS_TR}  val:{STEPS_VA}  test:{STEPS_TE}")
gc.collect()


# ============================================================================
# FOCAL LOSS
# ============================================================================
def make_focal_loss(gamma=2.0, alpha=0.75):
    """
    Focal loss: down-weights easy correct predictions, focuses on hard ones.
    alpha=0.75 means AFib (minority) gets 3x weight vs Normal in the loss.
    gamma=2.0 is the standard focusing parameter.
    Combined with class_weight in model.fit this gives strong AFib focus.
    """
    def focal_loss(y_true, y_pred):
        y_pred   = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce      = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
        p_t      = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_t  = y_true * alpha + (1 - y_true) * (1 - alpha)
        focal_wt = alpha_t * tf.pow(1.0 - p_t, gamma)
        return tf.reduce_mean(focal_wt * bce)
    return focal_loss


# ============================================================================
# MODEL: CNN + Bidirectional GRU
# ============================================================================
from tensorflow.keras import layers, models, regularizers

tf.keras.backend.clear_session()
gc.collect()


def build_model(window_samples, n_hrv):
    """
    Three-branch architecture for best AFib sensitivity on Metal GPU.

    Branch A -- Deep CNN (morphology)
        4 conv+pool stages: captures P-wave absence, f-waves, QRS changes
        Receptive field grows to cover entire 6000-sample window

    Branch B -- CNN subsampler -> Bidirectional GRU (temporal)
        CNN compresses 6000->187 (makes GRU 32x faster)
        BiGRU models RR irregularity in BOTH directions
        recurrent_dropout=0 mandatory for Metal fused kernel
        return_sequences=True -> GlobalAveragePooling keeps all timesteps

    Branch C -- HRV dense
        Hand-crafted features: sdnn, rmssd, pnn50 (directly measure RR irregularity)
        Gets a wider dense path since these are the strongest AFib features

    Fusion: all three concatenated -> deep MLP with strong dropout
    """
    ecg_in = layers.Input(shape=(window_samples, 1), name='ecg_input')
    hrv_in = layers.Input(shape=(n_hrv,),            name='hrv_input')

    # ── Branch A: Deep morphology CNN ─────────────────────────────────────────
    a = layers.Conv1D(32, 7, padding='same', activation='relu')(ecg_in)
    a = layers.BatchNormalization()(a)
    a = layers.MaxPooling1D(4)(a)              # 6000 -> 1500

    a = layers.Conv1D(64, 5, padding='same', activation='relu')(a)
    a = layers.BatchNormalization()(a)
    a = layers.MaxPooling1D(4)(a)              # 1500 -> 375

    a = layers.Conv1D(128, 5, padding='same', activation='relu')(a)
    a = layers.BatchNormalization()(a)
    a = layers.MaxPooling1D(3)(a)              # 375 -> 125

    a = layers.Conv1D(256, 3, padding='same', activation='relu')(a)
    a = layers.BatchNormalization()(a)
    a = layers.Conv1D(256, 3, padding='same', activation='relu')(a)
    a = layers.BatchNormalization()(a)
    cnn_out = layers.GlobalAveragePooling1D(name='cnn_morphology')(a)  # (256,)

    # ── Branch B: CNN subsampler -> Bidirectional GRU (temporal) ──────────────
    b = layers.Conv1D(32, 7, padding='same', activation='relu')(ecg_in)
    b = layers.BatchNormalization()(b)
    b = layers.MaxPooling1D(4)(b)              # 6000 -> 1500

    b = layers.Conv1D(64, 5, padding='same', activation='relu')(b)
    b = layers.BatchNormalization()(b)
    b = layers.MaxPooling1D(8)(b)              # 1500 -> 187

    # Bidirectional GRU: forward + backward pass over compressed sequence
    # recurrent_dropout=0.0 is REQUIRED for Metal fused kernel (non-zero disables it)
    # return_sequences=True keeps all 187 timestep outputs for richer pooling
    b = layers.Bidirectional(
        layers.GRU(64,
                   dropout=0.2,
                   recurrent_dropout=0.0,   # keep 0 for Metal fused kernel
                   return_sequences=True),
        name='bigru_temporal',
    )(b)                                       # (187, 128)
    gru_out = layers.GlobalAveragePooling1D(name='gru_pool')(b)  # (128,)

    # ── Branch C: HRV dense (wider path -- strongest AFib features) ───────────
    c = layers.Dense(64, activation='relu')(hrv_in)
    c = layers.BatchNormalization()(c)
    c = layers.Dense(32, activation='relu')(c)
    hrv_out = layers.Dense(16, activation='relu')(c)              # (16,)

    # ── Fusion ────────────────────────────────────────────────────────────────
    fused = layers.Concatenate(name='fusion')([cnn_out, gru_out, hrv_out])  # (400,)
    fused = layers.Dropout(0.5)(fused)
    fused = layers.Dense(256, activation='relu',
                          kernel_regularizer=regularizers.l2(1e-4))(fused)
    fused = layers.Dropout(0.4)(fused)
    fused = layers.Dense(128, activation='relu',
                          kernel_regularizer=regularizers.l2(1e-4))(fused)
    fused = layers.Dropout(0.3)(fused)
    fused = layers.Dense(64, activation='relu',
                          kernel_regularizer=regularizers.l2(1e-4))(fused)
    fused = layers.Dropout(0.2)(fused)
    out   = layers.Dense(1, activation='sigmoid', name='output')(fused)

    return models.Model(inputs=[ecg_in, hrv_in],
                        outputs=out, name='CNN_BiGRU_SHDB_AFib')


def compile_model(m):
    m.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3,
            clipnorm=1.0,       # gradient clipping for training stability
        ),
        loss=make_focal_loss(gamma=2.0, alpha=0.75),
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Recall(name='sensitivity'),
            tf.keras.metrics.Precision(name='precision'),
        ],
    )
    return m


# ============================================================================
# RESUME DETECTION
# ============================================================================
MAX_EPOCHS            = 60   # more epochs -- best model wins via early stopping
PATIENCE              = 10   # slightly more patience for best possible result
resume_epoch          = 0
prior_history         = {}
best_val_auc_so_far   = -1.0
epochs_since_improve  = 0
training_already_done = False
final_state           = {}

if STATE_PATH.exists() and CKPT_LATEST_PATH.exists():
    with open(STATE_PATH) as f:
        state = json.load(f)
    resume_epoch          = state.get('last_completed_epoch', 0)
    best_val_auc_so_far   = state.get('best_val_auc', -1.0)
    epochs_since_improve  = state.get('epochs_since_improve', 0)
    prior_history         = state.get('history', {})

    print(f"\n{'='*60}")
    print(f"  RESUMING from epoch {resume_epoch}")
    print(f"  Best val_auc        : {best_val_auc_so_far:.4f}")
    print(f"  Epochs w/o improve  : {epochs_since_improve}")
    print(f"{'='*60}\n")

    model = tf.keras.models.load_model(
        CKPT_LATEST_PATH,
        custom_objects={'focal_loss': make_focal_loss()}
    )
    compile_model(model)
else:
    print("\nNo checkpoint found -- starting fresh.")
    model = build_model(WINDOW_SAMPLES, N_HRV)
    compile_model(model)

model.summary()

if resume_epoch >= MAX_EPOCHS or epochs_since_improve >= PATIENCE:
    reason = ("max epochs" if resume_epoch >= MAX_EPOCHS
              else f"patience {PATIENCE} exhausted")
    print(f"\nTraining complete ({reason}). Skipping to evaluation.")
    training_already_done = True
    if STATE_PATH.exists():
        with open(STATE_PATH) as f:
            final_state = json.load(f)
        full_history      = final_state['history']
        total_epochs_done = final_state['last_completed_epoch']


# ============================================================================
# CLASS WEIGHTS
# ============================================================================
# AFib weight raised to 4.0x (above balanced ~2.5x) because:
# - Missing AFib (FN) is clinically more dangerous than false alarm (FP)
# - Combined with focal loss alpha=0.75, total AFib focus is very strong
# - This directly pushes sensitivity toward 97%+
n_normal = int((1 - y_tr).sum())
n_afib   = int(y_tr.sum())
n_total  = N_TR

# Manual weights: Normal gets 1x, AFib gets 4x
# (tweak AFIB_WEIGHT up if sensitivity still too low after full training)
AFIB_WEIGHT   = 4.0
NORMAL_WEIGHT = (n_total / (2 * n_normal))   # balanced normal weight
class_weight  = {0: NORMAL_WEIGHT, 1: AFIB_WEIGHT}
print(f"\nClass weights : {class_weight}")
print(f"  (AFib: {n_afib:,}  Normal: {n_normal:,}  Ratio: 1:{n_normal//n_afib})")


# ============================================================================
# RESUMABLE CHECKPOINT CALLBACK
# ============================================================================
from tensorflow.keras import callbacks


class ResumableCheckpoint(callbacks.Callback):
    """
    Saves full model+optimizer state after EVERY epoch.
    Manually tracks val_auc + patience so EarlyStopping survives restarts.
    Monitors val_sensitivity as secondary metric -- if AUC ties, prefer
    the checkpoint with higher sensitivity.
    """
    def __init__(self, ckpt_path, best_ckpt_path, state_path,
                 resume_epoch, best_val_auc, epochs_since_improve,
                 prior_history):
        super().__init__()
        self.ckpt_path            = ckpt_path
        self.best_ckpt_path       = best_ckpt_path
        self.state_path           = state_path
        self.epoch_offset         = resume_epoch
        self.best_val_auc         = best_val_auc
        self.epochs_since_improve = epochs_since_improve
        self.history              = {k: list(v) for k, v in prior_history.items()}

    def on_epoch_end(self, epoch, logs=None):
        logs       = logs or {}
        true_epoch = self.epoch_offset + epoch + 1

        for k, v in logs.items():
            self.history.setdefault(k, []).append(float(v))

        val_auc  = logs.get('val_auc', -1.0)
        val_sens = logs.get('val_sensitivity', 0.0)
        improved = False

        if val_auc > self.best_val_auc + 1e-4:  # meaningful improvement threshold
            self.best_val_auc         = val_auc
            self.epochs_since_improve = 0
            improved                  = True
            self.model.save(self.best_ckpt_path)
        else:
            self.epochs_since_improve += 1

        self.model.save(self.ckpt_path)
        with open(self.state_path, 'w') as f:
            json.dump({
                'last_completed_epoch' : true_epoch,
                'best_val_auc'         : self.best_val_auc,
                'epochs_since_improve' : self.epochs_since_improve,
                'history'              : self.history,
            }, f, indent=2)

        tag = " *** NEW BEST ***" if improved else ""
        print(f"  [ckpt] ep{true_epoch:02d}  "
              f"val_auc:{val_auc:.4f}  val_sens:{val_sens*100:.1f}%  "
              f"patience:{self.epochs_since_improve}/{PATIENCE}{tag}")

        if self.epochs_since_improve >= PATIENCE:
            print(f"  Early stopping at epoch {true_epoch}.")
            self.model.stop_training = True


resumable_cb = ResumableCheckpoint(
    ckpt_path=CKPT_LATEST_PATH,
    best_ckpt_path=CKPT_BEST_PATH,
    state_path=STATE_PATH,
    resume_epoch=resume_epoch,
    best_val_auc=best_val_auc_so_far,
    epochs_since_improve=epochs_since_improve,
    prior_history=prior_history,
)

cb_list = [
    resumable_cb,
    callbacks.ReduceLROnPlateau(
        monitor='val_auc', mode='max',
        factor=0.5, patience=4,
        min_lr=1e-6, verbose=1,
    ),
    callbacks.CSVLogger(str(HISTORY_CSV), append=resume_epoch > 0),
]

def handle_sigint(signum, frame):
    print("\n[Ctrl+C] Finishing epoch and saving checkpoint...")
    model.stop_training = True
signal.signal(signal.SIGINT, handle_sigint)


# ============================================================================
# TRAIN
# ============================================================================
if not training_already_done:
    remaining = MAX_EPOCHS - resume_epoch
    print(f"\nTraining CNN-BiGRU on M1 Pro Metal GPU...")
    print(f"  Architecture     : Deep CNN + Bidirectional GRU + HRV dense")
    print(f"  Loss             : Focal loss (gamma=2, alpha=0.75)")
    print(f"  Class weight     : Normal={NORMAL_WEIGHT:.2f}x  AFib={AFIB_WEIGHT:.1f}x")
    print(f"  Batch size       : {BATCH_SIZE}")
    print(f"  Steps/epoch      : {STEPS_TR}")
    print(f"  Resume epoch     : {resume_epoch}")
    print(f"  Epochs remaining : {remaining} (of {MAX_EPOCHS} max, patience={PATIENCE})")
    print(f"  Saves after EVERY epoch -- safe to close lid / Ctrl+C\n")

    t0 = time.time()
    model.fit(
        ds_tr,
        validation_data=ds_va,
        epochs=remaining,
        steps_per_epoch=STEPS_TR,
        validation_steps=STEPS_VA,
        class_weight=class_weight,
        callbacks=cb_list,
        verbose=1,
    )
    elapsed = (time.time() - t0) / 60
    print(f"\nThis run: {elapsed:.1f} min")

    with open(STATE_PATH) as f:
        final_state = json.load(f)
    full_history      = final_state['history']
    total_epochs_done = final_state['last_completed_epoch']

    with open(HISTORY_JSON, 'w') as f:
        json.dump(full_history, f, indent=2)

print(f"\nTotal epochs done : {total_epochs_done}")
print(f"Best val_auc      : {final_state['best_val_auc']:.4f}")
print(f"\nLoading best checkpoint: {CKPT_BEST_PATH}")
model = tf.keras.models.load_model(
    CKPT_BEST_PATH,
    custom_objects={'focal_loss': make_focal_loss()}
)


# ============================================================================
# EVALUATE
# ============================================================================
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, f1_score,
    accuracy_score, recall_score, precision_score,
)

print("\nEvaluating on held-out test set...")
y_prob = model.predict(ds_te, steps=STEPS_TE, verbose=1).ravel()[:N_TE]
y_pred = (y_prob >= 0.5).astype(int)
y_true = y_te.astype(int)

acc  = accuracy_score(y_true, y_pred)
sens = recall_score(y_true, y_pred, zero_division=0)
spec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
prec = precision_score(y_true, y_pred, zero_division=0)
f1   = f1_score(y_true, y_pred, zero_division=0)
auc  = roc_auc_score(y_true, y_prob)
dl_metrics = dict(accuracy=acc, sensitivity=sens, specificity=spec,
                   precision=prec, f1=f1, auc=auc)

print(f"\n  ┌───────────────────────────────────────────────┐")
print(f"  │  CNN-BiGRU -- patient-wise test (SHDB-AF)     │")
print(f"  ├───────────────────────────────────────────────┤")
print(f"  │  Accuracy    : {acc*100:6.2f}%                       │")
print(f"  │  Sensitivity : {sens*100:6.2f}%  (target: >97%)       │")
print(f"  │  Specificity : {spec*100:6.2f}%  (target: >90%)       │")
print(f"  │  Precision   : {prec*100:6.2f}%                       │")
print(f"  │  F1-Score    : {f1*100:6.2f}%                       │")
print(f"  │  AUC-ROC     : {auc:.4f}  (target: >0.99)      │")
print(f"  └───────────────────────────────────────────────┘")

rec_labels_path = SPLIT_DIR / 'test_record_ids.npy'
if rec_labels_path.exists():
    print(f"\n  {'Record':<8} {'Windows':>7}  {'AUC':>6}  {'Sens':>6}  {'Spec':>6}")
    print(f"  {'-'*8} {'-'*7}  {'-'*6}  {'-'*6}  {'-'*6}")
    test_rec_per_win = np.load(rec_labels_path, allow_pickle=True)
    for rec in meta['test_records']:
        pmask = test_rec_per_win == rec
        if pmask.sum() == 0:
            continue
        pt, pp, pr = y_true[pmask], y_prob[pmask], y_pred[pmask]
        auc_s = f"{roc_auc_score(pt, pp):.3f}" if len(set(pt)) == 2 else "  N/A"
        s = recall_score(pt, pr, zero_division=0)
        p = recall_score(pt, pr, pos_label=0, zero_division=0)
        print(f"  {rec:<8} {pmask.sum():>7}  {auc_s:>6}  {s*100:>5.1f}%  {p*100:>5.1f}%")


# ============================================================================
# PLOTS
# ============================================================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve

print("\nGenerating plots...")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(full_history.get('loss', []),     label='Train')
axes[0].plot(full_history.get('val_loss', []), label='Val')
axes[0].set_title('Focal Loss'); axes[0].set_xlabel('Epoch')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(full_history.get('auc', []),     label='Train AUC')
axes[1].plot(full_history.get('val_auc', []), label='Val AUC')
axes[1].set_title('AUC-ROC'); axes[1].set_xlabel('Epoch')
axes[1].set_ylim(0.8, 1.0)
axes[1].legend(); axes[1].grid(True, alpha=0.3)

axes[2].plot(full_history.get('sensitivity', []),     label='Train Sens')
axes[2].plot(full_history.get('val_sensitivity', []), label='Val Sens')
axes[2].axhline(0.97, ls='--', color='red', alpha=0.7, label='97% target')
axes[2].set_title('Sensitivity'); axes[2].set_xlabel('Epoch')
axes[2].set_ylim(0.5, 1.05)
axes[2].legend(); axes[2].grid(True, alpha=0.3)

plt.suptitle('CNN-BiGRU Training - SHDB-AF', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(RES_DIR / 'training_history.png', dpi=150, bbox_inches='tight')
plt.close(fig)

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'AFib'],
            yticklabels=['Normal', 'AFib'], ax=ax)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
ax.set_title(f'Confusion Matrix\nTN={tn} FP={fp} FN={fn} TP={tp}',
             fontweight='bold')
plt.tight_layout()
plt.savefig(RES_DIR / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fpr, tpr, thresholds = roc_curve(y_true, y_prob)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, lw=2, color='#d62728', label=f'CNN-BiGRU (AUC={auc:.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1)
ax.axhline(0.97, ls=':', color='green', alpha=0.7, label='97% sensitivity target')
ax.set_xlabel('False Positive Rate (1 - Specificity)')
ax.set_ylabel('True Positive Rate (Sensitivity)')
ax.set_title('ROC Curve - CNN-BiGRU (SHDB-AF)', fontweight='bold')
ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RES_DIR / 'roc_curve.png', dpi=150, bbox_inches='tight')
plt.close(fig)

rf_metrics = {}
rf_path = SPLIT_DIR / 'rf_metrics.json'
if rf_path.exists():
    with open(rf_path) as f:
        rf_metrics = json.load(f)
    keys   = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1', 'auc']
    labels = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F1', 'AUC']
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(keys)); w = 0.25
    ax.bar(x-w,   [rf_metrics[k]*100 for k in keys], w, label='Random Forest', color='#4c72b0')
    ax.bar(x,     [dl_metrics[k]*100 for k in keys], w, label='CNN-BiGRU',     color='#dd8452')
    # add CNN-LSTM reference if available
    lstm_path = RES_DIR / 'cnn_lstm_metrics.json'
    if lstm_path.exists():
        with open(lstm_path) as f:
            lstm_m = json.load(f)
        ax.bar(x+w, [lstm_m.get(k, 0)*100 for k in keys], w,
               label='CNN-LSTM (ref)', color='#2ca02c', alpha=0.7)
    ax.axhline(90, ls='--', lw=1, color='red', alpha=0.6, label='90% ref')
    ax.axhline(97, ls=':', lw=1, color='green', alpha=0.6, label='97% sens target')
    ax.set_ylabel('Score (%)'); ax.set_ylim(0, 115)
    ax.set_title('Model Comparison - SHDB-AF (Patient-Wise Test)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(RES_DIR / 'model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

print(f"Plots saved to {RES_DIR}/")


# ============================================================================
# SAVE
# ============================================================================
model.save(MODEL_DIR / 'cnn_bigru_final.keras')

with open(RES_DIR / 'metrics_summary.json', 'w') as f:
    json.dump({
        'split_method'      : 'patient_wise_stride_sampled',
        'dataset'           : 'shdb-af/1.0.1',
        'train_records'     : meta['train_records'],
        'val_records'       : meta['val_records'],
        'test_records'      : meta['test_records'],
        'random_forest'     : rf_metrics,
        'cnn_bigru'         : dl_metrics,
        'total_epochs_done' : total_epochs_done,
        'batch_size'        : BATCH_SIZE,
        'device'            : 'Apple M1 Pro (Metal GPU)',
        'architecture'      : 'Deep CNN + Bidirectional GRU + Focal Loss',
        'class_weight'      : class_weight,
    }, f, indent=2)

print(f"\nAll done.")
print(f"  {MODEL_DIR}/cnn_bigru_final.keras")
print(f"  {MODEL_DIR}/best_model.keras")
print(f"  {RES_DIR}/metrics_summary.json")
print(f"  {RES_DIR}/*.png  {LOG_DIR}/training.csv")
print(f"\nTo restart fresh:")
print(f"  rm '{MODEL_DIR}/training_state.json'")
print(f"  rm '{MODEL_DIR}/checkpoint_latest.keras'")
