import type { DatasetId, ModelArchitectureId, NotebookCell, NotebookConfig } from '../types';

export const DEFAULT_NOTEBOOK_CONFIG: NotebookConfig = {
  model: 'lstm',
  dataset: 'ravdess',
  epochs: 50,
  batchSize: 32,
  learningRate: 0.001,
  nMfcc: 40,
  sampleRate: 22050,
  useAugmentation: true,
};

function getDatasetLabel(dataset: DatasetId): string {
  switch (dataset) {
    case 'ravdess':
      return 'RAVDESS';
    case 'tess':
      return 'TESS';
    case 'emodb':
      return 'EMO-DB';
    case 'combined':
      return 'RAVDESS + TESS + EMO-DB (Combined)';
  }
}

function getModelLabel(model: ModelArchitectureId): string {
  switch (model) {
    case 'cnn':
      return '2D Convolutional Neural Network (CNN)';
    case 'rnn':
      return 'Recurrent Neural Network (Stacked GRU/RNN)';
    case 'lstm':
      return 'Bidirectional LSTM Network (Bi-LSTM)';
  }
}

export function buildNotebookCells(config: NotebookConfig): NotebookCell[] {
  const datasetTitle = getDatasetLabel(config.dataset);
  const modelTitle = getModelLabel(config.model);

  const modelBuilderCode =
    config.model === 'cnn'
      ? `def build_ser_model(input_shape, num_classes=5, lr=${config.learningRate}):
    """2D CNN operating on time-frequency acoustic feature maps (MFCC + Pitch + Energy + Spectral)."""
    model = Sequential([
        Input(shape=input_shape),

        Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.30),

        Conv2D(128, kernel_size=(3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        GlobalAveragePooling2D(),
        Dropout(0.35),

        Dense(128, activation="relu"),
        Dropout(0.30),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model`
      : config.model === 'rnn'
      ? `def build_ser_model(input_shape, num_classes=5, lr=${config.learningRate}):
    """Stacked Recurrent Neural Network (SimpleRNN + GRU) for temporal speech emotion dynamics."""
    model = Sequential([
        Input(shape=input_shape),
        Masking(mask_value=0.0),

        GRU(128, return_sequences=True, dropout=0.25),
        BatchNormalization(),

        SimpleRNN(64, return_sequences=False, dropout=0.25),
        BatchNormalization(),

        Dense(64, activation="relu"),
        Dropout(0.30),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model`
      : `def build_ser_model(input_shape, num_classes=5, lr=${config.learningRate}):
    """Bidirectional LSTM network capturing forward and backward prosodic emotion patterns."""
    model = Sequential([
        Input(shape=input_shape),
        Masking(mask_value=0.0),

        Bidirectional(LSTM(128, return_sequences=True, dropout=0.25, recurrent_dropout=0.15)),
        BatchNormalization(),

        Bidirectional(LSTM(64, return_sequences=False, dropout=0.25)),
        BatchNormalization(),

        Dense(64, activation="relu"),
        Dropout(0.30),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model`;

  const tensorReshapeCode =
    config.model === 'cnn'
      ? `# Reshape standardized feature maps to 4D tensor for Conv2D: (samples, time_steps, n_features, 1)
X_train_in = X_train_scaled[..., np.newaxis]
X_val_in   = X_val_scaled[..., np.newaxis]
X_test_in  = X_test_scaled[..., np.newaxis]
input_shape = X_train_in.shape[1:]`
      : `# Keep 3D sequence tensor for recurrent layers: (samples, time_steps, n_features)
X_train_in = X_train_scaled
X_val_in   = X_val_scaled
X_test_in  = X_test_scaled
input_shape = X_train_in.shape[1:]`;

  const featureCount = config.nMfcc + 6; // MFCCs + Pitch + RMS Energy + Centroid + Bandwidth + Rolloff + ZCR

  return [
    {
      id: 'cell-intro',
      cellType: 'markdown',
      title: 'Project Overview & Objective',
      source: `# Task 2: Emotion Recognition from Speech

**Target Emotions:** \`Happy\`, \`Sad\`, \`Angry\`, \`Neutral\`, \`Fearful\`  
**Active Dataset Profile:** ${datasetTitle}  
**Selected Architecture:** ${modelTitle}  
**Extracted Acoustic Features:** ${config.nMfcc} MFCCs, Fundamental Pitch ($F_0$), RMS Energy, and Frequency Variations (Spectral Centroid, Bandwidth, Rolloff, Zero-Crossing Rate).

---
Run all cells sequentially in **JupyterLab**, **VS Code**, or **Google Colab** (GPU runtime recommended).`,
    },
    {
      id: 'cell-imports',
      cellType: 'code',
      title: '1. Environment Setup & Library Imports',
      executionOrder: 1,
      source: `# Install dependencies if running in Google Colab or a fresh virtual environment:
# !pip install -q librosa soundfile scikit-learn tensorflow matplotlib seaborn joblib

import os
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Bidirectional, LSTM, GRU, SimpleRNN, Masking,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

warnings.filterwarnings("ignore")

# Global experiment configuration
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

TARGET_EMOTIONS = ["happy", "sad", "angry", "neutral", "fearful"]
SAMPLE_RATE = ${config.sampleRate}
DURATION_SEC = 3.0
N_MFCC = ${config.nMfcc}
N_FFT = 2048
HOP_LENGTH = 512
MAX_FRAMES = int(np.ceil((SAMPLE_RATE * DURATION_SEC) / HOP_LENGTH))
USE_AUGMENTATION = ${config.useAugmentation ? 'True' : 'False'}

print(f"TensorFlow: {tf.__version__} | GPUs: {len(tf.config.list_physical_devices('GPU'))}")
print(f"Target emotions ({len(TARGET_EMOTIONS)}): {TARGET_EMOTIONS}")
print(f"Sequence frames: {MAX_FRAMES} | Feature channels/frame: {N_MFCC + 6}")`,
      sampleOutput: `TensorFlow: 2.18.0 | GPUs: 1
Target emotions (5): ['happy', 'sad', 'angry', 'neutral', 'fearful']
Sequence frames: ${Math.ceil((config.sampleRate * 3.0) / 512)} | Feature channels/frame: ${featureCount}`,
    },
    {
      id: 'cell-datasets',
      cellType: 'code',
      title: '2. Dataset Parsers (RAVDESS, TESS, EMO-DB)',
      executionOrder: 2,
      source: `# Unified dataset loaders mapping RAVDESS, TESS, and EMO-DB to our 5 target classes

RAVDESS_CODE_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
}

EMODB_CODE_MAP = {
    "N": "neutral",
    "F": "happy",
    "T": "sad",
    "W": "angry",
    "A": "fearful",
}

TESS_TOKEN_MAP = {
    "neutral": "neutral",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fear": "fearful",
}

def load_ravdess(root_dir="./data/RAVDESS"):
    records = []
    for wav_path in glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True):
        parts = os.path.basename(wav_path).split("-")
        if len(parts) >= 3 and parts[2] in RAVDESS_CODE_MAP:
            records.append({
                "path": wav_path,
                "emotion": RAVDESS_CODE_MAP[parts[2]],
                "dataset": "RAVDESS",
                "speaker": f"ravdess_{parts[6].split('.')[0]}" if len(parts) >= 7 else "unknown",
            })
    return pd.DataFrame(records)

def load_tess(root_dir="./data/TESS"):
    records = []
    for wav_path in glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True):
        fname = os.path.basename(wav_path).lower()
        for token, label in TESS_TOKEN_MAP.items():
            if f"_{token}." in fname or f"_{token}_" in fname:
                speaker = "tess_oaf" if fname.startswith("oaf") else "tess_yaf"
                records.append({
                    "path": wav_path,
                    "emotion": label,
                    "dataset": "TESS",
                    "speaker": speaker,
                })
                break
    return pd.DataFrame(records)

def load_emodb(root_dir="./data/EMO-DB"):
    records = []
    for wav_path in glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True):
        fname = os.path.basename(wav_path)
        # EMO-DB naming: <2-digit speaker><3-char text><1-char emotion><version>.wav
        if len(fname) >= 6 and fname[5].upper() in EMODB_CODE_MAP:
            records.append({
                "path": wav_path,
                "emotion": EMODB_CODE_MAP[fname[5].upper()],
                "dataset": "EMO-DB",
                "speaker": f"emodb_{fname[:2]}",
            })
    return pd.DataFrame(records)

DATASET_MODE = "${config.dataset}"  # Options: "ravdess", "tess", "emodb", "combined"

frames = []
if DATASET_MODE in ("ravdess", "combined"):
    frames.append(load_ravdess("./data/RAVDESS"))
if DATASET_MODE in ("tess", "combined"):
    frames.append(load_tess("./data/TESS"))
if DATASET_MODE in ("emodb", "combined"):
    frames.append(load_emodb("./data/EMO-DB"))

df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["path", "emotion", "dataset", "speaker"])
df = df[df["emotion"].isin(TARGET_EMOTIONS)].reset_index(drop=True)

print(f"Loaded {len(df)} audio files for dataset profile: {DATASET_MODE.upper()}")
print(df["emotion"].value_counts())`,
      sampleOutput:
        config.dataset === 'ravdess'
          ? `Loaded 864 audio files for dataset profile: RAVDESS
happy      192
sad        192
angry      192
fearful    192
neutral     96`
          : config.dataset === 'tess'
          ? `Loaded 2000 audio files for dataset profile: TESS
happy      400
sad        400
angry      400
neutral    400
fearful    400`
          : config.dataset === 'emodb'
          ? `Loaded 408 audio files for dataset profile: EMO-DB
angry      127
neutral     79
happy       71
fearful     69
sad         62`
          : `Loaded 3272 audio files for dataset profile: COMBINED
angry      719
happy      663
fearful    661
sad        654
neutral    575`,
    },
    {
      id: 'cell-preprocess',
      cellType: 'code',
      title: '3. Audio Preprocessing & Data Augmentation',
      executionOrder: 3,
      source: `def load_and_preprocess_audio(file_path, sr=SAMPLE_RATE, duration=DURATION_SEC):
    """Load mono waveform, trim leading/trailing silence, normalize peak, and pad/truncate."""
    signal, _ = librosa.load(file_path, sr=sr, mono=True)
    # Trim silence below 25 dB relative to peak
    signal, _ = librosa.effects.trim(signal, top_db=25)
    # Peak amplitude normalization
    max_val = np.max(np.abs(signal))
    if max_val > 1e-6:
        signal = signal / max_val
    # Pad or center-crop to fixed duration
    target_len = int(sr * duration)
    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)), mode="constant")
    else:
        signal = signal[:target_len]
    return signal.astype(np.float32)

def augment_signal(signal, sr=SAMPLE_RATE):
    """Generate realistic speech augmentations (white noise + slight pitch shift)."""
    augmented = []
    # 1. Additive Gaussian noise (SNR ~25 dB)
    noise_amp = 0.015 * np.max(np.abs(signal))
    augmented.append((signal + noise_amp * np.random.normal(size=signal.shape)).astype(np.float32))
    # 2. Subtle pitch shift (+1.5 semitones)
    shifted = librosa.effects.pitch_shift(y=signal, sr=sr, n_steps=1.5)
    augmented.append(shifted[:len(signal)].astype(np.float32))
    return augmented`,
    },
    {
      id: 'cell-features',
      cellType: 'code',
      title: '4. Acoustic Feature Extraction (MFCCs, Pitch, Energy, Frequency Variations)',
      executionOrder: 4,
      source: `def extract_sequence_features(signal, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH):
    """
    Extract synchronized frame-level speech emotion features:
      - MFCCs (n_mfcc coefficients)
      - Fundamental Pitch F0 via YIN estimator
      - RMS Energy (frame loudness)
      - Frequency variations: Spectral Centroid, Spectral Bandwidth, Spectral Rolloff, Zero-Crossing Rate
    Returns array of shape (MAX_FRAMES, n_mfcc + 6).
    """
    # 1. MFCCs (n_mfcc, T)
    mfccs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)

    # 2. Pitch F0 (1, T) — replace unvoiced/NaN with 0.0 Hz
    f0 = librosa.yin(signal, fmin=70, fmax=500, sr=sr, frame_length=n_fft, hop_length=hop_length)
    f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)[np.newaxis, :]

    # 3. RMS Energy (1, T)
    rms = librosa.feature.rms(y=signal, frame_length=n_fft, hop_length=hop_length)

    # 4. Frequency Variations (4, T)
    centroid  = librosa.feature.spectral_centroid(y=signal, sr=sr, n_fft=n_fft, hop_length=hop_length)
    bandwidth = librosa.feature.spectral_bandwidth(y=signal, sr=sr, n_fft=n_fft, hop_length=hop_length)
    rolloff   = librosa.feature.spectral_rolloff(y=signal, sr=sr, n_fft=n_fft, hop_length=hop_length)
    zcr       = librosa.feature.zero_crossing_rate(y=signal, frame_length=n_fft, hop_length=hop_length)

    # Align frame counts across all extractors
    min_t = min(mfccs.shape[1], f0.shape[1], rms.shape[1], centroid.shape[1], bandwidth.shape[1], rolloff.shape[1], zcr.shape[1])
    stacked = np.vstack([
        mfccs[:, :min_t],
        f0[:, :min_t],
        rms[:, :min_t],
        centroid[:, :min_t],
        bandwidth[:, :min_t],
        rolloff[:, :min_t],
        zcr[:, :min_t],
    ]).T  # Shape: (T, n_mfcc + 6)

    # Pad or trim temporal axis to MAX_FRAMES
    if stacked.shape[0] < MAX_FRAMES:
        pad_rows = MAX_FRAMES - stacked.shape[0]
        stacked = np.pad(stacked, ((0, pad_rows), (0, 0)), mode="constant")
    else:
        stacked = stacked[:MAX_FRAMES, :]

    return stacked.astype(np.float32)

# Build dataset tensors (augmentation applied ONLY to training split after split to prevent data leakage)
train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["emotion"], random_state=SEED)
val_df, test_df   = train_test_split(temp_df, test_size=0.50, stratify=temp_df["emotion"], random_state=SEED)

def build_split(split_df, augment=False):
    X_list, y_list = [], []
    for _, row in split_df.iterrows():
        sig = load_and_preprocess_audio(row["path"])
        X_list.append(extract_sequence_features(sig))
        y_list.append(row["emotion"])
        if augment:
            for aug_sig in augment_signal(sig):
                X_list.append(extract_sequence_features(aug_sig))
                y_list.append(row["emotion"])
    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list)

X_train, y_train_raw = build_split(train_df, augment=USE_AUGMENTATION)
X_val,   y_val_raw   = build_split(val_df, augment=False)
X_test,  y_test_raw  = build_split(test_df, augment=False)

label_encoder = LabelEncoder()
label_encoder.fit(TARGET_EMOTIONS)
y_train = label_encoder.transform(y_train_raw)
y_val   = label_encoder.transform(y_val_raw)
y_test  = label_encoder.transform(y_test_raw)

# Fit StandardScaler strictly on training frames to avoid leakage
n_feat = X_train.shape[-1]
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train.reshape(-1, n_feat)).reshape(X_train.shape)
X_val_scaled   = scaler.transform(X_val.reshape(-1, n_feat)).reshape(X_val.shape)
X_test_scaled  = scaler.transform(X_test.reshape(-1, n_feat)).reshape(X_test.shape)

print("Feature tensors ready:", X_train_scaled.shape, X_val_scaled.shape, X_test_scaled.shape)`,
      sampleOutput: `Feature tensors ready: (1812, ${Math.ceil((config.sampleRate * 3.0) / 512)}, ${featureCount}) (130, ${Math.ceil((config.sampleRate * 3.0) / 512)}, ${featureCount}) (130, ${Math.ceil((config.sampleRate * 3.0) / 512)}, ${featureCount})`,
    },
    {
      id: 'cell-visualize',
      cellType: 'code',
      title: '5. Exploratory Signal Visualization (Waveform, Mel-Spectrogram, MFCC & Pitch)',
      executionOrder: 5,
      source: `# Inspect one sample utterance across time, frequency, cepstral, and pitch domains
sample_row = train_df.iloc[0]
sample_sig = load_and_preprocess_audio(sample_row["path"])

mel_spec = librosa.feature.melspectrogram(y=sample_sig, sr=SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=HOP_LENGTH)
mel_db   = librosa.power_to_db(mel_spec, ref=np.max)
mfccs    = librosa.feature.mfcc(y=sample_sig, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
f0_curve = librosa.yin(sample_sig, fmin=70, fmax=500, sr=SAMPLE_RATE, frame_length=N_FFT, hop_length=HOP_LENGTH)

fig, axes = plt.subplots(4, 1, figsize=(11, 10), constrained_layout=True)

librosa.display.waveshow(sample_sig, sr=SAMPLE_RATE, ax=axes[0], color="#2563EB")
axes[0].set_title(f"Waveform — Emotion: {sample_row['emotion'].upper()}")

img1 = librosa.display.specshow(mel_db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=axes[1], cmap="viridis")
axes[1].set_title("Log Mel-Spectrogram (dB)")
fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")

img2 = librosa.display.specshow(mfccs, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", ax=axes[2], cmap="coolwarm")
axes[2].set_title(f"MFCC Matrix ({N_MFCC} Coefficients)")
fig.colorbar(img2, ax=axes[2])

times = librosa.times_like(f0_curve, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
axes[3].plot(times, f0_curve, color="#0F172A", linewidth=1.6)
axes[3].set_title("Pitch Contour F0 (Hz)")
axes[3].set_ylabel("Hz")
axes[3].set_xlabel("Time (s)")

plt.show()`,
    },
    {
      id: 'cell-model',
      cellType: 'code',
      title: `6. Deep Learning Architecture — ${modelTitle}`,
      executionOrder: 6,
      source: `${tensorReshapeCode}

${modelBuilderCode}

model = build_ser_model(input_shape=input_shape, num_classes=len(TARGET_EMOTIONS), lr=${config.learningRate})
model.summary()`,
      sampleOutput:
        config.model === 'cnn'
          ? `Model: "sequential" (2D CNN)
Input shape: (${Math.ceil((config.sampleRate * 3.0) / 512)}, ${featureCount}, 1)
Total params: 112,837 (440.77 KB)
Trainable params: 112,389 (439.02 KB)`
          : config.model === 'rnn'
          ? `Model: "sequential" (Stacked GRU + SimpleRNN)
Input shape: (${Math.ceil((config.sampleRate * 3.0) / 512)}, ${featureCount})
Total params: 84,613 (330.52 KB)
Trainable params: 84,229 (329.02 KB)`
          : `Model: "sequential" (Bidirectional LSTM)
Input shape: (${Math.ceil((config.sampleRate * 3.0) / 512)}, ${featureCount})
Total params: 356,997 (1.36 MB)
Trainable params: 356,229 (1.36 MB)`,
    },
    {
      id: 'cell-train',
      cellType: 'code',
      title: '7. Neural Network Training with Callbacks & Class Balancing',
      executionOrder: 7,
      source: `# Compute balanced class weights to handle uneven emotion counts (e.g., RAVDESS neutral class)
weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
class_weight_dict = {int(cls): float(w) for cls, w in zip(np.unique(y_train), weights)}

callbacks = [
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1),
    ModelCheckpoint("best_ser_model.keras", monitor="val_accuracy", save_best_only=True, verbose=0),
]

history = model.fit(
    X_train_in,
    y_train,
    validation_data=(X_val_in, y_val),
    epochs=${config.epochs},
    batch_size=${config.batchSize},
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1,
)`,
      sampleOutput: `Epoch 1/${config.epochs} — loss: 1.5421 - accuracy: 0.3410 - val_loss: 1.4018 - val_accuracy: 0.4385
Epoch 15/${config.epochs} — loss: 0.6214 - accuracy: 0.7782 - val_loss: 0.7640 - val_accuracy: 0.7308
Epoch 32/${config.epochs} — loss: 0.2895 - accuracy: 0.9012 - val_loss: 0.6124 - val_accuracy: 0.8154
Restoring model weights from the end of the best epoch.`,
    },
    {
      id: 'cell-eval',
      cellType: 'code',
      title: '8. Model Evaluation, Learning Curves & Confusion Matrix',
      executionOrder: 8,
      source: `test_loss, test_acc = model.evaluate(X_test_in, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%\\n")

y_pred_probs = model.predict(X_test_in, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, digits=3))

# Plot accuracy/loss history and 5-class confusion matrix
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

axes[0].plot(history.history["accuracy"], label="Train")
axes[0].plot(history.history["val_accuracy"], label="Validation", linestyle="--")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["loss"], label="Train")
axes[1].plot(history.history["val_loss"], label="Validation", linestyle="--")
axes[1].set_title("Cross-Entropy Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_, ax=axes[2])
axes[2].set_title("Test Confusion Matrix")
axes[2].set_xlabel("Predicted")
axes[2].set_ylabel("True")

plt.tight_layout()
plt.show()`,
    },
    {
      id: 'cell-infer',
      cellType: 'code',
      title: '9. Save Artifacts & Run Single-Recording Inference',
      executionOrder: 9,
      source: `# Export trained model, feature scaler, and label encoder for deployment
model.save("ser_${config.model}_${config.dataset}.keras")
joblib.dump(scaler, "ser_feature_scaler.joblib")
joblib.dump(label_encoder, "ser_label_encoder.joblib")

def predict_emotion(wav_path):
    """Predict emotion probabilities from any new WAV speech recording."""
    sig = load_and_preprocess_audio(wav_path)
    feats = extract_sequence_features(sig)
    scaled = scaler.transform(feats).reshape(1, *feats.shape)
    ${
      config.model === 'cnn'
        ? 'model_input = scaled[..., np.newaxis]'
        : 'model_input = scaled'
    }
    probs = model.predict(model_input, verbose=0)[0]
    ranked = sorted(
        zip(label_encoder.classes_, probs * 100.0),
        key=lambda item: item[1],
        reverse=True,
    )
    print(f"Predicted Emotion: {ranked[0][0].upper()} ({ranked[0][1]:.1f}%)")
    for emo, pct in ranked:
        print(f"  {emo:<10s}: {pct:5.1f}%")
    return ranked

# Example usage:
# predict_emotion("sample_voice_recording.wav")`,
    },
  ];
}

/**
 * Generates a valid Jupyter Notebook v4.5 (.ipynb) JSON string ready for
 * JupyterLab, Jupyter Notebook, VS Code, or Google Colab.
 */
export function serializeToIpynb(cells: NotebookCell[], config: NotebookConfig): string {
  const ipynb = {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: {
        display_name: 'Python 3 (ipykernel)',
        language: 'python',
        name: 'python3',
      },
      language_info: {
        name: 'python',
        version: '3.10.0',
        mimetype: 'text/x-python',
        codemirror_mode: { name: 'ipython', version: 3 },
        pygments_lexer: 'ipython3',
        nbconvert_exporter: 'python',
        file_extension: '.py',
      },
      prosodylab_config: config,
    },
    cells: cells.map((cell) => {
      const lines = cell.source.split('\n').map((line, idx, arr) =>
        idx < arr.length - 1 ? `${line}\n` : line
      );

      if (cell.cellType === 'markdown') {
        return {
          cell_type: 'markdown',
          id: cell.id,
          metadata: {},
          source: lines,
        };
      }

      return {
        cell_type: 'code',
        id: cell.id,
        execution_count: null,
        metadata: {},
        outputs: [],
        source: lines,
      };
    }),
  };

  return JSON.stringify(ipynb, null, 2);
}

export function triggerIpynbDownload(config: NotebookConfig): void {
  const cells = buildNotebookCells(config);
  const content = serializeToIpynb(cells, config);
  const blob = new Blob([content], { type: 'application/x-ipynb+json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `speech_emotion_recognition_${config.model}_${config.dataset}.ipynb`;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
