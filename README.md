# ProsodyLab — Emotion Recognition from Speech

An acoustic signal processing workbench, AI speech emotion recognition application, and trainable **Jupyter Notebook** pipeline for identifying human emotions from voice recordings across five target classes: **Happy**, **Sad**, **Angry**, **Neutral**, and **Fearful**.

---

## Overview

Human speech carries rich prosodic and spectral patterns that reflect emotional states. This repository provides two integrated components:

1. **Interactive Web Application (`ProsodyLab`)** — Record audio directly from your microphone, upload `.wav`/`.mp3`/`.ogg`/`.flac`/`.m4a` files, or load synthetic prosody calibration probes to inspect real-time DSP features and run 5-class speech emotion classification.
2. **Jupyter Notebook Training Pipeline (`speech_emotion_recognition.ipynb`)** — End-to-end Python notebook using `librosa`, `scikit-learn`, and `TensorFlow/Keras` to preprocess audio, extract acoustic feature sequences, train **CNN**, **RNN**, and **Bi-LSTM** models, evaluate confusion matrices, and run single-file inference.

---

## Target Emotions

- **Happy**
- **Sad**
- **Angry**
- **Neutral**
- **Fearful**

---

## Extracted Acoustic Features

Both the browser DSP engine (`src/utils/audioDsp.ts`) and the Jupyter Notebook (`speech_emotion_recognition.ipynb`) extract synchronized frame-level speech characteristics:

- **MFCCs (Mel-Frequency Cepstral Coefficients)** — Spectral envelope / vocal tract timbre via log-Mel filterbanks and DCT-II (13, 20, or 40 coefficients).
- **Pitch ($F_0$)** — Fundamental frequency contour (70–500 Hz) via autocorrelation in the web app and `librosa.yin` in Python.
- **Energy** — Frame-level Root Mean Square (RMS) loudness and dynamic range (dBFS).
- **Frequency Variations** — Spectral Centroid, Spectral Bandwidth, Spectral Flux, Spectral Rolloff, and Zero-Crossing Rate (ZCR).

---

## Supported Models & Datasets

### Deep Learning Architectures
- **2D CNN** — Convolutional blocks with BatchNorm, MaxPooling, and Global Average Pooling over 2D time-frequency feature maps.
- **RNN (GRU + SimpleRNN)** — Lightweight sequential recurrent encoder over temporal acoustic frames.
- **Bi-LSTM** — Stacked Bidirectional LSTM capturing forward and backward prosodic context across an utterance.

### Supported Datasets
| Dataset | Language | 5-Class Clips | Speakers | Filename Format |
| :--- | :--- | ---: | :--- | :--- |
| **RAVDESS** | English (North American) | 864 | 24 actors | `MM-VC-EM-IN-ST-RP-AC.wav` |
| **TESS** | English (Canadian) | 2,000 | 2 actresses | `<Speaker>_<Word>_<emotion>.wav` |
| **EMO-DB** | German | 408 | 10 actors | `<Speaker2><Text3><Emotion1><Ver>.wav` |

---

## Getting Started

### 1. Run the Web Application

**Prerequisites:** Node.js 20+

```bash
# Install dependencies
npm install

# Configure environment variables
cp .env.example .env
# Add your GEMINI_API_KEY to .env

# Start the development server on http://localhost:3000
npm run dev
```

For a production build:

```bash
npm run build
NODE_ENV=production npm start
```

### 2. Train Models with Jupyter Notebook

You can use the included `speech_emotion_recognition.ipynb` directly, or customize the architecture (`cnn` / `rnn` / `lstm`), dataset (`ravdess` / `tess` / `emodb` / `combined`), and hyperparameters inside the web app's **Jupyter Notebook** tab and click **Download .ipynb**.

```bash
# Install Python dependencies
pip install librosa soundfile numpy pandas scikit-learn tensorflow matplotlib seaborn joblib jupyter

# Launch Jupyter Notebook
jupyter notebook speech_emotion_recognition.ipynb
```

Place your downloaded dataset audio files under `./data/RAVDESS`, `./data/TESS`, and/or `./data/EMO-DB`, then run the cells sequentially. The final cell exports the trained `.keras` model, feature `StandardScaler`, and `LabelEncoder`, and provides a `predict_emotion(wav_path)` helper for new recordings.

---

## Project Structure

```text
.
├── speech_emotion_recognition.ipynb  # Ready-to-run Jupyter Notebook for model training
├── server.ts                         # Express + Vite server & /api/analyze-emotion endpoint
├── index.html                        # HTML entry point
├── package.json                      # Scripts and dependencies
├── .env.example                      # Environment variable template
└── src/
    ├── App.tsx                       # Root application layout and navigation
    ├── types.ts                      # Shared TypeScript interfaces
    ├── index.css                     # Tailwind CSS theme and styling
    ├── utils/
    │   └── audioDsp.ts               # Web Audio FFT, Mel-Spectrogram, MFCC, Pitch & Energy DSP
    ├── data/
    │   ├── notebookData.ts           # Dynamic Jupyter Notebook (.ipynb v4.5) generator
    │   └── serKnowledge.ts           # Model architectures, dataset specs & filename decoder
    └── components/
        ├── AcousticCanvases.tsx      # Waveform, Mel-Spectrogram, MFCC & Pitch/Energy charts
        ├── SpeechAnalyzerView.tsx    # Live recording, upload, DSP controls & AI classification
        ├── JupyterNotebookView.tsx   # Interactive notebook configurator & exporter
        ├── ModelArchitecturesView.tsx# CNN vs RNN vs Bi-LSTM topology & convergence explorer
        └── DatasetsView.tsx          # RAVDESS, TESS, EMO-DB specs & filename parser
```
