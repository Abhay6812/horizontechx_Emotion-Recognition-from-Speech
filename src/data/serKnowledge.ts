import type { ModelArchitectureId } from '../types';

export interface ModelArchitectureSpec {
  id: ModelArchitectureId;
  name: string;
  shortName: string;
  paradigm: string;
  inputTensor: string;
  parameterRange: string;
  inferenceLatencyMs: string;
  strengths: string;
  tradeoffs: string;
  layers: {
    name: string;
    detail: string;
    outputShape: string;
  }[];
  /** Literature reference benchmark accuracy ranges (%) on 5-class subset */
  benchmarks: {
    ravdess: number;
    tess: number;
    emodb: number;
  };
  /** Representative convergence trajectory for educational inspection */
  curve: {
    epoch: number;
    trainAcc: number;
    valAcc: number;
    trainLoss: number;
    valLoss: number;
  }[];
}

export const MODEL_ARCHITECTURES: ModelArchitectureSpec[] = [
  {
    id: 'cnn',
    name: '2D Convolutional Neural Network',
    shortName: '2D CNN',
    paradigm: 'Local time-frequency spectral pattern detection',
    inputTensor: '(Batch, 130 Frames, 46 Features, 1)',
    parameterRange: '112K parameters',
    inferenceLatencyMs: '4.2 ms / utterance',
    strengths:
      'Captures formant harmonics, energy bursts, and local MFCC texture with fast parallel GPU training and low memory footprint.',
    tradeoffs:
      'Limited long-range temporal receptive field unless stacked deeply or combined with recurrent layers (CRNN).',
    layers: [
      { name: 'Input Tensor', detail: 'Standardized MFCC + F0 + RMS + Spectral', outputShape: '(130, 46, 1)' },
      { name: 'Conv2D + BN + MaxPool', detail: '32 filters, 3x3 kernel, ReLU, Dropout 0.25', outputShape: '(65, 23, 32)' },
      { name: 'Conv2D + BN + MaxPool', detail: '64 filters, 3x3 kernel, ReLU, Dropout 0.30', outputShape: '(32, 11, 64)' },
      { name: 'Conv2D + BN + GAP2D', detail: '128 filters, 3x3 kernel, GlobalAvgPool', outputShape: '(128,)' },
      { name: 'Dense + Dropout', detail: '128 units, ReLU, Dropout 0.30', outputShape: '(128,)' },
      { name: 'Output Softmax', detail: '5 emotion classes (Happy/Sad/Angry/Neutral/Fearful)', outputShape: '(5,)' },
    ],
    benchmarks: {
      ravdess: 78.4,
      tess: 96.8,
      emodb: 82.1,
    },
    curve: [
      { epoch: 1, trainAcc: 33.5, valAcc: 41.2, trainLoss: 1.56, valLoss: 1.44 },
      { epoch: 5, trainAcc: 56.1, valAcc: 58.4, trainLoss: 1.12, valLoss: 1.07 },
      { epoch: 10, trainAcc: 69.8, valAcc: 67.5, trainLoss: 0.81, valLoss: 0.89 },
      { epoch: 15, trainAcc: 78.2, valAcc: 72.9, trainLoss: 0.61, valLoss: 0.77 },
      { epoch: 20, trainAcc: 83.4, valAcc: 75.8, trainLoss: 0.47, valLoss: 0.71 },
      { epoch: 25, trainAcc: 87.6, valAcc: 77.6, trainLoss: 0.36, valLoss: 0.67 },
      { epoch: 30, trainAcc: 90.2, valAcc: 78.4, trainLoss: 0.29, valLoss: 0.66 },
    ],
  },
  {
    id: 'rnn',
    name: 'Recurrent Neural Network (GRU + SimpleRNN)',
    shortName: 'RNN / GRU',
    paradigm: 'Sequential frame-by-frame prosodic modeling',
    inputTensor: '(Batch, 130 Frames, 46 Features)',
    parameterRange: '85K parameters',
    inferenceLatencyMs: '7.6 ms / utterance',
    strengths:
      'Lightweight sequential encoder that tracks intonation rises, syllable cadence, and pitch drift over variable utterance lengths.',
    tradeoffs:
      'Vanilla SimpleRNN cells suffer from vanishing gradients on utterances longer than 3 seconds without gated GRU/LSTM stabilization.',
    layers: [
      { name: 'Sequence Input + Masking', detail: 'Zero-padded temporal frames masked', outputShape: '(130, 46)' },
      { name: 'GRU Layer + BN', detail: '128 hidden units, return_sequences=True, Dropout 0.25', outputShape: '(130, 128)' },
      { name: 'SimpleRNN + BN', detail: '64 hidden units, final temporal state', outputShape: '(64,)' },
      { name: 'Dense + Dropout', detail: '64 units, ReLU, Dropout 0.30', outputShape: '(64,)' },
      { name: 'Output Softmax', detail: '5 emotion classes', outputShape: '(5,)' },
    ],
    benchmarks: {
      ravdess: 74.9,
      tess: 95.4,
      emodb: 79.6,
    },
    curve: [
      { epoch: 1, trainAcc: 30.2, valAcc: 37.8, trainLoss: 1.59, valLoss: 1.49 },
      { epoch: 5, trainAcc: 50.4, valAcc: 53.1, trainLoss: 1.22, valLoss: 1.16 },
      { epoch: 10, trainAcc: 64.0, valAcc: 63.2, trainLoss: 0.93, valLoss: 0.97 },
      { epoch: 15, trainAcc: 72.5, valAcc: 69.0, trainLoss: 0.74, valLoss: 0.85 },
      { epoch: 20, trainAcc: 78.8, valAcc: 72.4, trainLoss: 0.58, valLoss: 0.78 },
      { epoch: 25, trainAcc: 83.1, valAcc: 74.1, trainLoss: 0.46, valLoss: 0.75 },
      { epoch: 30, trainAcc: 86.2, valAcc: 74.9, trainLoss: 0.39, valLoss: 0.74 },
    ],
  },
  {
    id: 'lstm',
    name: 'Bidirectional Long Short-Term Memory',
    shortName: 'Bi-LSTM',
    paradigm: 'Long-range forward + backward prosodic context',
    inputTensor: '(Batch, 130 Frames, 46 Features)',
    parameterRange: '357K parameters',
    inferenceLatencyMs: '11.8 ms / utterance',
    strengths:
      'Gated cell state preserves both sentence-initial vocal onset and terminal pitch inflection, yielding top accuracy on nuanced speech like Sad vs. Neutral and Fearful vs. Happy.',
    tradeoffs:
      'Higher parameter count and sequential backpropagation time; benefits strongly from data augmentation and recurrent dropout.',
    layers: [
      { name: 'Sequence Input + Masking', detail: 'Temporal MFCC + F0 + RMS + Spectral frames', outputShape: '(130, 46)' },
      { name: 'Bi-LSTM (128x2) + BN', detail: 'Forward & backward gates, return_sequences=True', outputShape: '(130, 256)' },
      { name: 'Bi-LSTM (64x2) + BN', detail: 'Context summarization across full utterance', outputShape: '(128,)' },
      { name: 'Dense + Dropout', detail: '64 units, ReLU, Dropout 0.30', outputShape: '(64,)' },
      { name: 'Output Softmax', detail: '5 emotion classes', outputShape: '(5,)' },
    ],
    benchmarks: {
      ravdess: 81.9,
      tess: 98.1,
      emodb: 85.4,
    },
    curve: [
      { epoch: 1, trainAcc: 34.1, valAcc: 43.8, trainLoss: 1.54, valLoss: 1.40 },
      { epoch: 5, trainAcc: 58.6, valAcc: 61.5, trainLoss: 1.05, valLoss: 0.99 },
      { epoch: 10, trainAcc: 72.1, valAcc: 70.4, trainLoss: 0.76, valLoss: 0.82 },
      { epoch: 15, trainAcc: 79.8, valAcc: 75.6, trainLoss: 0.56, valLoss: 0.71 },
      { epoch: 20, trainAcc: 85.4, valAcc: 78.9, trainLoss: 0.42, valLoss: 0.65 },
      { epoch: 25, trainAcc: 88.9, valAcc: 80.7, trainLoss: 0.33, valLoss: 0.62 },
      { epoch: 30, trainAcc: 91.2, valAcc: 81.9, trainLoss: 0.27, valLoss: 0.61 },
    ],
  },
];

export interface DatasetSpec {
  id: 'ravdess' | 'tess' | 'emodb';
  name: string;
  fullName: string;
  language: string;
  totalFiles: number;
  fiveClassFiles: number;
  speakers: string;
  sampleRate: string;
  avgDuration: string;
  filenamePattern: string;
  exampleFilename: string;
  classCounts: {
    Happy: number;
    Sad: number;
    Angry: number;
    Neutral: number;
    Fearful: number;
  };
  notes: string;
}

export const DATASET_SPECS: DatasetSpec[] = [
  {
    id: 'ravdess',
    name: 'RAVDESS',
    fullName: 'Ryerson Audio-Visual Database of Emotional Speech and Song',
    language: 'English (North American)',
    totalFiles: 1440,
    fiveClassFiles: 864,
    speakers: '24 actors (12 female, 12 male)',
    sampleRate: '48,000 Hz · 16-bit WAV',
    avgDuration: '3.7 s',
    filenamePattern: 'MM-VC-EM-IN-ST-RP-AC.wav',
    exampleFilename: '03-01-05-02-01-02-12.wav',
    classCounts: {
      Happy: 192,
      Sad: 192,
      Angry: 192,
      Neutral: 96,
      Fearful: 192,
    },
    notes:
      'Speech-only subset uses 7 hyphen-delimited numeric identifiers. Emotion code sits at index 2 (01 Neutral, 03 Happy, 04 Sad, 05 Angry, 06 Fearful). Neutral has half the clips because it only records normal intensity.',
  },
  {
    id: 'tess',
    name: 'TESS',
    fullName: 'Toronto Emotional Speech Set',
    language: 'English (Canadian)',
    totalFiles: 2800,
    fiveClassFiles: 2000,
    speakers: '2 female actresses (ages 26 & 64)',
    sampleRate: '24,414 Hz · 16-bit WAV',
    avgDuration: '2.1 s',
    filenamePattern: '<Speaker>_<TargetWord>_<emotion>.wav',
    exampleFilename: 'YAF_back_angry.wav',
    classCounts: {
      Happy: 400,
      Sad: 400,
      Angry: 400,
      Neutral: 400,
      Fearful: 400,
    },
    notes:
      'Balanced 400 clips per emotion using the carrier phrase "Say the word [target]". Clean studio acoustics yield high single-corpus accuracy; pair with RAVDESS or EMO-DB to improve speaker generalization.',
  },
  {
    id: 'emodb',
    name: 'EMO-DB',
    fullName: 'Berlin Database of Emotional Speech',
    language: 'German',
    totalFiles: 535,
    fiveClassFiles: 408,
    speakers: '10 actors (5 female, 5 male)',
    sampleRate: '16,000 Hz · 16-bit WAV',
    avgDuration: '2.8 s',
    filenamePattern: '<Speaker2><Text3><Emotion1><Ver>.wav',
    exampleFilename: '03a01Wa.wav',
    classCounts: {
      Happy: 71,
      Sad: 62,
      Angry: 127,
      Neutral: 79,
      Fearful: 69,
    },
    notes:
      'Recorded in an anechoic chamber at TU Berlin. Character index 5 encodes German emotion initials: W (Wut / Angry), F (Freude / Happy), T (Trauer / Sad), A (Angst / Fearful), N (Neutral).',
  },
];

export interface DecodedFilename {
  dataset: string;
  valid: boolean;
  mappedEmotion: string;
  fields: { label: string; value: string }[];
  note: string;
}

export function decodeDatasetFilename(rawFilename: string): DecodedFilename {
  const filename = rawFilename.trim().split('/').pop() ?? '';
  const base = filename.replace(/\.wav$/i, '');

  // Check RAVDESS: 03-01-05-02-01-02-12
  const ravParts = base.split('-');
  if (ravParts.length === 7 && ravParts.every((p) => /^\d{2}$/.test(p))) {
    const emotionMap: Record<string, string> = {
      '01': 'Neutral',
      '02': 'Calm (excluded from 5-class)',
      '03': 'Happy',
      '04': 'Sad',
      '05': 'Angry',
      '06': 'Fearful',
      '07': 'Disgust (excluded from 5-class)',
      '08': 'Surprised (excluded from 5-class)',
    };
    const actorNum = parseInt(ravParts[6], 10);
    return {
      dataset: 'RAVDESS',
      valid: true,
      mappedEmotion: emotionMap[ravParts[2]] ?? 'Unknown',
      fields: [
        { label: 'Modality', value: ravParts[0] === '03' ? '03 (Audio-only)' : ravParts[0] },
        { label: 'Vocal Channel', value: ravParts[1] === '01' ? '01 (Speech)' : '02 (Song)' },
        { label: 'Emotion Code', value: `${ravParts[2]} → ${emotionMap[ravParts[2]] ?? 'Unknown'}` },
        { label: 'Intensity', value: ravParts[3] === '02' ? '02 (Strong)' : '01 (Normal)' },
        { label: 'Statement', value: ravParts[4] === '01' ? '"Kids are talking by the door"' : '"Dogs are sitting by the door"' },
        { label: 'Actor', value: `Actor ${ravParts[6]} (${actorNum % 2 === 0 ? 'Female' : 'Male'})` },
      ],
      note: 'Matched 7-segment RAVDESS speech identifier schema.',
    };
  }

  // Check TESS: YAF_back_angry or OAF_youth_fear
  const tessParts = base.split('_');
  if (tessParts.length >= 3 && /^(yaf|oaf)$/i.test(tessParts[0])) {
    const emoToken = tessParts[tessParts.length - 1].toLowerCase();
    const tessMap: Record<string, string> = {
      happy: 'Happy',
      sad: 'Sad',
      angry: 'Angry',
      neutral: 'Neutral',
      fear: 'Fearful',
      disgust: 'Disgust (excluded)',
      ps: 'Pleasant Surprise (excluded)',
    };
    return {
      dataset: 'TESS',
      valid: true,
      mappedEmotion: tessMap[emoToken] ?? 'Unknown',
      fields: [
        { label: 'Speaker', value: tessParts[0].toUpperCase() === 'YAF' ? 'YAF (Younger Female, 26)' : 'OAF (Older Female, 64)' },
        { label: 'Target Word', value: `"${tessParts[1]}"` },
        { label: 'Raw Label Token', value: emoToken },
        { label: 'Target Class', value: tessMap[emoToken] ?? 'Unknown' },
      ],
      note: 'Matched TESS speaker_word_emotion naming schema.',
    };
  }

  // Check EMO-DB: 03a01Wa
  if (/^\d{2}[ab]\d{2}[WLEAFTN][a-z]$/i.test(base)) {
    const code = base[5].toUpperCase();
    const emodbMap: Record<string, string> = {
      W: 'Angry (Wut)',
      F: 'Happy (Freude)',
      T: 'Sad (Trauer)',
      A: 'Fearful (Angst)',
      N: 'Neutral',
      L: 'Boredom (Langeweile — excluded)',
      E: 'Disgust (Ekel — excluded)',
    };
    return {
      dataset: 'EMO-DB',
      valid: true,
      mappedEmotion: emodbMap[code] ?? 'Unknown',
      fields: [
        { label: 'Speaker ID', value: `Speaker ${base.slice(0, 2)}` },
        { label: 'Sentence Code', value: base.slice(2, 5) },
        { label: 'German Emotion Char', value: `${code} → ${emodbMap[code]}` },
        { label: 'Recording Version', value: base[6] },
      ],
      note: 'Matched TU Berlin EMO-DB 7-character filename schema.',
    };
  }

  return {
    dataset: 'Unrecognized Format',
    valid: false,
    mappedEmotion: 'N/A',
    fields: [],
    note: 'Enter a valid RAVDESS (e.g. 03-01-05-02-01-02-12.wav), TESS (e.g. YAF_back_angry.wav), or EMO-DB (e.g. 03a01Wa.wav) filename.',
  };
}
