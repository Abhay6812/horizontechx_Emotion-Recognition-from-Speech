export type EmotionLabel = 'Happy' | 'Sad' | 'Angry' | 'Neutral' | 'Fearful';

export const EMOTION_LABELS: EmotionLabel[] = [
  'Happy',
  'Sad',
  'Angry',
  'Neutral',
  'Fearful',
];

export type ModelArchitectureId = 'cnn' | 'rnn' | 'lstm';
export type DatasetId = 'ravdess' | 'tess' | 'emodb' | 'combined';

export interface DspParams {
  fftSize: 512 | 1024 | 2048;
  hopLength: 256 | 512;
  numMfcc: 13 | 20 | 40;
  numMels: number;
  preEmphasis: boolean;
}

export interface AudioAnalysisFeatures {
  durationSec: number;
  sampleRate: number;
  numFrames: number;
  numMels: number;
  numMfcc: number;
  /** Downsampled mono waveform [-1, 1] for crisp display */
  waveform: number[];
  /** Mel spectrogram [frame][melBin] in dB [-80, 0] */
  melSpectrogram: number[][];
  /** MFCC matrix [frame][coeffIndex] */
  mfccMatrix: number[][];
  /** Mean MFCC vector across time frames */
  meanMfcc: number[];
  /** Per-frame pitch F0 in Hz (0 when unvoiced) */
  pitchContour: number[];
  /** Per-frame RMS energy in dBFS [-80, 0] */
  energyContour: number[];
  /** Per-frame spectral centroid in Hz */
  centroidContour: number[];
  /** Per-frame spectral flux (normalized frequency variation) */
  fluxContour: number[];
  /** Per-frame zero-crossing rate (Hz) */
  zcrContour: number[];
  /** Frame timestamps in seconds */
  frameTimes: number[];
  summary: {
    meanPitchHz: number;
    pitchStdHz: number;
    voicedRatio: number;
    meanEnergyDb: number;
    dynamicRangeDb: number;
    meanCentroidHz: number;
    meanFlux: number;
    meanZcrHz: number;
  };
}

export interface EmotionProbability {
  emotion: EmotionLabel;
  probability: number;
}

export interface VocalCue {
  feature: string;
  observation: string;
  impact: string;
}

export interface EmotionPredictionResult {
  predictedEmotion: EmotionLabel;
  confidence: number;
  probabilities: EmotionProbability[];
  transcript: string;
  summary: string;
  vocalCues: VocalCue[];
}

export interface NotebookCell {
  id: string;
  cellType: 'markdown' | 'code';
  title: string;
  executionOrder?: number;
  source: string;
  sampleOutput?: string;
}

export interface NotebookConfig {
  model: ModelArchitectureId;
  dataset: DatasetId;
  epochs: number;
  batchSize: number;
  learningRate: number;
  nMfcc: number;
  sampleRate: number;
  useAugmentation: boolean;
}
