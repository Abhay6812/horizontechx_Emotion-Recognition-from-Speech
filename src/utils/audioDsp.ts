import type { AudioAnalysisFeatures, DspParams, EmotionLabel } from '../types';

/**
 * In-place iterative Radix-2 Cooley-Tukey FFT.
 * Requires real.length and imag.length to be equal powers of 2.
 */
function fftRadix2(real: Float32Array, imag: Float32Array): void {
  const n = real.length;
  // Bit-reversal permutation
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = real[i];
      real[i] = real[j];
      real[j] = tr;
      const ti = imag[i];
      imag[i] = imag[j];
      imag[j] = ti;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const angleStep = (-2 * Math.PI) / size;
    const wRealStep = Math.cos(angleStep);
    const wImagStep = Math.sin(angleStep);

    for (let start = 0; start < n; start += size) {
      let wReal = 1;
      let wImag = 0;
      for (let k = 0; k < half; k++) {
        const evenIdx = start + k;
        const oddIdx = evenIdx + half;
        const tReal = wReal * real[oddIdx] - wImag * imag[oddIdx];
        const tImag = wReal * imag[oddIdx] + wImag * real[oddIdx];

        real[oddIdx] = real[evenIdx] - tReal;
        imag[oddIdx] = imag[evenIdx] - tImag;
        real[evenIdx] += tReal;
        imag[evenIdx] += tImag;

        const nextWReal = wReal * wRealStep - wImag * wImagStep;
        wImag = wReal * wImagStep + wImag * wRealStep;
        wReal = nextWReal;
      }
    }
  }
}

function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel: number): number {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

/**
 * Builds triangular Mel filterbank weights of shape [numMels][fftSize / 2 + 1].
 */
function buildMelFilterbank(
  sampleRate: number,
  fftSize: number,
  numMels: number,
  fMin = 40,
  fMax = Math.min(8000, sampleRate / 2)
): Float32Array[] {
  const numBins = fftSize / 2 + 1;
  const melMin = hzToMel(fMin);
  const melMax = hzToMel(fMax);

  const melPoints = new Float32Array(numMels + 2);
  for (let i = 0; i < numMels + 2; i++) {
    melPoints[i] = melMin + ((melMax - melMin) * i) / (numMels + 1);
  }

  const binPoints = new Int32Array(numMels + 2);
  for (let i = 0; i < numMels + 2; i++) {
    const hz = melToHz(melPoints[i]);
    binPoints[i] = Math.min(numBins - 1, Math.max(0, Math.floor(((fftSize + 1) * hz) / sampleRate)));
  }

  const filters: Float32Array[] = [];
  for (let m = 1; m <= numMels; m++) {
    const filter = new Float32Array(numBins);
    const left = binPoints[m - 1];
    const center = binPoints[m];
    const right = binPoints[m + 1];

    if (center > left) {
      for (let k = left; k < center; k++) {
        filter[k] = (k - left) / (center - left);
      }
    }
    if (right > center) {
      for (let k = center; k <= right; k++) {
        filter[k] = (right - k) / (right - center);
      }
    }
    filters.push(filter);
  }
  return filters;
}

/**
 * Discrete Cosine Transform (Type-II) from log-Mel energies to MFCCs.
 */
function computeDctII(logMel: Float32Array, numMfcc: number): number[] {
  const M = logMel.length;
  const coeffs = new Array<number>(numMfcc);
  const scale = Math.sqrt(2 / M);
  for (let k = 0; k < numMfcc; k++) {
    let sum = 0;
    for (let m = 0; m < M; m++) {
      sum += logMel[m] * Math.cos((Math.PI * k * (m + 0.5)) / M);
    }
    coeffs[k] = Number((sum * scale).toFixed(3));
  }
  return coeffs;
}

/**
 * Normalized autocorrelation pitch estimator (F0 in Hz) for human speech band [70 Hz, 500 Hz].
 */
function estimatePitchAutocorr(frame: Float32Array, sampleRate: number, rms: number): number {
  if (rms < 0.012) return 0;

  const minLag = Math.max(2, Math.floor(sampleRate / 500));
  const maxLag = Math.min(frame.length - 2, Math.floor(sampleRate / 70));
  if (maxLag <= minLag) return 0;

  let energy0 = 0;
  for (let i = 0; i < frame.length; i++) {
    energy0 += frame[i] * frame[i];
  }
  if (energy0 < 1e-8) return 0;

  let bestLag = 0;
  let bestCorr = 0;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let num = 0;
    let denA = 0;
    let denB = 0;
    const limit = frame.length - lag;
    for (let i = 0; i < limit; i++) {
      const a = frame[i];
      const b = frame[i + lag];
      num += a * b;
      denA += a * a;
      denB += b * b;
    }
    const denom = Math.sqrt(denA * denB);
    const corr = denom > 1e-8 ? num / denom : 0;
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLag = lag;
    }
  }

  if (bestCorr < 0.42 || bestLag === 0) return 0;
  return sampleRate / bestLag;
}

/**
 * Mixes an AudioBuffer down to mono and optionally resamples via linear interpolation
 * to keep FFT computations crisp and fast in the browser.
 */
function extractMonoSamples(
  buffer: AudioBuffer,
  targetRate = 16000
): { samples: Float32Array; sampleRate: number } {
  const numChannels = buffer.numberOfChannels;
  const srcLength = buffer.length;
  const mono = new Float32Array(srcLength);

  for (let ch = 0; ch < numChannels; ch++) {
    const channelData = buffer.getChannelData(ch);
    for (let i = 0; i < srcLength; i++) {
      mono[i] += channelData[i] / numChannels;
    }
  }

  if (buffer.sampleRate === targetRate) {
    return { samples: mono, sampleRate: targetRate };
  }

  const ratio = buffer.sampleRate / targetRate;
  const outLength = Math.max(1, Math.floor(srcLength / ratio));
  const resampled = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;
    const a = mono[idx] ?? 0;
    const b = mono[Math.min(srcLength - 1, idx + 1)] ?? a;
    resampled[i] = a + (b - a) * frac;
  }

  return { samples: resampled, sampleRate: targetRate };
}

/**
 * Full real-time DSP extraction pipeline:
 * Waveform, Mel-Spectrogram, MFCCs, Pitch (F0), RMS Energy, Spectral Centroid, Spectral Flux, ZCR.
 */
export function extractAudioFeatures(
  buffer: AudioBuffer,
  params: DspParams
): AudioAnalysisFeatures {
  const { samples: rawSamples, sampleRate } = extractMonoSamples(buffer, 16000);
  const durationSec = rawSamples.length / sampleRate;

  // Normalize peak amplitude slightly for consistent visualization while preserving dynamic ratios
  let maxAbs = 0;
  for (let i = 0; i < rawSamples.length; i++) {
    const a = Math.abs(rawSamples[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const normScale = maxAbs > 0.001 ? 0.95 / maxAbs : 1;

  // Pre-emphasis filter y[n] = x[n] - 0.97 * x[n-1]
  const processed = new Float32Array(rawSamples.length);
  for (let i = 0; i < rawSamples.length; i++) {
    const curr = rawSamples[i] * normScale;
    const prev = i > 0 ? rawSamples[i - 1] * normScale : 0;
    processed[i] = params.preEmphasis ? curr - 0.97 * prev : curr;
  }

  // Downsampled waveform for UI display (260 bins with peak-signed envelope)
  const waveformPoints = 260;
  const waveform: number[] = new Array(waveformPoints).fill(0);
  const blockSize = Math.max(1, Math.floor(rawSamples.length / waveformPoints));
  for (let p = 0; p < waveformPoints; p++) {
    const start = p * blockSize;
    const end = Math.min(rawSamples.length, start + blockSize);
    let peak = 0;
    for (let i = start; i < end; i++) {
      const v = rawSamples[i] * normScale;
      if (Math.abs(v) > Math.abs(peak)) peak = v;
    }
    waveform[p] = peak;
  }

  const fftSize = params.fftSize;
  const hopLength = params.hopLength;
  const numMels = params.numMels;
  const numMfcc = Math.min(params.numMfcc, numMels);
  const numBins = fftSize / 2 + 1;

  // Cap max frames for snappy canvas rendering (stride cleanly if audio > 15s)
  const rawFrameCount = Math.max(1, Math.floor((processed.length - fftSize) / hopLength) + 1);
  const maxDisplayFrames = 220;
  const frameStep = rawFrameCount > maxDisplayFrames ? Math.ceil(rawFrameCount / maxDisplayFrames) : 1;
  const effectiveHop = hopLength * frameStep;
  const numFrames = Math.max(1, Math.floor((processed.length - fftSize) / effectiveHop) + 1);

  // Hann window
  const hann = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (fftSize - 1)));
  }

  const melFilterbank = buildMelFilterbank(sampleRate, fftSize, numMels);

  const melSpectrogram: number[][] = [];
  const mfccMatrix: number[][] = [];
  const pitchContour: number[] = [];
  const energyContour: number[] = [];
  const centroidContour: number[] = [];
  const fluxContour: number[] = [];
  const zcrContour: number[] = [];
  const frameTimes: number[] = [];

  const real = new Float32Array(fftSize);
  const imag = new Float32Array(fftSize);
  const rawFrame = new Float32Array(fftSize);
  const prevMag = new Float32Array(numBins);
  const logMelBuf = new Float32Array(numMels);

  let maxMelPower = 1e-10;
  const rawMelFrames: Float32Array[] = [];

  for (let f = 0; f < numFrames; f++) {
    const offset = f * effectiveHop;
    frameTimes.push((offset + fftSize / 2) / sampleRate);

    let sumSq = 0;
    let zeroCrossings = 0;

    for (let i = 0; i < fftSize; i++) {
      const idx = offset + i;
      const sampleRaw = idx < rawSamples.length ? rawSamples[idx] * normScale : 0;
      const sampleProc = idx < processed.length ? processed[idx] : 0;

      rawFrame[i] = sampleRaw;
      real[i] = sampleProc * hann[i];
      imag[i] = 0;

      sumSq += sampleRaw * sampleRaw;
      if (i > 0 && ((rawFrame[i] >= 0 && rawFrame[i - 1] < 0) || (rawFrame[i] < 0 && rawFrame[i - 1] >= 0))) {
        zeroCrossings++;
      }
    }

    const rms = Math.sqrt(sumSq / fftSize);
    const rmsDb = Math.max(-80, 20 * Math.log10(Math.max(rms, 1e-4)));
    energyContour.push(Number(rmsDb.toFixed(2)));

    const zcrHz = (zeroCrossings / fftSize) * sampleRate;
    zcrContour.push(Number(zcrHz.toFixed(1)));

    const f0 = estimatePitchAutocorr(rawFrame, sampleRate, rms);
    pitchContour.push(Number(f0.toFixed(1)));

    fftRadix2(real, imag);

    // Magnitude spectrum, spectral centroid & spectral flux
    let magSum = 0;
    let weightedFreqSum = 0;
    let flux = 0;
    const powerSpectrum = new Float32Array(numBins);

    for (let k = 0; k < numBins; k++) {
      const r = real[k];
      const im = imag[k];
      const pwr = r * r + im * im;
      const mag = Math.sqrt(pwr);
      powerSpectrum[k] = pwr / fftSize;

      const freq = (k * sampleRate) / fftSize;
      magSum += mag;
      weightedFreqSum += freq * mag;

      if (f > 0) {
        const diff = mag - prevMag[k];
        if (diff > 0) flux += diff;
      }
      prevMag[k] = mag;
    }

    centroidContour.push(magSum > 1e-6 ? Number((weightedFreqSum / magSum).toFixed(1)) : 0);
    fluxContour.push(Number((flux / numBins).toFixed(3)));

    const melFrame = new Float32Array(numMels);
    for (let m = 0; m < numMels; m++) {
      const filter = melFilterbank[m];
      let melEnergy = 1e-10;
      for (let k = 0; k < numBins; k++) {
        if (filter[k] > 0) {
          melEnergy += filter[k] * powerSpectrum[k];
        }
      }
      melFrame[m] = melEnergy;
      if (melEnergy > maxMelPower) maxMelPower = melEnergy;
    }
    rawMelFrames.push(melFrame);
  }

  // Convert Mel energies to relative dB [-80, 0] and compute MFCCs via DCT-II
  const meanMfccAccum = new Float32Array(numMfcc);
  for (let f = 0; f < numFrames; f++) {
    const melFrame = rawMelFrames[f];
    const dbRow = new Array<number>(numMels);
    for (let m = 0; m < numMels; m++) {
      const db = Math.max(-80, 10 * Math.log10(melFrame[m] / maxMelPower));
      dbRow[m] = Number(db.toFixed(2));
      logMelBuf[m] = Math.log(Math.max(melFrame[m], 1e-10));
    }
    melSpectrogram.push(dbRow);

    const mfccRow = computeDctII(logMelBuf, numMfcc);
    mfccMatrix.push(mfccRow);
    for (let c = 0; c < numMfcc; c++) {
      meanMfccAccum[c] += mfccRow[c];
    }
  }

  const meanMfcc = Array.from(meanMfccAccum, (val) => Number((val / numFrames).toFixed(2)));

  // Summary statistics
  const voicedPitches = pitchContour.filter((p) => p > 0);
  const meanPitchHz =
    voicedPitches.length > 0
      ? voicedPitches.reduce((a, b) => a + b, 0) / voicedPitches.length
      : 0;
  const pitchVar =
    voicedPitches.length > 1
      ? voicedPitches.reduce((acc, p) => acc + Math.pow(p - meanPitchHz, 2), 0) /
        voicedPitches.length
      : 0;
  const pitchStdHz = Math.sqrt(pitchVar);
  const voicedRatio = voicedPitches.length / numFrames;

  const meanEnergyDb = energyContour.reduce((a, b) => a + b, 0) / numFrames;
  const maxEnergy = Math.max(...energyContour);
  const minActiveEnergy = Math.min(...energyContour.filter((e) => e > -75), maxEnergy);
  const dynamicRangeDb = Math.max(0, maxEnergy - minActiveEnergy);

  const meanCentroidHz = centroidContour.reduce((a, b) => a + b, 0) / numFrames;
  const meanFlux = fluxContour.reduce((a, b) => a + b, 0) / numFrames;
  const meanZcrHz = zcrContour.reduce((a, b) => a + b, 0) / numFrames;

  return {
    durationSec: Number(durationSec.toFixed(2)),
    sampleRate,
    numFrames,
    numMels,
    numMfcc,
    waveform,
    melSpectrogram,
    mfccMatrix,
    meanMfcc,
    pitchContour,
    energyContour,
    centroidContour,
    fluxContour,
    zcrContour,
    frameTimes,
    summary: {
      meanPitchHz: Number(meanPitchHz.toFixed(1)),
      pitchStdHz: Number(pitchStdHz.toFixed(1)),
      voicedRatio: Number((voicedRatio * 100).toFixed(1)),
      meanEnergyDb: Number(meanEnergyDb.toFixed(1)),
      dynamicRangeDb: Number(dynamicRangeDb.toFixed(1)),
      meanCentroidHz: Number(meanCentroidHz.toFixed(0)),
      meanFlux: Number(meanFlux.toFixed(3)),
      meanZcrHz: Number(meanZcrHz.toFixed(0)),
    },
  };
}

/**
 * Encodes a mono Float32Array into a standard 16-bit PCM WAV Blob.
 */
export function encodeWavBlob(samples: Float32Array, sampleRate: number): Blob {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // AudioFormat = 1 (PCM)
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // ByteRate
  view.setUint16(32, 2, true); // BlockAlign
  view.setUint16(34, 16, true); // BitsPerSample
  writeStr(36, 'data');
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

export function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = typeof reader.result === 'string' ? reader.result : '';
      const commaIdx = result.indexOf(',');
      resolve(commaIdx >= 0 ? result.slice(commaIdx + 1) : result);
    };
    reader.onerror = () => reject(new Error('Failed to read audio blob as base64.'));
    reader.readAsDataURL(blob);
  });
}

/**
 * Generates an acoustic calibration probe with realistic emotional prosodic envelopes
 * (formant harmonics, F0 pitch inflection, speaking syllable rate, tremor/jitter, energy)
 * so users can immediately inspect how MFCCs, F0 Pitch, Energy, and Spectral Flux respond
 * across each emotion profile even before recording their own microphone audio.
 */
export function synthesizeProsodyProbe(
  emotion: EmotionLabel,
  audioCtx: AudioContext
): { buffer: AudioBuffer; blob: Blob } {
  const sampleRate = 16000;
  const durationSec = 2.8;
  const totalSamples = Math.floor(sampleRate * durationSec);
  const data = new Float32Array(totalSamples);

  // Prosodic profile parameters grounded in acoustic phonetics literature
  const profiles: Record<
    EmotionLabel,
    {
      baseF0: number;
      f0Range: number;
      syllableHz: number;
      amplitude: number;
      vibratoHz: number;
      vibratoDepth: number;
      formants: [number, number, number];
      breathNoise: number;
      tilt: number;
    }
  > = {
    Happy: {
      baseF0: 215,
      f0Range: 75,
      syllableHz: 4.4,
      amplitude: 0.78,
      vibratoHz: 5.5,
      vibratoDepth: 6,
      formants: [680, 1950, 2950],
      breathNoise: 0.025,
      tilt: 0.85,
    },
    Sad: {
      baseF0: 122,
      f0Range: -28,
      syllableHz: 2.1,
      amplitude: 0.42,
      vibratoHz: 3.2,
      vibratoDepth: 3,
      formants: [420, 1180, 2350],
      breathNoise: 0.045,
      tilt: 0.45,
    },
    Angry: {
      baseF0: 245,
      f0Range: 92,
      syllableHz: 5.2,
      amplitude: 0.94,
      vibratoHz: 7.5,
      vibratoDepth: 11,
      formants: [780, 2150, 3250],
      breathNoise: 0.075,
      tilt: 1.0,
    },
    Neutral: {
      baseF0: 152,
      f0Range: 14,
      syllableHz: 3.1,
      amplitude: 0.58,
      vibratoHz: 4.0,
      vibratoDepth: 2,
      formants: [540, 1520, 2550],
      breathNoise: 0.015,
      tilt: 0.65,
    },
    Fearful: {
      baseF0: 268,
      f0Range: 64,
      syllableHz: 5.8,
      amplitude: 0.66,
      vibratoHz: 11.5,
      vibratoDepth: 16,
      formants: [610, 2240, 3100],
      breathNoise: 0.09,
      tilt: 0.8,
    },
  };

  const p = profiles[emotion];
  let phase = 0;
  let noiseState = 1234567;
  const nextRand = () => {
    noiseState = (noiseState * 16807) % 2147483647;
    return (noiseState / 2147483647) * 2 - 1;
  };

  for (let i = 0; i < totalSamples; i++) {
    const t = i / sampleRate;
    const progress = t / durationSec;

    // Utterance fade-in / fade-out envelope
    const edgeEnv =
      Math.min(1, t / 0.12) * Math.min(1, (durationSec - t) / 0.18);

    // Syllabic amplitude modulation
    const syllWave = 0.5 + 0.5 * Math.sin(2 * Math.PI * p.syllableHz * t - Math.PI / 2);
    const pauseMask = t > 1.32 && t < 1.48 ? 0.08 : 1.0;
    const env = edgeEnv * pauseMask * (0.22 + 0.78 * Math.pow(syllWave, 1.4));

    // Emotion-specific pitch contour F0(t)
    const intonation =
      emotion === 'Sad'
        ? p.f0Range * progress
        : emotion === 'Happy'
        ? p.f0Range * Math.sin(Math.PI * progress) + 18 * Math.sin(2 * Math.PI * 2.2 * t)
        : emotion === 'Angry'
        ? p.f0Range * Math.pow(Math.sin(Math.PI * progress), 0.7) * (syllWave > 0.5 ? 1 : 0.65)
        : emotion === 'Fearful'
        ? p.f0Range * (0.4 + 0.6 * progress)
        : p.f0Range * Math.sin(2 * Math.PI * 0.7 * t);

    const tremor = p.vibratoDepth * Math.sin(2 * Math.PI * p.vibratoHz * t);
    const f0 = Math.max(80, p.baseF0 + intonation + tremor);

    phase += (2 * Math.PI * f0) / sampleRate;

    // Harmonic formant bank (glottal pulse approximation shaped by 3 vocal formants)
    let voice = 0;
    const maxHarmonic = Math.min(22, Math.floor((sampleRate * 0.45) / f0));
    for (let h = 1; h <= maxHarmonic; h++) {
      const freq = h * f0;
      let formantGain = 0.18 / Math.pow(h, 1.15 - 0.35 * p.tilt);
      for (let fIdx = 0; fIdx < 3; fIdx++) {
        const fc = p.formants[fIdx] + 80 * Math.sin(2 * Math.PI * 1.4 * t + fIdx);
        const bw = fIdx === 0 ? 130 : fIdx === 1 ? 180 : 260;
        const dist = (freq - fc) / bw;
        formantGain += (fIdx === 0 ? 0.9 : fIdx === 1 ? 0.65 : 0.4) * Math.exp(-0.5 * dist * dist);
      }
      voice += formantGain * Math.sin(h * phase);
    }

    const aspiration = p.breathNoise * nextRand();
    const raw = (voice * 0.24 + aspiration) * env * p.amplitude;
    data[i] = Math.tanh(raw * 1.25);
  }

  const audioBuffer = audioCtx.createBuffer(1, totalSamples, sampleRate);
  audioBuffer.copyToChannel(data, 0);
  const blob = encodeWavBlob(data, sampleRate);
  return { buffer: audioBuffer, blob };
}
