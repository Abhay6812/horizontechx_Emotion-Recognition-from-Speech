import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Mic,
  Pause,
  Play,
  RotateCcw,
  Square,
  Upload,
  Volume2,
} from 'lucide-react';
import {
  EMOTION_LABELS,
  type AudioAnalysisFeatures,
  type DspParams,
  type EmotionLabel,
  type EmotionPredictionResult,
} from '../types';
import {
  blobToBase64,
  encodeWavBlob,
  extractAudioFeatures,
  synthesizeProsodyProbe,
} from '../utils/audioDsp';
import {
  MelSpectrogramCanvas,
  MfccHeatmapCanvas,
  ProsodyContourChart,
  WaveformStrip,
} from './AcousticCanvases';

type VizTab = 'spectrogram' | 'mfcc' | 'prosody';

const DEFAULT_DSP: DspParams = {
  fftSize: 1024,
  hopLength: 256,
  numMfcc: 20,
  numMels: 64,
  preEmphasis: true,
};

export const SpeechAnalyzerView: React.FC = () => {
  const [dspParams, setDspParams] = useState<DspParams>(DEFAULT_DSP);
  const [vizTab, setVizTab] = useState<VizTab>('spectrogram');
  const [sourceLabel, setSourceLabel] = useState<string>('Calibration Probe · Happy Prosody');
  const [audioBuffer, setAudioBuffer] = useState<AudioBuffer | null>(null);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [features, setFeatures] = useState<AudioAnalysisFeatures | null>(null);

  // Playback state
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);

  // Microphone recording state
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSec, setRecordingSec] = useState(0);
  const [micLevel, setMicLevel] = useState(0);
  const [inputError, setInputError] = useState<string | null>(null);

  // Inference state
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [prediction, setPrediction] = useState<EmotionPredictionResult | null>(null);
  const [inferenceError, setInferenceError] = useState<string | null>(null);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const playbackSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const playbackStartCtxTimeRef = useRef<number>(0);
  const playbackOffsetRef = useRef<number>(0);
  const rafRef = useRef<number | null>(null);

  // Recording refs
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const recorderNodeRef = useRef<ScriptProcessorNode | null>(null);
  const recordedChunksRef = useRef<Float32Array[]>([]);
  const recordTimerRef = useRef<number | null>(null);
  const recordSampleRateRef = useRef<number>(44100);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const getAudioContext = useCallback(() => {
    if (!audioCtxRef.current || audioCtxRef.current.state === 'closed') {
      audioCtxRef.current = new AudioContext();
    }
    return audioCtxRef.current;
  }, []);

  const stopPlayback = useCallback(() => {
    if (playbackSourceRef.current) {
      try {
        playbackSourceRef.current.onended = null;
        playbackSourceRef.current.stop();
        playbackSourceRef.current.disconnect();
      } catch {
        // Ignore already-stopped source
      }
      playbackSourceRef.current = null;
    }
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    setIsPlaying(false);
  }, []);

  // Load initial synthetic calibration probe so viewport is rich and inspectable on mount
  useEffect(() => {
    const ctx = getAudioContext();
    const { buffer, blob } = synthesizeProsodyProbe('Happy', ctx);
    setAudioBuffer(buffer);
    setAudioBlob(blob);
    return () => {
      stopPlayback();
      if (recordTimerRef.current) window.clearInterval(recordTimerRef.current);
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, [getAudioContext, stopPlayback]);

  // Recompute real DSP features whenever audioBuffer or DSP parameters change
  useEffect(() => {
    if (!audioBuffer) return;
    const extracted = extractAudioFeatures(audioBuffer, dspParams);
    setFeatures(extracted);
  }, [audioBuffer, dspParams]);

  const startPlaybackAt = useCallback(
    async (offsetSec: number) => {
      if (!audioBuffer) return;
      stopPlayback();

      const ctx = getAudioContext();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      const clampedOffset = Math.max(0, Math.min(audioBuffer.duration - 0.01, offsetSec));
      const source = ctx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(ctx.destination);

      playbackStartCtxTimeRef.current = ctx.currentTime;
      playbackOffsetRef.current = clampedOffset;
      playbackSourceRef.current = source;

      source.onended = () => {
        setIsPlaying(false);
        setCurrentTime(0);
        playbackOffsetRef.current = 0;
        if (rafRef.current !== null) {
          cancelAnimationFrame(rafRef.current);
          rafRef.current = null;
        }
      };

      source.start(0, clampedOffset);
      setIsPlaying(true);

      const tick = () => {
        if (!playbackSourceRef.current) return;
        const elapsed =
          playbackOffsetRef.current + (ctx.currentTime - playbackStartCtxTimeRef.current);
        if (elapsed >= audioBuffer.duration) {
          setCurrentTime(audioBuffer.duration);
          return;
        }
        setCurrentTime(elapsed);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    },
    [audioBuffer, getAudioContext, stopPlayback]
  );

  const togglePlay = () => {
    if (isPlaying) {
      const ctx = getAudioContext();
      const pausedAt =
        playbackOffsetRef.current + (ctx.currentTime - playbackStartCtxTimeRef.current);
      stopPlayback();
      setCurrentTime(pausedAt);
      playbackOffsetRef.current = pausedAt;
    } else {
      startPlaybackAt(currentTime >= (audioBuffer?.duration ?? 0) - 0.05 ? 0 : currentTime);
    }
  };

  const handleSeek = (timeSec: number) => {
    setCurrentTime(timeSec);
    playbackOffsetRef.current = timeSec;
    if (isPlaying) {
      startPlaybackAt(timeSec);
    }
  };

  const handleLoadProbe = (emotion: EmotionLabel) => {
    stopPlayback();
    setInputError(null);
    setInferenceError(null);
    setPrediction(null);
    setCurrentTime(0);
    playbackOffsetRef.current = 0;

    const ctx = getAudioContext();
    const { buffer, blob } = synthesizeProsodyProbe(emotion, ctx);
    setAudioBuffer(buffer);
    setAudioBlob(blob);
    setSourceLabel(`Calibration Probe · ${emotion} Prosody`);
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopPlayback();
    setInputError(null);
    setInferenceError(null);
    setPrediction(null);
    setCurrentTime(0);
    playbackOffsetRef.current = 0;

    try {
      const ctx = getAudioContext();
      const arrayBuf = await file.arrayBuffer();
      const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
      setAudioBuffer(decoded);
      setAudioBlob(file);
      setSourceLabel(`Uploaded File · ${file.name}`);
    } catch {
      setInputError(
        'Could not decode audio file. Please upload a standard WAV, MP3, OGG, FLAC, or M4A recording.'
      );
    } finally {
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const startRecording = async () => {
    stopPlayback();
    setInputError(null);
    setInferenceError(null);
    setPrediction(null);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = getAudioContext();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      mediaStreamRef.current = stream;
      recordSampleRateRef.current = ctx.sampleRate;
      recordedChunksRef.current = [];

      const sourceNode = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);

      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        const copy = new Float32Array(input.length);
        copy.set(input);
        recordedChunksRef.current.push(copy);

        let sumSq = 0;
        for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
        const rms = Math.sqrt(sumSq / input.length);
        setMicLevel(Math.min(100, Math.round(rms * 380)));
      };

      sourceNode.connect(processor);
      processor.connect(ctx.destination);
      recorderNodeRef.current = processor;

      setIsRecording(true);
      setRecordingSec(0);
      const startedAt = Date.now();
      recordTimerRef.current = window.setInterval(() => {
        setRecordingSec(Number(((Date.now() - startedAt) / 1000).toFixed(1)));
      }, 100);
    } catch {
      setInputError(
        'Microphone access was denied or unavailable. Grant microphone permission or upload a WAV/MP3 recording.'
      );
    }
  };

  const stopRecording = () => {
    if (recordTimerRef.current) {
      window.clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
    if (recorderNodeRef.current) {
      recorderNodeRef.current.disconnect();
      recorderNodeRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }

    setIsRecording(false);
    setMicLevel(0);

    const chunks = recordedChunksRef.current;
    const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
    if (totalLen < 800) {
      setInputError('Recording was too short. Speak for at least 1 second and stop.');
      return;
    }

    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }

    const sr = recordSampleRateRef.current;
    const ctx = getAudioContext();
    const buf = ctx.createBuffer(1, totalLen, sr);
    buf.copyToChannel(merged, 0);

    const wavBlob = encodeWavBlob(merged, sr);
    setAudioBuffer(buf);
    setAudioBlob(wavBlob);
    setCurrentTime(0);
    playbackOffsetRef.current = 0;
    setSourceLabel(`Microphone Capture · ${(totalLen / sr).toFixed(1)} s WAV`);
  };

  const handleAnalyzeEmotion = async () => {
    if (!audioBlob || !features) return;
    setIsAnalyzing(true);
    setInferenceError(null);

    try {
      const audioBase64 = await blobToBase64(audioBlob);
      const mimeType = audioBlob.type || 'audio/wav';

      const response = await fetch('/api/analyze-emotion', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          audioBase64,
          mimeType,
          sourceLabel,
          acousticSummary: {
            durationSec: features.durationSec,
            sampleRate: features.sampleRate,
            ...features.summary,
            meanMfccTop8: features.meanMfcc.slice(0, 8),
          },
        }),
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload?.error || `Server responded with status ${response.status}`);
      }

      setPrediction(payload as EmotionPredictionResult);
    } catch (err: unknown) {
      setInferenceError(
        err instanceof Error ? err.message : 'Unable to complete speech emotion analysis.'
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Main asymmetric split console */}
      <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start">
        {/* Left Control & Parameter Column */}
        <aside className="bg-white border border-slate-200 rounded-md divide-y divide-slate-200">
          {/* Section 1: Audio Capture & Input */}
          <div className="p-4 space-y-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Audio Input Source</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Record speech via microphone, upload WAV/MP3, or load a synthetic calibration probe.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-2">
              {!isRecording ? (
                <button
                  type="button"
                  onClick={startRecording}
                  className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-white bg-[#2563EB] hover:bg-[#1D4ED8] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Mic className="w-3.5 h-3.5" />
                  Record Voice
                </button>
              ) : (
                <button
                  type="button"
                  onClick={stopRecording}
                  className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-white bg-rose-600 hover:bg-rose-700 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Square className="w-3.5 h-3.5" />
                  Stop ({recordingSec.toFixed(1)}s)
                </button>
              )}

              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isRecording}
                className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Upload className="w-3.5 h-3.5" />
                Upload Audio
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*"
                onChange={handleFileUpload}
                className="hidden"
              />
            </div>

            {isRecording && (
              <div className="space-y-1 pt-1">
                <div className="flex justify-between text-[11px] font-mono tabular-nums text-rose-700">
                  <span>Live Input Gain</span>
                  <span>{micLevel}%</span>
                </div>
                <div className="w-full h-1.5 bg-slate-100 rounded-xs overflow-hidden">
                  <div
                    className="h-full bg-rose-600 transition-transform duration-75 origin-left"
                    style={{ transform: `scaleX(${micLevel / 100})` }}
                  />
                </div>
              </div>
            )}

            {inputError && (
              <div className="flex items-start gap-2 p-2.5 text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded-xs">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600" />
                <span>{inputError}</span>
              </div>
            )}

            <div className="pt-2">
              <div className="text-xs font-medium text-slate-600 mb-2">
                Synthetic Prosody Calibration Probes
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {EMOTION_LABELS.map((emotion) => {
                  const active = sourceLabel.includes(`${emotion} Prosody`);
                  return (
                    <button
                      key={emotion}
                      type="button"
                      onClick={() => handleLoadProbe(emotion)}
                      disabled={isRecording}
                      className={`px-2 py-1.5 text-xs font-medium rounded-xs border transition-colors whitespace-nowrap cursor-pointer ${
                        active
                          ? 'bg-slate-900 text-white border-slate-900'
                          : 'bg-[#F8FAFC] text-slate-700 border-slate-200 hover:bg-slate-100'
                      }`}
                    >
                      {emotion}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Section 2: DSP Extraction Parameters */}
          <div className="p-4 space-y-3.5">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">DSP Signal Parameters</h2>
              <button
                type="button"
                onClick={() => setDspParams(DEFAULT_DSP)}
                className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-slate-900 cursor-pointer"
                title="Reset DSP parameters"
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-slate-600">FFT Window Size</span>
                <span className="font-mono tabular-nums text-slate-900">{dspParams.fftSize} pts</span>
              </div>
              <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
                {([512, 1024, 2048] as const).map((size) => (
                  <button
                    key={size}
                    type="button"
                    onClick={() => setDspParams((p) => ({ ...p, fftSize: size }))}
                    className={`py-1 text-xs font-mono rounded-sm transition-colors cursor-pointer ${
                      dspParams.fftSize === size
                        ? 'bg-white text-slate-900 font-medium shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {size}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-slate-600">Hop Length</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {dspParams.hopLength} samples
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
                {([256, 512] as const).map((hop) => (
                  <button
                    key={hop}
                    type="button"
                    onClick={() => setDspParams((p) => ({ ...p, hopLength: hop }))}
                    className={`py-1 text-xs font-mono rounded-sm transition-colors cursor-pointer ${
                      dspParams.hopLength === hop
                        ? 'bg-white text-slate-900 font-medium shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {hop}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-slate-600">MFCC Coefficients</span>
                <span className="font-mono tabular-nums text-slate-900">{dspParams.numMfcc}</span>
              </div>
              <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
                {([13, 20, 40] as const).map((count) => (
                  <button
                    key={count}
                    type="button"
                    onClick={() => setDspParams((p) => ({ ...p, numMfcc: count }))}
                    className={`py-1 text-xs font-mono rounded-sm transition-colors cursor-pointer ${
                      dspParams.numMfcc === count
                        ? 'bg-white text-slate-900 font-medium shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {count}
                  </button>
                ))}
              </div>
            </div>

            <label className="flex items-center justify-between pt-1 cursor-pointer select-none">
              <div>
                <div className="text-xs font-medium text-slate-700">Pre-Emphasis Filter</div>
                <div className="text-[11px] text-slate-500 font-mono">y[n] = x[n] - 0.97·x[n-1]</div>
              </div>
              <input
                type="checkbox"
                checked={dspParams.preEmphasis}
                onChange={(e) =>
                  setDspParams((p) => ({ ...p, preEmphasis: e.target.checked }))
                }
                className="w-4 h-4 rounded border-slate-300 text-[#2563EB] focus:ring-[#2563EB]"
              />
            </label>
          </div>

          {/* Section 3: Inference Execution Anchor */}
          <div className="p-4 bg-[#F8FAFC] rounded-b-md space-y-2.5">
            <button
              type="button"
              onClick={handleAnalyzeEmotion}
              disabled={isAnalyzing || isRecording || !audioBlob}
              className="w-full py-2.5 px-4 text-sm font-semibold text-white bg-[#2563EB] hover:bg-[#1D4ED8] disabled:bg-slate-400 rounded-md transition-colors cursor-pointer whitespace-nowrap"
            >
              {isAnalyzing ? 'Analyzing Speech Signal...' : 'Run Emotion Recognition'}
            </button>
            <p className="text-[11px] text-slate-500 leading-relaxed">
              Evaluates raw audio prosody alongside extracted MFCC, F0 pitch, RMS energy, and
              spectral variation features across 5 target classes.
            </p>
          </div>
        </aside>

        {/* Main Viewport Stage */}
        <section className="space-y-4 min-w-0">
          {/* Audio Transport & Visualization Switcher */}
          <div className="bg-white border border-slate-200 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                onClick={togglePlay}
                disabled={!audioBuffer}
                className="inline-flex items-center justify-center w-9 h-9 rounded-md bg-slate-900 text-white hover:bg-slate-800 disabled:opacity-40 transition-colors shrink-0 cursor-pointer"
                aria-label={isPlaying ? 'Pause audio' : 'Play audio'}
              >
                {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
              </button>
              <div className="min-w-0">
                <div className="text-sm font-semibold text-slate-900 truncate">{sourceLabel}</div>
                {features && (
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono tabular-nums">
                    <span>{features.durationSec.toFixed(2)} s</span>
                    <span aria-hidden="true">·</span>
                    <span>{features.sampleRate.toLocaleString()} Hz</span>
                    <span aria-hidden="true">·</span>
                    <span>{features.numFrames} frames</span>
                  </div>
                )}
              </div>
            </div>

            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md shrink-0">
              {(
                [
                  { id: 'spectrogram', label: 'Mel-Spectrogram' },
                  { id: 'mfcc', label: 'MFCC Matrix' },
                  { id: 'prosody', label: 'Pitch & Energy' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setVizTab(tab.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-sm transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    vizTab === tab.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {/* Time-domain waveform + Active DSP Visualization */}
          {features && (
            <>
              <WaveformStrip
                waveform={features.waveform}
                durationSec={features.durationSec}
                currentTime={currentTime}
                onSeek={handleSeek}
              />

              {vizTab === 'spectrogram' && (
                <MelSpectrogramCanvas
                  features={features}
                  currentTime={currentTime}
                  onSeek={handleSeek}
                />
              )}
              {vizTab === 'mfcc' && <MfccHeatmapCanvas features={features} />}
              {vizTab === 'prosody' && <ProsodyContourChart features={features} />}
            </>
          )}

          {/* Emotion Classification Result Panel */}
          <div className="bg-white border border-slate-200 rounded-md p-5">
            <div className="flex items-center justify-between gap-4 pb-3 border-b border-slate-200">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Emotion Recognition Output
                </h3>
                <p className="text-xs text-slate-500">
                  5-class posterior probabilities across Happy, Sad, Angry, Neutral, and Fearful
                </p>
              </div>
              {prediction && (
                <div className="text-right">
                  <div className="text-xs text-slate-500">Predicted State</div>
                  <div className="text-xl font-semibold text-[#2563EB] font-mono tabular-nums">
                    {prediction.predictedEmotion} · {prediction.confidence.toFixed(1)}%
                  </div>
                </div>
              )}
            </div>

            {inferenceError && (
              <div className="mt-4 flex items-start gap-2.5 p-3.5 text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded-sm">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600" />
                <div>
                  <div className="font-semibold text-rose-900">Inference Error</div>
                  <div className="mt-0.5">{inferenceError}</div>
                </div>
              </div>
            )}

            {isAnalyzing && (
              <div className="py-8 text-center space-y-2">
                <div className="inline-block w-5 h-5 border-2 border-[#2563EB] border-t-transparent rounded-full animate-spin" />
                <div className="text-sm font-medium text-slate-800">
                  Processing audio waveform and prosodic cues...
                </div>
                <div className="text-xs text-slate-500">
                  Evaluating F0 pitch trajectory, RMS energy dynamics, and cepstral acoustics
                </div>
              </div>
            )}

            {!isAnalyzing && !prediction && !inferenceError && (
              <div className="py-7 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
                <div className="flex items-start gap-3">
                  <Volume2 className="w-5 h-5 text-slate-400 shrink-0 mt-0.5" />
                  <div>
                    <div className="text-sm font-medium text-slate-800">
                      Ready for Emotion Classification
                    </div>
                    <p className="text-xs text-slate-500 mt-0.5 max-w-xl">
                      Inspect the real-time Mel-Spectrogram, MFCC matrix, and Pitch/Energy contours
                      above, then click <span className="font-medium text-slate-700">Run Emotion Recognition</span>{' '}
                      to predict the speaker&apos;s emotional state.
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleAnalyzeEmotion}
                  disabled={isRecording || !audioBlob}
                  className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Run Analysis
                </button>
              </div>
            )}

            {!isAnalyzing && prediction && (
              <div className="mt-4 grid grid-cols-1 xl:grid-cols-2 gap-6">
                {/* Left: 5-class probability distribution */}
                <div className="space-y-3">
                  <div className="text-xs font-semibold text-slate-700">
                    Class Probability Distribution
                  </div>
                  <div className="space-y-2.5">
                    {prediction.probabilities.map((item) => {
                      const isTop = item.emotion === prediction.predictedEmotion;
                      return (
                        <div key={item.emotion} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span
                              className={
                                isTop ? 'font-semibold text-slate-900' : 'text-slate-600'
                              }
                            >
                              {item.emotion}
                            </span>
                            <span className="font-mono tabular-nums text-slate-800">
                              {item.probability.toFixed(1)}%
                            </span>
                          </div>
                          <div className="w-full h-2 bg-slate-100 rounded-xs overflow-hidden">
                            <div
                              className={`h-full transition-all duration-300 ${
                                isTop ? 'bg-[#2563EB]' : 'bg-slate-400'
                              }`}
                              style={{ width: `${Math.max(1, item.probability)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {prediction.transcript && (
                    <div className="pt-3 border-t border-slate-100">
                      <div className="text-xs font-medium text-slate-500">Detected Utterance</div>
                      <p className="text-sm text-slate-800 mt-1">{prediction.transcript}</p>
                    </div>
                  )}
                </div>

                {/* Right: Prosodic Summary & Acoustic Cues */}
                <div className="space-y-3">
                  <div>
                    <div className="text-xs font-semibold text-slate-700">Prosodic Assessment</div>
                    <p className="text-sm text-slate-700 leading-relaxed mt-1">
                      {prediction.summary}
                    </p>
                  </div>

                  {prediction.vocalCues.length > 0 && (
                    <div className="pt-2 border-t border-slate-100">
                      <div className="text-xs font-semibold text-slate-700 mb-2">
                        Supporting Acoustic Cues
                      </div>
                      <div className="divide-y divide-slate-100 border border-slate-200 rounded-xs">
                        {prediction.vocalCues.map((cue, idx) => (
                          <div key={idx} className="p-2.5 text-xs">
                            <div className="flex items-baseline justify-between gap-2">
                              <span className="font-semibold text-slate-900">{cue.feature}</span>
                              <span className="font-mono text-[11px] text-slate-500">
                                {cue.impact}
                              </span>
                            </div>
                            <div className="text-slate-600 mt-0.5">{cue.observation}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Bottom 4-Column Quantitative Acoustic Feature Readout Strip */}
      {features && (
        <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <div className="text-xs text-slate-500 font-medium">Mean Fundamental Pitch (F0)</div>
            <div className="mt-1.5 flex items-baseline">
              <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                {features.summary.meanPitchHz > 0 ? features.summary.meanPitchHz.toFixed(1) : '—'}
              </span>
              <span className="text-xs font-mono text-slate-500 ml-1.5">Hz</span>
            </div>
            <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-500">
              σ = ±{features.summary.pitchStdHz.toFixed(1)} Hz · Voiced {features.summary.voicedRatio}%
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-4">
            <div className="text-xs text-slate-500 font-medium">Mean RMS Energy</div>
            <div className="mt-1.5 flex items-baseline">
              <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                {features.summary.meanEnergyDb.toFixed(1)}
              </span>
              <span className="text-xs font-mono text-slate-500 ml-1.5">dBFS</span>
            </div>
            <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-500">
              Dynamic Range: {features.summary.dynamicRangeDb.toFixed(1)} dB
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-4">
            <div className="text-xs text-slate-500 font-medium">Spectral Centroid</div>
            <div className="mt-1.5 flex items-baseline">
              <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                {features.summary.meanCentroidHz.toLocaleString()}
              </span>
              <span className="text-xs font-mono text-slate-500 ml-1.5">Hz</span>
            </div>
            <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-500">
              Spectral Flux: {features.summary.meanFlux.toFixed(3)}
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-4">
            <div className="text-xs text-slate-500 font-medium">Zero-Crossing Rate</div>
            <div className="mt-1.5 flex items-baseline">
              <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                {features.summary.meanZcrHz.toLocaleString()}
              </span>
              <span className="text-xs font-mono text-slate-500 ml-1.5">Hz</span>
            </div>
            <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-500">
              MFCC[1..3]: {features.meanMfcc.slice(1, 4).map((v) => v.toFixed(1)).join(', ')}
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
