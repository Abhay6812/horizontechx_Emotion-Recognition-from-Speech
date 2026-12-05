import React, { useEffect, useRef, useState } from 'react';
import type { AudioAnalysisFeatures } from '../types';

/** Scientific Viridis-inspired RGB ramp for power spectrograms (0 = -80 dB, 1 = 0 dB) */
function viridisRgb(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  const stops: [number, number, number][] = [
    [15, 23, 42],   // deep slate
    [30, 58, 138],  // deep indigo-blue
    [37, 99, 235],  // calibrated cobalt
    [6, 182, 212],  // cyan
    [245, 158, 11], // amber
    [254, 243, 199] // hot highlight
  ];
  const scaled = x * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ];
}

/** Diverging cool-to-warm RGB ramp for signed MFCC values */
function coolwarmRgb(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  if (x < 0.5) {
    const f = x * 2;
    return [
      Math.round(29 + (241 - 29) * f),
      Math.round(78 + (245 - 78) * f),
      Math.round(216 + (249 - 216) * f),
    ];
  }
  const f = (x - 0.5) * 2;
  return [
    Math.round(241 + (217 - 241) * f),
    Math.round(245 + (119 - 245) * f),
    Math.round(249 + (6 - 249) * f),
  ];
}

interface WaveformStripProps {
  waveform: number[];
  durationSec: number;
  currentTime: number;
  onSeek: (timeSec: number) => void;
}

export const WaveformStrip: React.FC<WaveformStripProps> = ({
  waveform,
  durationSec,
  currentTime,
  onSeek,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const progressRatio = durationSec > 0 ? Math.max(0, Math.min(1, currentTime / durationSec)) : 0;

  const handleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!svgRef.current || durationSec <= 0) return;
    const rect = svgRef.current.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(ratio * durationSec);
  };

  return (
    <div className="bg-white border border-slate-200 rounded-md p-3">
      <div className="flex items-center justify-between mb-1.5 text-xs text-slate-500">
        <span className="font-medium text-slate-700">Time-Domain Waveform</span>
        <span className="font-mono tabular-nums">
          {currentTime.toFixed(2)} s / {durationSec.toFixed(2)} s
        </span>
      </div>
      <svg
        ref={svgRef}
        viewBox="0 0 1000 72"
        preserveAspectRatio="none"
        onClick={handleClick}
        className="w-full h-16 cursor-crosshair block bg-[#F8FAFC] border border-slate-200/80 rounded-sm"
        role="img"
        aria-label="Audio time-domain waveform"
      >
        <line x1="0" y1="36" x2="1000" y2="36" stroke="#CBD5E1" strokeWidth="1" />
        {waveform.map((val, idx) => {
          const x = (idx / Math.max(1, waveform.length - 1)) * 1000;
          const barH = Math.max(2, Math.abs(val) * 32);
          const played = idx / waveform.length <= progressRatio;
          return (
            <line
              key={idx}
              x1={x}
              y1={36 - barH}
              x2={x}
              y2={36 + barH}
              stroke={played ? '#2563EB' : '#94A3B8'}
              strokeWidth="2.5"
            />
          );
        })}
        <line
          x1={progressRatio * 1000}
          y1="0"
          x2={progressRatio * 1000}
          y2="72"
          stroke="#0F172A"
          strokeWidth="1.5"
        />
      </svg>
    </div>
  );
};

interface MelSpectrogramCanvasProps {
  features: AudioAnalysisFeatures;
  currentTime: number;
  onSeek: (timeSec: number) => void;
}

export const MelSpectrogramCanvas: React.FC<MelSpectrogramCanvasProps> = ({
  features,
  currentTime,
  onSeek,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [probe, setProbe] = useState<{
    timeSec: number;
    freqHz: number;
    db: number;
    xPct: number;
    yPct: number;
  } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const frames = features.melSpectrogram.length;
    const mels = features.numMels;
    canvas.width = Math.max(1, frames);
    canvas.height = Math.max(1, mels);

    const imgData = ctx.createImageData(frames, mels);
    for (let f = 0; f < frames; f++) {
      const row = features.melSpectrogram[f];
      for (let m = 0; m < mels; m++) {
        const db = row[m] ?? -80;
        const norm = (db + 80) / 80;
        const [r, g, b] = viridisRgb(norm);
        const y = mels - 1 - m; // low frequencies at bottom
        const idx = (y * frames + f) * 4;
        imgData.data[idx] = r;
        imgData.data[idx + 1] = g;
        imgData.data[idx + 2] = b;
        imgData.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [features]);

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const xPct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const yPct = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const frameIdx = Math.min(
      features.melSpectrogram.length - 1,
      Math.floor(xPct * features.melSpectrogram.length)
    );
    const melIdx = Math.min(
      features.numMels - 1,
      Math.floor((1 - yPct) * features.numMels)
    );
    const maxHz = Math.min(8000, features.sampleRate / 2);
    const melMax = 2595 * Math.log10(1 + maxHz / 700);
    const melMin = 2595 * Math.log10(1 + 40 / 700);
    const melVal = melMin + (melIdx / Math.max(1, features.numMels - 1)) * (melMax - melMin);
    const freqHz = Math.round(700 * (Math.pow(10, melVal / 2595) - 1));
    const db = features.melSpectrogram[frameIdx]?.[melIdx] ?? -80;

    setProbe({
      timeSec: Number((xPct * features.durationSec).toFixed(2)),
      freqHz,
      db: Number(db.toFixed(1)),
      xPct: xPct * 100,
      yPct: yPct * 100,
    });
  };

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(ratio * features.durationSec);
  };

  const playheadPct =
    features.durationSec > 0 ? Math.min(100, (currentTime / features.durationSec) * 100) : 0;

  return (
    <div className="bg-white border border-slate-200 rounded-md p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">Log Mel-Spectrogram</h3>
          <p className="text-xs text-slate-500">
            {features.numMels} Mel bands · {features.numFrames} STFT frames · 40 Hz to{' '}
            {Math.min(8000, features.sampleRate / 2).toLocaleString()} Hz
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono tabular-nums text-slate-500">
          <span>-80 dB</span>
          <div
            className="w-28 h-2.5 rounded-xs border border-slate-300"
            style={{
              background:
                'linear-gradient(90deg, #0F172A 0%, #1E3A8A 25%, #2563EB 45%, #06B6D4 65%, #F59E0B 85%, #FEF3C7 100%)',
            }}
          />
          <span>0 dB</span>
        </div>
      </div>

      <div className="flex gap-2">
        {/* Y-Axis frequency ticks */}
        <div className="flex flex-col justify-between text-[11px] font-mono tabular-nums text-slate-500 py-0.5 select-none w-12 text-right shrink-0">
          <span>8.0 kHz</span>
          <span>4.0 kHz</span>
          <span>1.5 kHz</span>
          <span>500 Hz</span>
          <span>40 Hz</span>
        </div>

        {/* Canvas viewport */}
        <div
          className="relative flex-1 h-64 bg-slate-950 border border-slate-300 rounded-xs overflow-hidden cursor-crosshair"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setProbe(null)}
          onClick={handleClick}
        >
          <canvas
            ref={canvasRef}
            className="w-full h-full block"
            style={{ imageRendering: 'pixelated' }}
          />
          {/* Playhead line */}
          <div
            className="absolute top-0 bottom-0 w-px bg-white/90 pointer-events-none"
            style={{ left: `${playheadPct}%` }}
          />
          {/* Crosshair guide */}
          {probe && (
            <>
              <div
                className="absolute top-0 bottom-0 w-px bg-white/40 pointer-events-none"
                style={{ left: `${probe.xPct}%` }}
              />
              <div
                className="absolute left-0 right-0 h-px bg-white/40 pointer-events-none"
                style={{ top: `${probe.yPct}%` }}
              />
              <div className="absolute top-2 right-2 bg-slate-950/90 text-slate-100 border border-slate-700 px-2.5 py-1 rounded-xs text-[11px] font-mono tabular-nums pointer-events-none">
                t = {probe.timeSec.toFixed(2)} s · f = {probe.freqHz} Hz · {probe.db} dB
              </div>
            </>
          )}
        </div>
      </div>

      {/* X-Axis time ticks */}
      <div className="flex justify-between text-[11px] font-mono tabular-nums text-slate-500 pl-14 mt-1.5 select-none">
        <span>0.00 s</span>
        <span>{(features.durationSec * 0.25).toFixed(2)} s</span>
        <span>{(features.durationSec * 0.5).toFixed(2)} s</span>
        <span>{(features.durationSec * 0.75).toFixed(2)} s</span>
        <span>{features.durationSec.toFixed(2)} s</span>
      </div>
    </div>
  );
};

interface MfccHeatmapCanvasProps {
  features: AudioAnalysisFeatures;
}

export const MfccHeatmapCanvas: React.FC<MfccHeatmapCanvasProps> = ({ features }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [probe, setProbe] = useState<{
    frame: number;
    timeSec: number;
    coeff: number;
    value: number;
    xPct: number;
    yPct: number;
  } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const frames = features.mfccMatrix.length;
    const coeffs = features.numMfcc;
    canvas.width = Math.max(1, frames);
    canvas.height = Math.max(1, coeffs);

    // Find symmetric normalization scale excluding C0 energy term for clearer contrast
    let maxMag = 1;
    for (let f = 0; f < frames; f++) {
      for (let c = 1; c < coeffs; c++) {
        const v = Math.abs(features.mfccMatrix[f][c] ?? 0);
        if (v > maxMag) maxMag = v;
      }
    }

    const imgData = ctx.createImageData(frames, coeffs);
    for (let f = 0; f < frames; f++) {
      const row = features.mfccMatrix[f];
      for (let c = 0; c < coeffs; c++) {
        const val = row[c] ?? 0;
        const norm = c === 0 ? 0.5 + Math.max(-0.5, Math.min(0.5, val / (maxMag * 6))) : 0.5 + Math.max(-0.5, Math.min(0.5, val / (maxMag * 1.4)));
        const [r, g, b] = coolwarmRgb(norm);
        const y = coeffs - 1 - c; // C0 at bottom
        const idx = (y * frames + f) * 4;
        imgData.data[idx] = r;
        imgData.data[idx + 1] = g;
        imgData.data[idx + 2] = b;
        imgData.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [features]);

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const xPct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const yPct = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const frame = Math.min(
      features.mfccMatrix.length - 1,
      Math.floor(xPct * features.mfccMatrix.length)
    );
    const coeff = Math.min(
      features.numMfcc - 1,
      Math.floor((1 - yPct) * features.numMfcc)
    );
    const value = features.mfccMatrix[frame]?.[coeff] ?? 0;
    const timeSec = features.frameTimes[frame] ?? 0;
    setProbe({
      frame,
      timeSec: Number(timeSec.toFixed(2)),
      coeff,
      value: Number(value.toFixed(2)),
      xPct: xPct * 100,
      yPct: yPct * 100,
    });
  };

  return (
    <div className="bg-white border border-slate-200 rounded-md p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            MFCC Cepstral Matrix (DCT-II)
          </h3>
          <p className="text-xs text-slate-500">
            C0 through C{features.numMfcc - 1} · {features.numFrames} temporal frames
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono tabular-nums text-slate-500">
          <span>Neg</span>
          <div
            className="w-24 h-2.5 rounded-xs border border-slate-300"
            style={{
              background: 'linear-gradient(90deg, #1D4ED8 0%, #F1F5F9 50%, #D97706 100%)',
            }}
          />
          <span>Pos</span>
        </div>
      </div>

      <div className="flex gap-2">
        <div className="flex flex-col justify-between text-[11px] font-mono tabular-nums text-slate-500 py-0.5 select-none w-12 text-right shrink-0">
          <span>C{features.numMfcc - 1}</span>
          <span>C{Math.floor(features.numMfcc * 0.66)}</span>
          <span>C{Math.floor(features.numMfcc * 0.33)}</span>
          <span>C0</span>
        </div>

        <div
          className="relative flex-1 h-64 bg-slate-100 border border-slate-300 rounded-xs overflow-hidden cursor-crosshair"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setProbe(null)}
        >
          <canvas
            ref={canvasRef}
            className="w-full h-full block"
            style={{ imageRendering: 'pixelated' }}
          />
          {probe && (
            <>
              <div
                className="absolute top-0 bottom-0 w-px bg-slate-900/50 pointer-events-none"
                style={{ left: `${probe.xPct}%` }}
              />
              <div
                className="absolute left-0 right-0 h-px bg-slate-900/50 pointer-events-none"
                style={{ top: `${probe.yPct}%` }}
              />
              <div className="absolute top-2 right-2 bg-slate-950/90 text-slate-100 border border-slate-700 px-2.5 py-1 rounded-xs text-[11px] font-mono tabular-nums pointer-events-none">
                Frame {probe.frame} ({probe.timeSec.toFixed(2)} s) · C{probe.coeff} = {probe.value}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Mean MFCC bar summary for C1..C12 */}
      <div className="mt-4 pt-3 border-t border-slate-100">
        <div className="text-xs font-medium text-slate-600 mb-2">
          Time-Averaged Cepstral Vector (C1–C{Math.min(12, features.numMfcc - 1)})
        </div>
        <div className="grid grid-cols-6 sm:grid-cols-12 gap-1.5">
          {features.meanMfcc.slice(1, 13).map((val, idx) => (
            <div
              key={idx}
              className="bg-[#F8FAFC] border border-slate-200 rounded-xs px-1.5 py-1 text-center"
            >
              <div className="text-[10px] font-mono text-slate-400">C{idx + 1}</div>
              <div className="text-xs font-mono tabular-nums font-medium text-slate-800">
                {val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1)}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

interface ProsodyContourChartProps {
  features: AudioAnalysisFeatures;
}

export const ProsodyContourChart: React.FC<ProsodyContourChartProps> = ({ features }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [showCentroid, setShowCentroid] = useState<boolean>(true);

  const n = features.numFrames;
  const width = 900;
  const height = 240;
  const padL = 48;
  const padR = 48;
  const padT = 18;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const xFor = (i: number) => padL + (i / Math.max(1, n - 1)) * plotW;
  const yPitch = (hz: number) => {
    const clamped = Math.max(60, Math.min(500, hz));
    return padT + plotH - ((clamped - 60) / 440) * plotH;
  };
  const yEnergy = (db: number) => {
    const clamped = Math.max(-70, Math.min(0, db));
    return padT + plotH - ((clamped + 70) / 70) * plotH;
  };
  const yCentroid = (hz: number) => {
    const clamped = Math.max(0, Math.min(4500, hz));
    return padT + plotH - (clamped / 4500) * plotH;
  };

  // Break pitch segments across unvoiced frames (0 Hz)
  const pitchSegments: string[] = [];
  let currentSeg: string[] = [];
  for (let i = 0; i < n; i++) {
    const p = features.pitchContour[i];
    if (p > 0) {
      currentSeg.push(`${xFor(i).toFixed(1)},${yPitch(p).toFixed(1)}`);
    } else if (currentSeg.length > 0) {
      pitchSegments.push(currentSeg.join(' '));
      currentSeg = [];
    }
  }
  if (currentSeg.length > 0) pitchSegments.push(currentSeg.join(' '));

  const energyPoints = features.energyContour
    .map((e, i) => `${xFor(i).toFixed(1)},${yEnergy(e).toFixed(1)}`)
    .join(' ');

  const centroidPoints = features.centroidContour
    .map((c, i) => `${xFor(i).toFixed(1)},${yCentroid(c).toFixed(1)}`)
    .join(' ');

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const ratio = Math.max(0, Math.min(1, (relX - padL) / plotW));
    setHoverIdx(Math.round(ratio * (n - 1)));
  };

  return (
    <div className="bg-white border border-slate-200 rounded-md p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Pitch (F0), RMS Energy &amp; Spectral Centroid Contours
          </h3>
          <p className="text-xs text-slate-500">
            Solid cobalt: F0 pitch (Hz) · Dashed amber: RMS energy (dBFS)
            {showCentroid ? ' · Dotted slate: Spectral centroid' : ''}
          </p>
        </div>
        <label className="flex items-center gap-2 text-xs text-slate-600 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={showCentroid}
            onChange={(e) => setShowCentroid(e.target.checked)}
            className="rounded border-slate-300 text-[#2563EB] focus:ring-[#2563EB]"
          />
          <span>Overlay Spectral Centroid</span>
        </label>
      </div>

      <div className="relative">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-64 block bg-[#F8FAFC] border border-slate-200 rounded-xs cursor-crosshair"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
          role="img"
          aria-label="Pitch and energy prosody contour chart"
        >
          {/* Horizontal hairline grid */}
          {[0, 0.25, 0.5, 0.75, 1].map((t, idx) => {
            const y = padT + t * plotH;
            const pitchLabel = Math.round(500 - t * 440);
            const energyLabel = Math.round(0 - t * 70);
            return (
              <g key={idx}>
                <line
                  x1={padL}
                  y1={y}
                  x2={width - padR}
                  y2={y}
                  stroke="#E2E8F0"
                  strokeWidth="1"
                />
                <text
                  x={padL - 6}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-slate-500 text-[10px] font-mono"
                >
                  {pitchLabel} Hz
                </text>
                <text
                  x={width - padR + 6}
                  y={y + 3}
                  textAnchor="start"
                  className="fill-amber-700 text-[10px] font-mono"
                >
                  {energyLabel} dB
                </text>
              </g>
            );
          })}

          {/* Spectral Centroid */}
          {showCentroid && (
            <polyline
              fill="none"
              stroke="#64748B"
              strokeWidth="1.25"
              strokeDasharray="2 3"
              points={centroidPoints}
            />
          )}

          {/* RMS Energy */}
          <polyline
            fill="none"
            stroke="#D97706"
            strokeWidth="1.75"
            strokeDasharray="6 3"
            points={energyPoints}
          />

          {/* Pitch F0 voiced segments */}
          {pitchSegments.map((pts, idx) => (
            <polyline
              key={idx}
              fill="none"
              stroke="#2563EB"
              strokeWidth="2.2"
              points={pts}
            />
          ))}

          {/* X-axis ticks */}
          {[0, 0.25, 0.5, 0.75, 1].map((t, idx) => (
            <text
              key={idx}
              x={padL + t * plotW}
              y={height - 7}
              textAnchor="middle"
              className="fill-slate-500 text-[10px] font-mono"
            >
              {(features.durationSec * t).toFixed(2)} s
            </text>
          ))}

          {/* Hover crosshair */}
          {hoverIdx !== null && (
            <g>
              <line
                x1={xFor(hoverIdx)}
                y1={padT}
                x2={xFor(hoverIdx)}
                y2={padT + plotH}
                stroke="#0F172A"
                strokeWidth="1"
                strokeDasharray="3 3"
              />
              {features.pitchContour[hoverIdx] > 0 && (
                <circle
                  cx={xFor(hoverIdx)}
                  cy={yPitch(features.pitchContour[hoverIdx])}
                  r="4"
                  fill="#2563EB"
                  stroke="#FFFFFF"
                  strokeWidth="1.5"
                />
              )}
              <circle
                cx={xFor(hoverIdx)}
                cy={yEnergy(features.energyContour[hoverIdx])}
                r="3.5"
                fill="#D97706"
                stroke="#FFFFFF"
                strokeWidth="1.5"
              />
            </g>
          )}
        </svg>

        {hoverIdx !== null && (
          <div className="absolute top-2 right-14 bg-slate-950/90 text-slate-100 border border-slate-700 px-2.5 py-1 rounded-xs text-[11px] font-mono tabular-nums pointer-events-none">
            t = {(features.frameTimes[hoverIdx] ?? 0).toFixed(2)} s · F0 ={' '}
            {features.pitchContour[hoverIdx] > 0
              ? `${features.pitchContour[hoverIdx]} Hz`
              : 'Unvoiced'}{' '}
            · RMS = {features.energyContour[hoverIdx]} dB · Centroid ={' '}
            {features.centroidContour[hoverIdx]} Hz
          </div>
        )}
      </div>
    </div>
  );
};
