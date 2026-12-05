import React, { useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { MODEL_ARCHITECTURES } from '../data/serKnowledge';
import type { ModelArchitectureId } from '../types';

interface ModelArchitecturesViewProps {
  selectedModel: ModelArchitectureId;
  onSelectModelInNotebook: (model: ModelArchitectureId) => void;
}

export const ModelArchitecturesView: React.FC<ModelArchitecturesViewProps> = ({
  selectedModel,
  onSelectModelInNotebook,
}) => {
  const [activeId, setActiveId] = useState<ModelArchitectureId>(selectedModel);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const activeSpec =
    MODEL_ARCHITECTURES.find((m) => m.id === activeId) ?? MODEL_ARCHITECTURES[2];

  // SVG Training Curve geometry
  const W = 720;
  const H = 220;
  const padL = 44;
  const padR = 44;
  const padT = 18;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const pts = activeSpec.curve;
  const xFor = (i: number) => padL + (i / Math.max(1, pts.length - 1)) * plotW;
  const yAcc = (pct: number) => padT + plotH - (pct / 100) * plotH;
  const yLoss = (loss: number) => padT + plotH - (Math.min(1.8, loss) / 1.8) * plotH;

  const trainAccLine = pts.map((p, i) => `${xFor(i)},${yAcc(p.trainAcc)}`).join(' ');
  const valAccLine = pts.map((p, i) => `${xFor(i)},${yAcc(p.valAcc)}`).join(' ');
  const valLossLine = pts.map((p, i) => `${xFor(i)},${yLoss(p.valLoss)}`).join(' ');

  return (
    <div className="space-y-6">
      {/* Architecture Selector Bar */}
      <div className="bg-white border border-slate-200 rounded-md p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Deep Learning Architectures for Speech Emotion Recognition
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Compare layer topology, tensor dimensions, and reference convergence across CNN, RNN,
            and Bi-LSTM networks.
          </p>
        </div>
        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
          {MODEL_ARCHITECTURES.map((spec) => (
            <button
              key={spec.id}
              type="button"
              onClick={() => {
                setActiveId(spec.id);
                setHoverIdx(null);
              }}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-sm transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeId === spec.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {spec.shortName}
            </button>
          ))}
        </div>
      </div>

      {/* Architecture Detail & Layer Topology */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Overview & Layer Stack */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-md p-5 space-y-5">
          <div className="space-y-1.5">
            <div className="text-xs text-slate-500">{activeSpec.paradigm}</div>
            <h3 className="text-lg font-semibold text-slate-900">{activeSpec.name}</h3>
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-slate-600 tabular-nums pt-1">
              <span>{activeSpec.parameterRange}</span>
              <span aria-hidden="true">·</span>
              <span>{activeSpec.inferenceLatencyMs}</span>
            </div>
          </div>

          <div className="space-y-3 text-xs leading-relaxed border-t border-slate-100 pt-4">
            <div>
              <span className="font-semibold text-slate-800">Input Tensor: </span>
              <span className="font-mono text-slate-700">{activeSpec.inputTensor}</span>
            </div>
            <div>
              <span className="font-semibold text-slate-800">Acoustic Strengths: </span>
              <span className="text-slate-600">{activeSpec.strengths}</span>
            </div>
            <div>
              <span className="font-semibold text-slate-800">Design Trade-offs: </span>
              <span className="text-slate-600">{activeSpec.tradeoffs}</span>
            </div>
          </div>

          {/* Layer-by-layer table */}
          <div className="border-t border-slate-100 pt-4">
            <div className="text-xs font-semibold text-slate-800 mb-2.5">
              Layer-by-Layer Topology
            </div>
            <div className="border border-slate-200 rounded-xs divide-y divide-slate-200">
              {activeSpec.layers.map((layer, idx) => (
                <div
                  key={idx}
                  className="px-3 py-2.5 flex items-start justify-between gap-3 bg-white hover:bg-[#F8FAFC] transition-colors"
                >
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-slate-900">
                      {idx + 1}. {layer.name}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-0.5">{layer.detail}</div>
                  </div>
                  <div className="text-[11px] font-mono tabular-nums text-[#2563EB] shrink-0">
                    {layer.outputShape}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <button
            type="button"
            onClick={() => onSelectModelInNotebook(activeSpec.id)}
            className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 text-xs font-semibold text-white bg-[#2563EB] hover:bg-[#1D4ED8] rounded-md transition-colors cursor-pointer"
          >
            Open {activeSpec.shortName} in Jupyter Notebook
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Right: Convergence Curves & Benchmark Matrix */}
        <div className="lg:col-span-7 space-y-6">
          {/* Dual-axis convergence curve */}
          <div className="bg-white border border-slate-200 rounded-md p-5">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Reference Convergence Trajectory (RAVDESS 5-Class)
                </h3>
                <p className="text-xs text-slate-500">
                  Solid cobalt: Train Accuracy (%) · Dashed cobalt: Val Accuracy (%) · Dotted amber:
                  Val Loss
                </p>
              </div>
            </div>

            <div className="relative">
              <svg
                viewBox={`0 0 ${W} ${H}`}
                className="w-full h-56 block bg-[#F8FAFC] border border-slate-200 rounded-xs cursor-crosshair"
                onMouseMove={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const relX = ((e.clientX - rect.left) / rect.width) * W;
                  const ratio = Math.max(0, Math.min(1, (relX - padL) / plotW));
                  setHoverIdx(Math.round(ratio * (pts.length - 1)));
                }}
                onMouseLeave={() => setHoverIdx(null)}
                role="img"
                aria-label="Training accuracy and loss convergence chart"
              >
                {[0, 0.25, 0.5, 0.75, 1].map((t, idx) => {
                  const y = padT + t * plotH;
                  const accTick = Math.round(100 - t * 100);
                  const lossTick = (1.8 - t * 1.8).toFixed(1);
                  return (
                    <g key={idx}>
                      <line
                        x1={padL}
                        y1={y}
                        x2={W - padR}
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
                        {accTick}%
                      </text>
                      <text
                        x={W - padR + 6}
                        y={y + 3}
                        textAnchor="start"
                        className="fill-amber-700 text-[10px] font-mono"
                      >
                        {lossTick}
                      </text>
                    </g>
                  );
                })}

                <polyline
                  fill="none"
                  stroke="#D97706"
                  strokeWidth="1.6"
                  strokeDasharray="3 3"
                  points={valLossLine}
                />
                <polyline
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth="2"
                  strokeDasharray="6 3"
                  points={valAccLine}
                />
                <polyline
                  fill="none"
                  stroke="#1E3A8A"
                  strokeWidth="2.2"
                  points={trainAccLine}
                />

                {pts.map((p, i) => (
                  <g key={p.epoch}>
                    <text
                      x={xFor(i)}
                      y={H - 7}
                      textAnchor="middle"
                      className="fill-slate-500 text-[10px] font-mono"
                    >
                      Ep {p.epoch}
                    </text>
                    <circle cx={xFor(i)} cy={yAcc(p.valAcc)} r="3" fill="#2563EB" />
                  </g>
                ))}

                {hoverIdx !== null && (
                  <line
                    x1={xFor(hoverIdx)}
                    y1={padT}
                    x2={xFor(hoverIdx)}
                    y2={padT + plotH}
                    stroke="#0F172A"
                    strokeWidth="1"
                    strokeDasharray="3 3"
                  />
                )}
              </svg>

              {hoverIdx !== null && (
                <div className="absolute top-2 right-14 bg-slate-950/90 text-slate-100 border border-slate-700 px-2.5 py-1 rounded-xs text-[11px] font-mono tabular-nums pointer-events-none">
                  Epoch {pts[hoverIdx].epoch} · Train {pts[hoverIdx].trainAcc.toFixed(1)}% · Val{' '}
                  {pts[hoverIdx].valAcc.toFixed(1)}% · Val Loss {pts[hoverIdx].valLoss.toFixed(2)}
                </div>
              )}
            </div>
          </div>

          {/* Comparative Literature Benchmark Table */}
          <div className="bg-white border border-slate-200 rounded-md p-5">
            <div className="mb-3">
              <h3 className="text-sm font-semibold text-slate-900">
                5-Class Literature Reference Benchmarks
              </h3>
              <p className="text-xs text-slate-500">
                Typical stratified test accuracy (%) on MFCC + Pitch + Energy + Spectral feature
                sets across suggested datasets.
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-4 font-medium">Architecture</th>
                    <th className="py-2 px-3 font-medium">Parameters</th>
                    <th className="py-2 px-3 font-medium text-right">RAVDESS</th>
                    <th className="py-2 px-3 font-medium text-right">TESS</th>
                    <th className="py-2 pl-3 font-medium text-right">EMO-DB</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {MODEL_ARCHITECTURES.map((spec) => {
                    const isSelected = spec.id === activeId;
                    return (
                      <tr
                        key={spec.id}
                        onClick={() => setActiveId(spec.id)}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? 'bg-[#2563EB]/5' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="py-2.5 pr-4 font-sans font-semibold text-slate-900">
                          {spec.shortName}
                        </td>
                        <td className="py-2.5 px-3 text-slate-600">{spec.parameterRange}</td>
                        <td className="py-2.5 px-3 text-right text-slate-900">
                          {spec.benchmarks.ravdess.toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-900">
                          {spec.benchmarks.tess.toFixed(1)}%
                        </td>
                        <td className="py-2.5 pl-3 text-right text-slate-900">
                          {spec.benchmarks.emodb.toFixed(1)}%
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
