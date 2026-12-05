import React, { useMemo, useState } from 'react';
import { Check, Copy, Download, FileCode2, Play } from 'lucide-react';
import { buildNotebookCells, triggerIpynbDownload } from '../data/notebookData';
import type { DatasetId, ModelArchitectureId, NotebookConfig } from '../types';

interface JupyterNotebookViewProps {
  config: NotebookConfig;
  onChangeConfig: (next: NotebookConfig) => void;
}

export const JupyterNotebookView: React.FC<JupyterNotebookViewProps> = ({
  config,
  onChangeConfig,
}) => {
  const cells = useMemo(() => buildNotebookCells(config), [config]);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [copiedAll, setCopiedAll] = useState(false);
  const [revealedOutputs, setRevealedOutputs] = useState<Record<string, boolean>>({
    'cell-imports': true,
    'cell-datasets': true,
    'cell-model': true,
    'cell-train': true,
  });

  const handleCopyCell = async (id: string, source: string) => {
    try {
      await navigator.clipboard.writeText(source);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1600);
    } catch {
      // Clipboard blocked in some embedded contexts
    }
  };

  const handleCopyAllPython = async () => {
    const script = cells
      .filter((c) => c.cellType === 'code')
      .map((c) => `# --- ${c.title} ---\n${c.source}`)
      .join('\n\n');
    try {
      await navigator.clipboard.writeText(script);
      setCopiedAll(true);
      window.setTimeout(() => setCopiedAll(false), 1800);
    } catch {
      // Clipboard blocked
    }
  };

  const toggleOutput = (id: string) => {
    setRevealedOutputs((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const filename = `speech_emotion_recognition_${config.model}_${config.dataset}.ipynb`;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[320px_1fr] gap-6 items-start">
      {/* Left: Notebook Configuration Controls */}
      <aside className="bg-white border border-slate-200 rounded-md divide-y divide-slate-200 lg:sticky lg:top-20">
        <div className="p-4 space-y-1">
          <h2 className="text-sm font-semibold text-slate-900">Notebook Generator</h2>
          <p className="text-xs text-slate-500">
            Configure model architecture, dataset loader, and training hyperparameters. Every cell
            and the exported <span className="font-mono">.ipynb</span> update live.
          </p>
        </div>

        <div className="p-4 space-y-4">
          {/* Model selection */}
          <div className="space-y-1.5">
            <label className="block text-xs font-medium text-slate-700">
              Deep Learning Model
            </label>
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
              {(
                [
                  { id: 'cnn', label: '2D CNN' },
                  { id: 'rnn', label: 'RNN' },
                  { id: 'lstm', label: 'Bi-LSTM' },
                ] as { id: ModelArchitectureId; label: string }[]
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => onChangeConfig({ ...config, model: m.id })}
                  className={`py-1.5 text-xs font-medium rounded-sm transition-colors whitespace-nowrap cursor-pointer ${
                    config.model === m.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {/* Dataset selection */}
          <div className="space-y-1.5">
            <label htmlFor="nb-dataset" className="block text-xs font-medium text-slate-700">
              Dataset Loader
            </label>
            <select
              id="nb-dataset"
              value={config.dataset}
              onChange={(e) =>
                onChangeConfig({ ...config, dataset: e.target.value as DatasetId })
              }
              className="w-full px-3 py-2 text-xs font-medium text-slate-900 bg-[#F8FAFC] border border-slate-200 rounded-md focus:outline-none focus:border-[#2563EB]"
            >
              <option value="ravdess">RAVDESS (864 clips · 5 classes)</option>
              <option value="tess">TESS (2,000 clips · 5 classes)</option>
              <option value="emodb">EMO-DB (408 clips · 5 classes)</option>
              <option value="combined">Combined (RAVDESS + TESS + EMO-DB)</option>
            </select>
          </div>

          {/* Epochs slider */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs">
              <span className="text-slate-600">Training Epochs</span>
              <span className="font-mono tabular-nums font-medium text-slate-900">
                {config.epochs}
              </span>
            </div>
            <input
              type="range"
              min={20}
              max={100}
              step={5}
              value={config.epochs}
              onChange={(e) => onChangeConfig({ ...config, epochs: Number(e.target.value) })}
              className="w-full lab-slider"
            />
          </div>

          {/* Batch Size & Learning Rate */}
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <label htmlFor="nb-batch" className="block text-xs text-slate-600">
                Batch Size
              </label>
              <select
                id="nb-batch"
                value={config.batchSize}
                onChange={(e) =>
                  onChangeConfig({ ...config, batchSize: Number(e.target.value) })
                }
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-[#F8FAFC] border border-slate-200 rounded-md"
              >
                <option value={16}>16</option>
                <option value={32}>32</option>
                <option value={64}>64</option>
              </select>
            </div>
            <div className="space-y-1">
              <label htmlFor="nb-lr" className="block text-xs text-slate-600">
                Learning Rate
              </label>
              <select
                id="nb-lr"
                value={config.learningRate}
                onChange={(e) =>
                  onChangeConfig({ ...config, learningRate: Number(e.target.value) })
                }
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-[#F8FAFC] border border-slate-200 rounded-md"
              >
                <option value={0.003}>0.003</option>
                <option value={0.001}>0.001</option>
                <option value={0.0005}>0.0005</option>
              </select>
            </div>
          </div>

          {/* MFCC Count & Sample Rate */}
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <label htmlFor="nb-mfcc" className="block text-xs text-slate-600">
                MFCC Coeffs
              </label>
              <select
                id="nb-mfcc"
                value={config.nMfcc}
                onChange={(e) => onChangeConfig({ ...config, nMfcc: Number(e.target.value) })}
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-[#F8FAFC] border border-slate-200 rounded-md"
              >
                <option value={13}>13</option>
                <option value={20}>20</option>
                <option value={40}>40</option>
              </select>
            </div>
            <div className="space-y-1">
              <label htmlFor="nb-sr" className="block text-xs text-slate-600">
                Sample Rate
              </label>
              <select
                id="nb-sr"
                value={config.sampleRate}
                onChange={(e) =>
                  onChangeConfig({ ...config, sampleRate: Number(e.target.value) })
                }
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-[#F8FAFC] border border-slate-200 rounded-md"
              >
                <option value={16000}>16,000 Hz</option>
                <option value={22050}>22,050 Hz</option>
              </select>
            </div>
          </div>

          {/* Data Augmentation toggle */}
          <label className="flex items-center justify-between pt-1 cursor-pointer select-none">
            <div>
              <div className="text-xs font-medium text-slate-700">Audio Augmentation</div>
              <div className="text-[11px] text-slate-500">Gaussian noise + pitch shift</div>
            </div>
            <input
              type="checkbox"
              checked={config.useAugmentation}
              onChange={(e) =>
                onChangeConfig({ ...config, useAugmentation: e.target.checked })
              }
              className="w-4 h-4 rounded border-slate-300 text-[#2563EB] focus:ring-[#2563EB]"
            />
          </label>
        </div>

        {/* Export Buttons */}
        <div className="p-4 bg-[#F8FAFC] space-y-2 rounded-b-md">
          <button
            type="button"
            onClick={() => triggerIpynbDownload(config)}
            className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 text-xs font-semibold text-white bg-[#2563EB] hover:bg-[#1D4ED8] rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Download Jupyter Notebook (.ipynb)
          </button>
          <button
            type="button"
            onClick={handleCopyAllPython}
            className="w-full inline-flex items-center justify-center gap-2 py-2 px-4 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            {copiedAll ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600" />
                Copied All Code Cells
              </>
            ) : (
              <>
                <FileCode2 className="w-3.5 h-3.5" />
                Copy Complete Python Script
              </>
            )}
          </button>
          <p className="text-[11px] text-slate-500 leading-relaxed pt-1">
            Valid <span className="font-mono">nbformat 4.5</span> JSON ready to open directly in
            JupyterLab, VS Code, or Google Colab.
          </p>
        </div>
      </aside>

      {/* Right: Interactive Jupyter Notebook Document */}
      <section className="space-y-4 min-w-0">
        {/* Notebook File Header */}
        <div className="bg-white border border-slate-200 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="text-sm font-mono font-semibold text-slate-900 truncate">{filename}</div>
            <div className="text-xs text-slate-500 flex flex-wrap items-center gap-2 mt-0.5">
              <span>Python 3 (ipykernel)</span>
              <span aria-hidden="true">·</span>
              <span>{cells.length} cells</span>
              <span aria-hidden="true">·</span>
              <span>librosa + TensorFlow Keras</span>
            </div>
          </div>
          <button
            type="button"
            onClick={() => triggerIpynbDownload(config)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Export .ipynb
          </button>
        </div>

        {/* Notebook Cells */}
        <div className="space-y-4">
          {cells.map((cell) => {
            if (cell.cellType === 'markdown') {
              return (
                <article
                  key={cell.id}
                  className="bg-white border border-slate-200 rounded-md p-5 space-y-2"
                >
                  <div className="text-xs font-mono text-slate-400">Markdown Cell</div>
                  <h3 className="text-lg font-semibold text-slate-900">
                    Task 2: Emotion Recognition from Speech
                  </h3>
                  <div className="text-xs text-slate-600 flex flex-wrap items-center gap-2">
                    <span>Classes: Happy, Sad, Angry, Neutral, Fearful</span>
                    <span aria-hidden="true">·</span>
                    <span>Model: {config.model.toUpperCase()}</span>
                    <span aria-hidden="true">·</span>
                    <span>Dataset: {config.dataset.toUpperCase()}</span>
                    <span aria-hidden="true">·</span>
                    <span>Features: {config.nMfcc} MFCCs + Pitch + RMS + Spectral</span>
                  </div>
                  <p className="text-sm text-slate-600 leading-relaxed pt-1">
                    Run these cells sequentially in JupyterLab, VS Code, or Google Colab to
                    preprocess audio files, extract acoustic feature sequences, train the selected
                    neural network, evaluate the 5-class confusion matrix, and export inference
                    artifacts.
                  </p>
                </article>
              );
            }

            const isOutputShown = Boolean(revealedOutputs[cell.id]);

            return (
              <article
                key={cell.id}
                className="bg-white border border-slate-200 rounded-md overflow-hidden"
              >
                {/* Cell Header */}
                <div className="px-4 py-2.5 bg-[#F8FAFC] border-b border-slate-200 flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3 min-w-0">
                    <span className="font-mono text-xs text-slate-500 shrink-0 tabular-nums">
                      In [{cell.executionOrder ?? ' '}]:
                    </span>
                    <h4 className="text-xs font-semibold text-slate-800 truncate">{cell.title}</h4>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    {cell.sampleOutput && (
                      <button
                        type="button"
                        onClick={() => toggleOutput(cell.id)}
                        className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-slate-600 hover:text-slate-900 bg-white border border-slate-200 rounded-xs transition-colors cursor-pointer whitespace-nowrap"
                      >
                        <Play className="w-3 h-3" />
                        {isOutputShown ? 'Hide Output' : 'Preview Output'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => handleCopyCell(cell.id, cell.source)}
                      className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-slate-600 hover:text-slate-900 bg-white border border-slate-200 rounded-xs transition-colors cursor-pointer whitespace-nowrap"
                    >
                      {copiedId === cell.id ? (
                        <>
                          <Check className="w-3 h-3 text-emerald-600" />
                          Copied
                        </>
                      ) : (
                        <>
                          <Copy className="w-3 h-3" />
                          Copy
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* Code Block */}
                <div className="p-4 bg-[#0B1120] overflow-x-auto">
                  <pre className="text-xs font-mono leading-relaxed text-slate-100">
                    <code>{cell.source}</code>
                  </pre>
                </div>

                {/* Expected Stdout Preview */}
                {cell.sampleOutput && isOutputShown && (
                  <div className="px-4 py-3 bg-[#F8FAFC] border-t border-slate-200">
                    <div className="text-[11px] font-mono text-slate-500 mb-1">
                      Expected stdout preview (reference run):
                    </div>
                    <pre className="text-xs font-mono text-slate-800 whitespace-pre-wrap leading-relaxed tabular-nums">
                      {cell.sampleOutput}
                    </pre>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </section>
    </div>
  );
};
