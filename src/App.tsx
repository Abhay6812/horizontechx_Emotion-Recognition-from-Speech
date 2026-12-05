import { useState } from 'react';
import { Download } from 'lucide-react';
import { DEFAULT_NOTEBOOK_CONFIG, triggerIpynbDownload } from './data/notebookData';
import type { DatasetId, ModelArchitectureId, NotebookConfig } from './types';
import { SpeechAnalyzerView } from './components/SpeechAnalyzerView';
import { JupyterNotebookView } from './components/JupyterNotebookView';
import { ModelArchitecturesView } from './components/ModelArchitecturesView';
import { DatasetsView } from './components/DatasetsView';

type ActiveSection = 'analyzer' | 'notebook' | 'models' | 'datasets';

const NAV_ITEMS: { id: ActiveSection; label: string }[] = [
  { id: 'analyzer', label: 'Speech Analyzer' },
  { id: 'notebook', label: 'Jupyter Notebook' },
  { id: 'models', label: 'Models' },
  { id: 'datasets', label: 'Datasets' },
];

export default function App() {
  const [activeSection, setActiveSection] = useState<ActiveSection>('analyzer');
  const [notebookConfig, setNotebookConfig] = useState<NotebookConfig>(DEFAULT_NOTEBOOK_CONFIG);

  const handleConfigureModelInNotebook = (model: ModelArchitectureId) => {
    setNotebookConfig((prev) => ({ ...prev, model }));
    setActiveSection('notebook');
  };

  const handleConfigureDatasetInNotebook = (dataset: DatasetId) => {
    setNotebookConfig((prev) => ({ ...prev, dataset }));
    setActiveSection('notebook');
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-[#0F172A]">
      {/* Strict 3-Zone Top Navigation Bar */}
      <header className="sticky top-0 z-30 bg-white border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-8">
          {/* Zone 1: Single-element brand wordmark */}
          <button
            type="button"
            onClick={() => setActiveSection('analyzer')}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            ProsodyLab
          </button>

          {/* Zone 2: 4 clean single-line text nav links */}
          <nav
            aria-label="Primary sections"
            className="flex items-center gap-6 overflow-x-auto no-scrollbar"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeSection === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveSection(item.id)}
                  className={`py-4 text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'border-[#2563EB] text-slate-900'
                      : 'border-transparent text-slate-600 hover:text-slate-900 hover:border-slate-300'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 primary CTA action */}
          <div className="shrink-0">
            <button
              type="button"
              onClick={() => triggerIpynbDownload(notebookConfig)}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#2563EB] hover:bg-[#1D4ED8] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Download .ipynb
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace Container */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6 space-y-6">
        {/* Compact Workspace Heading */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-3 pb-4 border-b border-slate-200">
          <div className="space-y-1 max-w-3xl">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-900 [text-wrap:balance]">
              Emotion Recognition from Speech
            </h1>
            <p className="text-sm text-slate-600">
              Extract MFCCs, fundamental pitch (F0), RMS energy, and spectral variations in real
              time, classify five emotional states, and export a trainable Jupyter Notebook for
              CNN, RNN, and LSTM architectures.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono shrink-0">
            <span>5 Classes</span>
            <span aria-hidden="true">·</span>
            <span>MFCC + Pitch + Energy</span>
            <span aria-hidden="true">·</span>
            <span>RAVDESS / TESS / EMO-DB</span>
          </div>
        </div>

        {/* Active View */}
        {activeSection === 'analyzer' && <SpeechAnalyzerView />}
        {activeSection === 'notebook' && (
          <JupyterNotebookView
            config={notebookConfig}
            onChangeConfig={setNotebookConfig}
          />
        )}
        {activeSection === 'models' && (
          <ModelArchitecturesView
            selectedModel={notebookConfig.model}
            onSelectModelInNotebook={handleConfigureModelInNotebook}
          />
        )}
        {activeSection === 'datasets' && (
          <DatasetsView onSelectDatasetInNotebook={handleConfigureDatasetInNotebook} />
        )}
      </main>

      {/* Quiet Footer */}
      <footer className="border-t border-slate-200 bg-white mt-8">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>ProsodyLab · Speech Emotion Recognition Workbench</span>
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={() => setActiveSection('notebook')}
              className="hover:text-slate-900 transition-colors cursor-pointer"
            >
              Open Training Notebook
            </button>
            <button
              type="button"
              onClick={() => triggerIpynbDownload(notebookConfig)}
              className="hover:text-slate-900 transition-colors cursor-pointer"
            >
              Export .ipynb ({notebookConfig.model.toUpperCase()})
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
