import React, { useMemo, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { DATASET_SPECS, decodeDatasetFilename } from '../data/serKnowledge';
import { EMOTION_LABELS, type DatasetId } from '../types';

interface DatasetsViewProps {
  onSelectDatasetInNotebook: (dataset: DatasetId) => void;
}

const SAMPLE_FILENAMES = [
  { label: 'RAVDESS Angry', value: '03-01-05-02-01-02-12.wav' },
  { label: 'RAVDESS Fearful', value: '03-01-06-01-02-01-07.wav' },
  { label: 'TESS Happy', value: 'YAF_back_happy.wav' },
  { label: 'TESS Sad', value: 'OAF_youth_sad.wav' },
  { label: 'EMO-DB Angry (W)', value: '03a01Wa.wav' },
  { label: 'EMO-DB Neutral (N)', value: '11b03Nc.wav' },
];

export const DatasetsView: React.FC<DatasetsViewProps> = ({ onSelectDatasetInNotebook }) => {
  const [filenameInput, setFilenameInput] = useState<string>('03-01-05-02-01-02-12.wav');
  const decoded = useMemo(() => decodeDatasetFilename(filenameInput), [filenameInput]);

  return (
    <div className="space-y-6">
      {/* Suggested Datasets Specification Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {DATASET_SPECS.map((ds) => (
          <article
            key={ds.id}
            className="bg-white border border-slate-200 rounded-md p-5 flex flex-col justify-between gap-5"
          >
            <div className="space-y-4">
              <div>
                <div className="text-xs text-slate-500 flex items-center gap-2">
                  <span>{ds.language}</span>
                  <span aria-hidden="true">·</span>
                  <span>{ds.avgDuration} avg</span>
                </div>
                <h2 className="text-lg font-semibold text-slate-900 mt-0.5">{ds.name}</h2>
                <p className="text-xs text-slate-500 mt-0.5">{ds.fullName}</p>
              </div>

              <div className="grid grid-cols-2 gap-3 pt-3 border-t border-slate-100 text-xs">
                <div>
                  <div className="text-slate-500">5-Class Subset</div>
                  <div className="font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {ds.fiveClassFiles.toLocaleString()} / {ds.totalFiles.toLocaleString()} clips
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Audio Format</div>
                  <div className="font-mono text-slate-900 mt-0.5">{ds.sampleRate}</div>
                </div>
                <div className="col-span-2">
                  <div className="text-slate-500">Speakers</div>
                  <div className="text-slate-800 mt-0.5">{ds.speakers}</div>
                </div>
                <div className="col-span-2">
                  <div className="text-slate-500">Filename Schema</div>
                  <div className="font-mono text-[11px] text-slate-800 bg-[#F8FAFC] border border-slate-200 rounded-xs px-2 py-1 mt-1">
                    {ds.filenamePattern}
                  </div>
                </div>
              </div>

              {/* 5-class sample distribution */}
              <div className="pt-3 border-t border-slate-100 space-y-2">
                <div className="text-xs font-semibold text-slate-700">
                  Target Class Distribution
                </div>
                <div className="grid grid-cols-5 gap-1.5 text-center">
                  {EMOTION_LABELS.map((emo) => (
                    <div
                      key={emo}
                      className="bg-[#F8FAFC] border border-slate-200 rounded-xs py-1.5 px-1"
                    >
                      <div className="text-[10px] text-slate-500 truncate">{emo}</div>
                      <div className="text-xs font-mono font-semibold tabular-nums text-slate-900">
                        {ds.classCounts[emo]}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <p className="text-xs text-slate-600 leading-relaxed">{ds.notes}</p>
            </div>

            <button
              type="button"
              onClick={() => onSelectDatasetInNotebook(ds.id)}
              className="w-full inline-flex items-center justify-center gap-2 py-2 px-3 text-xs font-semibold text-slate-900 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer"
            >
              Configure {ds.name} in Notebook
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </article>
        ))}
      </div>

      {/* Interactive Dataset Filename Code Decoder */}
      <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Interactive Dataset Filename Parser
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Test how the Jupyter Notebook ingestion cell parses RAVDESS, TESS, and EMO-DB
              filenames into the 5 target emotion classes.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onSelectDatasetInNotebook('combined')}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-[#2563EB] hover:bg-[#1D4ED8] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Train on Combined Corpus
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <div className="lg:col-span-5 space-y-3">
            <label htmlFor="filename-decoder-input" className="block text-xs font-medium text-slate-700">
              Audio Filename
            </label>
            <input
              id="filename-decoder-input"
              type="text"
              value={filenameInput}
              onChange={(e) => setFilenameInput(e.target.value)}
              placeholder="e.g. 03-01-05-02-01-02-12.wav"
              className="w-full px-3 py-2 text-sm font-mono text-slate-900 bg-[#F8FAFC] border border-slate-300 rounded-md focus:outline-none focus:border-[#2563EB]"
            />
            <div className="space-y-1.5">
              <div className="text-xs text-slate-500">Quick Examples</div>
              <div className="flex flex-wrap gap-1.5">
                {SAMPLE_FILENAMES.map((ex) => (
                  <button
                    key={ex.value}
                    type="button"
                    onClick={() => setFilenameInput(ex.value)}
                    className={`px-2.5 py-1 text-xs rounded-xs border transition-colors cursor-pointer ${
                      filenameInput === ex.value
                        ? 'bg-slate-900 text-white border-slate-900'
                        : 'bg-[#F8FAFC] text-slate-700 border-slate-200 hover:bg-slate-100'
                    }`}
                  >
                    {ex.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="lg:col-span-7 bg-[#F8FAFC] border border-slate-200 rounded-md p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-slate-200">
              <div className="text-xs text-slate-600">
                Detected Schema:{' '}
                <span className="font-semibold text-slate-900">{decoded.dataset}</span>
              </div>
              <div className="text-xs font-mono">
                Mapped Label:{' '}
                <span
                  className={
                    decoded.valid ? 'font-semibold text-[#2563EB]' : 'font-semibold text-rose-600'
                  }
                >
                  {decoded.mappedEmotion}
                </span>
              </div>
            </div>

            {decoded.valid ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                {decoded.fields.map((field) => (
                  <div key={field.label} className="bg-white border border-slate-200 rounded-xs p-2.5">
                    <div className="text-[11px] text-slate-500">{field.label}</div>
                    <div className="font-mono text-slate-900 font-medium mt-0.5">{field.value}</div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-600">{decoded.note}</p>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
