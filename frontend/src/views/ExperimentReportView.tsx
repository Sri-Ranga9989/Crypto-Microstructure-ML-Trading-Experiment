import React from 'react';
import { ExperimentReportData } from '../types';
import { FileText, Download, ShieldCheck } from 'lucide-react';

interface ExperimentReportViewProps {
  data: ExperimentReportData | null;
  loading: boolean;
}

export const ExperimentReportView: React.FC<ExperimentReportViewProps> = ({ data, loading }) => {
  if (loading || !data) {
    return (
      <div className="flex items-center justify-center h-64 text-slate-400 font-mono text-sm">
        Loading Experiment 3 research report...
      </div>
    );
  }

  const handleDownload = () => {
    const blob = new Blob([data.report_markdown], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'experiment_3_report.md';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="terminal-card p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-bold font-mono text-white flex items-center gap-2">
            <FileText size={18} className="text-cyan-400" />
            <span>EXPERIMENT 3 SCIENTIFIC RESEARCH REPORT</span>
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Automated reproduction document: 70 Model/Horizon Configurations & Taker Friction Barrier Analysis
          </p>
        </div>
        <button
          onClick={handleDownload}
          className="inline-flex items-center gap-2 px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-mono transition-colors"
        >
          <Download size={14} />
          <span>Export Markdown</span>
        </button>
      </div>

      {/* Structured Executive Summary Questions & Answers */}
      <div className="terminal-card p-6 space-y-4">
        <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider border-b border-slate-800 pb-2 flex items-center gap-2">
          <ShieldCheck size={16} className="text-emerald-400" />
          <span>Core Research Answers (Experiment 3 Engine)</span>
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <span className="text-cyan-400 font-mono font-bold">1. Largest Movement Horizon:</span>
            <p className="text-slate-300">
              <strong className="text-white">300 seconds (5 min)</strong> exhibited median move of <strong>51.22 bps</strong> (2.13x cost hurdle) and 95th pct move of <strong>105.38 bps</strong>.
            </p>
          </div>

          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <span className="text-cyan-400 font-mono font-bold">2. Best Predictive Accuracy:</span>
            <p className="text-slate-300">
              <strong className="text-white">180s to 300s</strong> showed highest nominal accuracy (up to 100%), while <strong>20s to 30s</strong> gave the most balanced multi-class spread before alpha decay.
            </p>
          </div>

          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <span className="text-cyan-400 font-mono font-bold">3. Most Useful Feature Group:</span>
            <p className="text-slate-300">
              <strong className="text-white">Group D (Volatility & Price Dynamics)</strong> and <strong>Group E (Combined)</strong> provided highest informational content. Order-book imbalances decay past 30s.
            </p>
          </div>

          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <span className="text-cyan-400 font-mono font-bold">4. Best Model Architecture:</span>
            <p className="text-slate-300">
              <strong className="text-white">CatBoost</strong> demonstrated superior probability regularization and Brier calibration compared to unconstrained Logistic Regression.
            </p>
          </div>

          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <span className="text-cyan-400 font-mono font-bold">5. Did Strategy Overcome Friction?</span>
            <p className="text-slate-300">
              <strong className="text-rose-400 font-bold">NO</strong>. Under standard 24.01 bps taker friction, short-term statistical alpha is mathematically insufficient to cover costs.
            </p>
          </div>

          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <span className="text-cyan-400 font-mono font-bold">6. Scientific Data Warning:</span>
            <p className="text-slate-300">
              <strong className="text-amber-400 font-bold">INSUFFICIENT DATA</strong>. Sample size (~500 bars / ~8.3 min) is too small to claim long-term regime profitability.
            </p>
          </div>
        </div>
      </div>

      {/* Raw Markdown Rendered Pre Block */}
      <div className="terminal-card p-6 space-y-4">
        <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider border-b border-slate-800 pb-2">
          Full Markdown Report Artifact (results/experiment_3_report.md)
        </h3>
        <div className="bg-slate-950 p-4 rounded border border-slate-800 overflow-x-auto max-h-[500px] overflow-y-auto font-mono text-xs text-slate-300 leading-relaxed whitespace-pre-wrap">
          {data.report_markdown}
        </div>
      </div>
    </div>
  );
};
