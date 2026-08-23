import React from 'react';
import { ModelComparisonData } from '../types';
import { Layers } from 'lucide-react';

interface ModelComparisonViewProps {
  data: ModelComparisonData | null;
  loading: boolean;
}

export const ModelComparisonView: React.FC<ModelComparisonViewProps> = ({ data, loading }) => {
  if (loading || !data) {
    return (
      <div className="flex items-center justify-center h-64 text-slate-400 font-mono text-sm">
        Loading model comparison metrics...
      </div>
    );
  }

  const exp1Strats = data.experiment_1_benchmark_strategies || [];
  const exp3Models = data.experiment_3_model_summary || [];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="terminal-card p-4">
        <h2 className="text-base font-bold font-mono text-white flex items-center gap-2">
          <Layers size={18} className="text-cyan-400" />
          <span>CONTROLLED STRATEGY & MODEL COMPARISON</span>
        </h2>
        <p className="text-xs text-slate-400 mt-1">
          Evaluating 6 baseline benchmark strategies (Experiment 1) and full ML model ensembles (Experiment 3) under identical chronological test partitions.
        </p>
      </div>

      {/* Experiment 1 Benchmark Comparison */}
      <div className="terminal-card overflow-hidden">
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <div>
            <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider">
              Experiment 1: 6 Benchmark Strategies (10s Horizon)
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Identical 61 out-of-sample decision timestamps | 24.01 bps Taker Friction
            </p>
          </div>
          <span className="badge badge-info">Sealed Test Benchmark</span>
        </div>
        <div className="overflow-x-auto">
          <table className="terminal-table">
            <thead>
              <tr>
                <th>Strategy Name</th>
                <th>Total Preds</th>
                <th>P(UP)</th>
                <th>P(FLAT)</th>
                <th>P(DOWN)</th>
                <th>Executed Trades</th>
                <th>Net P&L</th>
                <th>Return %</th>
                <th>Final Equity</th>
              </tr>
            </thead>
            <tbody>
              {exp1Strats.map((s, idx) => (
                <tr key={idx}>
                  <td className="font-mono font-bold text-slate-200">{s.strategy_name}</td>
                  <td className="font-mono">{s.total_predictions}</td>
                  <td className="font-mono text-emerald-400 font-semibold">{s.up_predictions}</td>
                  <td className="font-mono text-slate-400">{s.flat_predictions}</td>
                  <td className="font-mono text-rose-400 font-semibold">{s.down_predictions}</td>
                  <td className="font-mono font-bold text-amber-400">{s.trades_executed}</td>
                  <td className="font-mono">₹{s.net_pnl.toFixed(2)}</td>
                  <td className="font-mono">{s.return_pct.toFixed(2)}%</td>
                  <td className="font-mono text-cyan-400 font-bold">₹{s.final_equity.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Experiment 3 ML Model Architecture Summary */}
      <div className="terminal-card overflow-hidden">
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <div>
            <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider">
              Experiment 3: Machine Learning Model Ensembles (70 Configurations)
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Aggregated across all 7 Horizons and 5 Feature Groups
            </p>
          </div>
          <span className="badge badge-success">Multi-Horizon Ensembles</span>
        </div>
        <div className="overflow-x-auto">
          <table className="terminal-table">
            <thead>
              <tr>
                <th>Model Architecture</th>
                <th>Mean Accuracy</th>
                <th>Mean Balanced Acc</th>
                <th>Mean P(UP)</th>
                <th>Mean P(DOWN)</th>
                <th>Mean Gross EV</th>
                <th>Mean Net EV</th>
                <th>Total Approved Trades</th>
                <th>Total Net P&L</th>
              </tr>
            </thead>
            <tbody>
              {exp3Models.map((m, idx) => (
                <tr key={idx}>
                  <td className="font-mono font-bold text-indigo-300">{m.model}</td>
                  <td className="font-mono">{(m.accuracy * 100).toFixed(1)}%</td>
                  <td className="font-mono">{(m.balanced_accuracy * 100).toFixed(1)}%</td>
                  <td className="font-mono">{(m.mean_p_up * 100).toFixed(1)}%</td>
                  <td className="font-mono">{(m.mean_p_down * 100).toFixed(1)}%</td>
                  <td className="font-mono text-slate-300">{m.mean_gross_ev_bps.toFixed(2)} bps</td>
                  <td className="font-mono font-bold text-rose-400">{m.mean_net_ev_bps.toFixed(2)} bps</td>
                  <td className="font-mono font-bold text-amber-400">{m.approved_trades}</td>
                  <td className="font-mono font-bold text-slate-200">₹{m.total_net_pnl.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
