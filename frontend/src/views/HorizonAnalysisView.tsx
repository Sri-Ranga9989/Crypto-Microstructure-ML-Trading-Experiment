import React, { useState } from 'react';
import { HorizonData } from '../types';
import { Hourglass, BarChart3 } from 'lucide-react';

interface HorizonAnalysisViewProps {
  data: HorizonData | null;
  loading: boolean;
}

export const HorizonAnalysisView: React.FC<HorizonAnalysisViewProps> = ({ data, loading }) => {
  const [selectedHorizon, setSelectedHorizon] = useState<number | null>(null);

  if (loading || !data) {
    return (
      <div className="flex items-center justify-center h-64 text-slate-400 font-mono text-sm">
        Loading horizon sensitivity matrix...
      </div>
    );
  }

  const costHurdle = data.cost_hurdle_bps || 24.01;
  const stats = data.target_move_statistics || [];
  const aggregates = data.horizon_aggregates || [];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="terminal-card p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-bold font-mono text-white flex items-center gap-2">
            <Hourglass size={18} className="text-cyan-400" />
            <span>PREDICTION HORIZON SENSITIVITY ANALYSIS</span>
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Analyzing whether price movement magnitude ($|\Delta P / P|$) scales sufficiently to overcome the {costHurdle} bps taker hurdle.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs font-mono text-slate-400">Filter Horizon:</span>
          <select
            value={selectedHorizon || ''}
            onChange={(e) => setSelectedHorizon(e.target.value ? Number(e.target.value) : null)}
            className="bg-slate-900 border border-slate-700 rounded px-2.5 py-1 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
          >
            <option value="">All Horizons (7)</option>
            {stats.map((s) => (
              <option key={s.horizon_sec} value={s.horizon_sec}>
                {s.horizon_sec}s
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* SVG Chart 1: Price Movement vs Cost Hurdle */}
      <div className="terminal-card p-5 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2 text-xs font-mono uppercase text-slate-300 font-semibold">
            <BarChart3 size={15} className="text-cyan-400" />
            <span>Median & 95th Percentile Absolute Movement vs. Cost Hurdle</span>
          </div>
          <div className="flex items-center gap-4 text-xs font-mono">
            <div className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-sm bg-cyan-500 inline-block" />
              <span className="text-slate-400">Median Move (bps)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-sm bg-indigo-400 inline-block" />
              <span className="text-slate-400">95th Pct Move (bps)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-rose-500 inline-block" />
              <span className="text-rose-400 font-bold">Cost Hurdle ({costHurdle} bps)</span>
            </div>
          </div>
        </div>

        {/* SVG Chart Visualization */}
        <div className="relative h-64 w-full pt-4 pb-8">
          <svg className="w-full h-full overflow-visible" viewBox="0 0 700 200">
            {/* Grid Lines */}
            <line x1="40" y1="20" x2="680" y2="20" stroke="#1e293b" strokeDasharray="3 3" />
            <text x="30" y="24" fill="#64748b" fontSize="10" fontFamily="JetBrains Mono" textAnchor="end">100</text>

            <line x1="40" y1="70" x2="680" y2="70" stroke="#1e293b" strokeDasharray="3 3" />
            <text x="30" y="74" fill="#64748b" fontSize="10" fontFamily="JetBrains Mono" textAnchor="end">60</text>

            <line x1="40" y1="120" x2="680" y2="120" stroke="#1e293b" strokeDasharray="3 3" />
            <text x="30" y="124" fill="#64748b" fontSize="10" fontFamily="JetBrains Mono" textAnchor="end">30</text>

            <line x1="40" y1="170" x2="680" y2="170" stroke="#1e293b" />
            <text x="30" y="174" fill="#64748b" fontSize="10" fontFamily="JetBrains Mono" textAnchor="end">0</text>

            {/* Red Cost Hurdle Line at 24.01 bps (approx y = 170 - (24.01 * 1.5) = 134) */}
            <line x1="40" y1="134" x2="680" y2="134" stroke="#f43f5e" strokeWidth="1.5" strokeDasharray="4 2" />
            <text x="685" y="137" fill="#f43f5e" fontSize="9" fontFamily="JetBrains Mono" fontWeight="bold">24.01 bps</text>

            {/* Bars for each horizon */}
            {stats.map((stat, i) => {
              const xCenter = 80 + i * 85;
              // Map bps to y coordinate: 0 bps = 170, 100 bps = 20 (height = val * 1.5)
              const medHeight = Math.min(150, stat.median_abs_move_bps * 1.5);
              const p95Height = Math.min(150, stat.p95_move_bps * 1.5);

              return (
                <g key={stat.horizon_sec}>
                  {/* 95th Percentile Bar (Wide background) */}
                  <rect
                    x={xCenter - 18}
                    y={170 - p95Height}
                    width="36"
                    height={p95Height}
                    fill="#6366f1"
                    opacity="0.3"
                    rx="2"
                  />
                  {/* Median Bar (Solid center) */}
                  <rect
                    x={xCenter - 10}
                    y={170 - medHeight}
                    width="20"
                    height={medHeight}
                    fill={stat.median_abs_move_bps >= costHurdle ? '#10b981' : '#38bdf8'}
                    rx="2"
                  />
                  {/* Value Label */}
                  <text
                    x={xCenter}
                    y={170 - medHeight - 5}
                    fill="#f8fafc"
                    fontSize="9"
                    fontFamily="JetBrains Mono"
                    textAnchor="middle"
                    fontWeight="600"
                  >
                    {stat.median_abs_move_bps}
                  </text>
                  {/* X-axis Horizon Label */}
                  <text
                    x={xCenter}
                    y="190"
                    fill="#94a3b8"
                    fontSize="10"
                    fontFamily="JetBrains Mono"
                    textAnchor="middle"
                  >
                    {stat.horizon_sec}s
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* Target Move Distribution Table */}
      <div className="terminal-card overflow-hidden">
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider">
            Horizon Target Movement & Economic Coverage Ratios
          </h3>
          <span className="text-xs text-slate-400 font-mono">
            {stats.length} Horizons Evaluated
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="terminal-table">
            <thead>
              <tr>
                <th>Horizon</th>
                <th>Valid Samples</th>
                <th>Median Move</th>
                <th>90th Pct</th>
                <th>95th Pct</th>
                <th>Cost Hurdle</th>
                <th>Median Coverage</th>
                <th>95th Coverage</th>
                <th>Economic Status</th>
              </tr>
            </thead>
            <tbody>
              {stats.map((s) => (
                <tr key={s.horizon_sec}>
                  <td className="font-mono font-bold text-cyan-400">{s.horizon_sec}s</td>
                  <td className="font-mono">{s.valid_samples}</td>
                  <td className="font-mono">{s.median_abs_move_bps.toFixed(2)} bps</td>
                  <td className="font-mono">{s.p90_move_bps.toFixed(2)} bps</td>
                  <td className="font-mono">{s.p95_move_bps.toFixed(2)} bps</td>
                  <td className="font-mono text-rose-400">{s.cost_hurdle_bps} bps</td>
                  <td className="font-mono">
                    <span className={s.cost_coverage_ratio_median >= 1.0 ? 'text-emerald-400 font-bold' : 'text-slate-400'}>
                      {s.cost_coverage_ratio_median.toFixed(3)}x
                    </span>
                  </td>
                  <td className="font-mono text-indigo-400 font-bold">
                    {s.cost_coverage_ratio_p95.toFixed(3)}x
                  </td>
                  <td>
                    <span className={`badge ${
                      s.median_abs_move_bps >= costHurdle ? 'badge-success' :
                      s.p95_move_bps >= costHurdle ? 'badge-warning' : 'badge-danger'
                    }`}>
                      {s.median_abs_move_bps >= costHurdle ? 'SUFFICIENT' :
                       s.p95_move_bps >= costHurdle ? 'MARGINAL' : 'DEFICIENT'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Horizon Aggregates Table */}
      <div className="terminal-card overflow-hidden">
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider">
            Model Aggregate Performance by Horizon (Experiment 3)
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="terminal-table">
            <thead>
              <tr>
                <th>Horizon</th>
                <th>Mean Accuracy</th>
                <th>Balanced Acc</th>
                <th>Mean Gross EV</th>
                <th>Mean Cost</th>
                <th>Mean Net EV</th>
                <th>Approved Trades</th>
                <th>Net P&L</th>
              </tr>
            </thead>
            <tbody>
              {aggregates.map((a) => (
                <tr key={a.horizon_sec}>
                  <td className="font-mono font-bold text-cyan-400">{a.horizon_sec}s</td>
                  <td className="font-mono">{(a.accuracy * 100).toFixed(1)}%</td>
                  <td className="font-mono">{(a.balanced_accuracy * 100).toFixed(1)}%</td>
                  <td className="font-mono text-slate-300">{a.mean_gross_ev_bps.toFixed(2)} bps</td>
                  <td className="font-mono text-rose-400">{a.mean_cost_bps.toFixed(2)} bps</td>
                  <td className="font-mono font-bold text-rose-400">{a.mean_net_ev_bps.toFixed(2)} bps</td>
                  <td className="font-mono">{a.approved_trades}</td>
                  <td className="font-mono font-bold">₹{a.total_net_pnl.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
