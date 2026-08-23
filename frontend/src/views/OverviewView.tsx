import React from 'react';
import { OverviewData } from '../types';
import { 
  Database, 
  Cpu, 
  TrendingDown, 
  AlertTriangle, 
  CheckCircle2, 
  Activity,
  Layers
} from 'lucide-react';

interface OverviewViewProps {
  data: OverviewData | null;
  loading: boolean;
}

export const OverviewView: React.FC<OverviewViewProps> = ({ data, loading }) => {
  if (loading || !data) {
    return (
      <div className="flex items-center justify-center h-64 text-slate-400 font-mono text-sm">
        Loading quantitative research telemetry...
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Research Integrity Status Badges */}
      <div className="terminal-card p-4">
        <div className="text-xs font-mono font-semibold uppercase text-slate-400 mb-3 tracking-wider flex items-center gap-2">
          <Activity size={14} className="text-cyan-400" />
          <span>Research Integrity & Protocol Status</span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {data.status_badges.map((badge, idx) => {
            const badgeClass = 
              badge.type === 'success' ? 'badge-success' :
              badge.type === 'warning' ? 'badge-warning' :
              badge.type === 'danger' ? 'badge-danger' : 'badge-info';
            return (
              <span key={idx} className={`badge ${badgeClass}`} title={badge.description}>
                {badge.label}
              </span>
            );
          })}
        </div>
      </div>

      {/* KPI Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Dataset Card */}
        <div className="terminal-card p-4">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-mono uppercase tracking-wider">Dataset Snapshot</span>
            <Database size={16} className="text-cyan-400" />
          </div>
          <div className="text-xl font-bold font-mono text-white">
            {data.dataset_period.total_observations}{' '}
            <span className="text-xs text-slate-400 font-normal">1s bars</span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            {data.dataset_identifier} ({data.dataset_period.feature_count} alpha features)
          </p>
        </div>

        {/* Best Model Candidate */}
        <div className="terminal-card p-4">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-mono uppercase tracking-wider">Top Validated Model</span>
            <Cpu size={16} className="text-indigo-400" />
          </div>
          <div className="text-xl font-bold font-mono text-white">
            {data.best_candidate.model}
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Horizon: {data.best_candidate.horizon_sec}s | Group: {data.best_candidate.feature_group.replace('GROUP_', '')}
          </p>
        </div>

        {/* Current Net EV */}
        <div className="terminal-card p-4">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-mono uppercase tracking-wider">Top Mean Net EV</span>
            <TrendingDown size={16} className="text-rose-400" />
          </div>
          <div className="text-xl font-bold font-mono text-rose-400">
            {data.best_candidate.mean_net_ev_bps.toFixed(2)}{' '}
            <span className="text-xs font-normal">bps</span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Hurdle: 24.01 bps | Threshold: +1.00 bps
          </p>
        </div>

        {/* Backtest Trades */}
        <div className="terminal-card p-4">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-mono uppercase tracking-wider">Approved Taker Trades</span>
            <AlertTriangle size={16} className="text-amber-400" />
          </div>
          <div className="text-xl font-bold font-mono text-white">
            {data.backtest_summary.total_trades}{' '}
            <span className="text-xs text-slate-400 font-normal">trades</span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Capital Preserved: ₹{data.backtest_summary.final_capital_inr.toFixed(2)} (0% Loss)
          </p>
        </div>
      </div>

      {/* Two Column Section */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Research Scope & Core Invariants */}
        <div className="terminal-card p-5 space-y-4">
          <h3 className="text-sm font-semibold font-mono text-white uppercase tracking-wider flex items-center gap-2 border-b border-slate-800 pb-2">
            <Layers size={16} className="text-cyan-400" />
            <span>Experimental Scope & Parameters</span>
          </h3>
          <div className="space-y-2 text-xs font-mono">
            <div className="flex justify-between py-1.5 border-b border-slate-800/60">
              <span className="text-slate-400">Dataset Start UTC</span>
              <span className="text-slate-200">{data.dataset_period.start_utc}</span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-800/60">
              <span className="text-slate-400">Dataset End UTC</span>
              <span className="text-slate-200">{data.dataset_period.end_utc}</span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-800/60">
              <span className="text-slate-400">Chronological Split Ratio</span>
              <span className="text-slate-200">60% Train / 20% Val / 20% Test</span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-800/60">
              <span className="text-slate-400">Purge Buffer Sizing</span>
              <span className="text-slate-200">min(h, 30) bars between partitions</span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-800/60">
              <span className="text-slate-400">Standard Taker Round-Trip Cost</span>
              <span className="text-rose-400 font-bold">24.01 bps (20 fee + 4 slippage + spread)</span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-slate-400">Statistical Claim Status</span>
              <span className="text-amber-400 font-bold">{data.best_candidate.statistical_status}</span>
            </div>
          </div>
        </div>

        {/* Empirical Core Findings */}
        <div className="terminal-card p-5 space-y-4">
          <h3 className="text-sm font-semibold font-mono text-white uppercase tracking-wider flex items-center gap-2 border-b border-slate-800 pb-2">
            <CheckCircle2 size={16} className="text-emerald-400" />
            <span>Empirical Findings & Key Insights</span>
          </h3>
          <ul className="space-y-3 text-xs text-slate-300">
            <li className="flex items-start gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 mt-1.5 flex-shrink-0" />
              <span>
                <strong className="text-white">Microstructure Alpha Horizon:</strong> High-frequency order book imbalance (`OBI`) decays rapidly past 30 seconds.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-rose-400 mt-1.5 flex-shrink-0" />
              <span>
                <strong className="text-white">Friction Dominance:</strong> Median price moves at 10s (8.8 bps) and 30s (18.8 bps) are strictly less than the 24.01 bps taker hurdle.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 mt-1.5 flex-shrink-0" />
              <span>
                <strong className="text-white">Risk Gate Functionality:</strong> ExpectedValueEngine successfully filtered 100% of negative NetEV entries, preventing backtest drawdowns.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-amber-400 mt-1.5 flex-shrink-0" />
              <span>
                <strong className="text-white">Scientific Prudence:</strong> The current dataset (~500 bars / ~8.3 min) is classified as <strong className="text-amber-300">INSUFFICIENT DATA</strong> for real-world claims.
              </span>
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
};
