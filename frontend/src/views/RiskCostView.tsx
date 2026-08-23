import React from 'react';
import { RiskData } from '../types';
import { ShieldAlert, Scale, ZapOff } from 'lucide-react';

interface RiskCostViewProps {
  data: RiskData | null;
  loading: boolean;
}

export const RiskCostView: React.FC<RiskCostViewProps> = ({ data, loading }) => {
  if (loading || !data) {
    return (
      <div className="flex items-center justify-center h-64 text-slate-400 font-mono text-sm">
        Loading transaction cost barrier analysis...
      </div>
    );
  }

  const costScenarios = data.cost_sensitivity_scenarios || [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="terminal-card p-4">
        <h2 className="text-base font-bold font-mono text-white flex items-center gap-2">
          <ShieldAlert size={18} className="text-rose-400" />
          <span>TRANSACTION FRICTION & EXPECTED VALUE BARRIER ANALYSIS</span>
        </h2>
        <p className="text-xs text-slate-400 mt-1">
          Visualizing the mathematical friction hurdle that separates raw statistical prediction from economic execution profitability.
        </p>
      </div>

      {/* Primary Visual Barrier Breakdown */}
      <div className="terminal-card p-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <span className="text-xs font-mono font-semibold uppercase text-slate-400">
              10-Second Horizon Taker Edge vs. Friction Waterfall
            </span>
            <div className="text-sm font-bold font-mono text-white mt-0.5">
              Net Expected Value = Gross Alpha (+2.76 bps) - Friction (24.01 bps) = -21.25 bps
            </div>
          </div>
          <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded bg-rose-500/10 border border-rose-500/30 text-rose-400 font-mono text-xs font-bold">
            <ZapOff size={15} />
            <span>NO TRADE APPROVED</span>
          </div>
        </div>

        {/* Waterfall Comparison Bars */}
        <div className="space-y-4 font-mono text-xs">
          {/* Gross Edge */}
          <div className="space-y-1">
            <div className="flex justify-between">
              <span className="text-emerald-400 font-semibold">1. Statistical Model Gross Edge (P(UP)=78%)</span>
              <span className="text-emerald-400 font-bold">+{data.typical_10s_gross_edge_bps} bps</span>
            </div>
            <div className="w-full bg-slate-900 rounded h-2 overflow-hidden">
              <div className="bg-emerald-500 h-2 rounded" style={{ width: '11.5%' }} />
            </div>
          </div>

          {/* Exchange Taker Fee */}
          <div className="space-y-1">
            <div className="flex justify-between">
              <span className="text-rose-400">2. Round-Trip Exchange Taker Fee (2 x 10 bps)</span>
              <span className="text-rose-400 font-bold">-{data.round_trip_fee_bps.toFixed(2)} bps</span>
            </div>
            <div className="w-full bg-slate-900 rounded h-2 overflow-hidden">
              <div className="bg-rose-500 h-2 rounded" style={{ width: '83.3%' }} />
            </div>
          </div>

          {/* Adverse Slippage */}
          <div className="space-y-1">
            <div className="flex justify-between">
              <span className="text-rose-400">3. Round-Trip Fixed Slippage (2 x 2 bps)</span>
              <span className="text-rose-400 font-bold">-{data.round_trip_slippage_bps.toFixed(2)} bps</span>
            </div>
            <div className="w-full bg-slate-900 rounded h-2 overflow-hidden">
              <div className="bg-rose-500 h-2 rounded" style={{ width: '16.6%' }} />
            </div>
          </div>

          {/* Top of Book Spread */}
          <div className="space-y-1">
            <div className="flex justify-between">
              <span className="text-rose-400">4. Top-of-Book Bid-Ask Spread Crossing</span>
              <span className="text-rose-400 font-bold">-{data.spread_crossing_bps.toFixed(2)} bps</span>
            </div>
            <div className="w-full bg-slate-900 rounded h-2 overflow-hidden">
              <div className="bg-rose-500 h-2 rounded" style={{ width: '2.0%' }} />
            </div>
          </div>

          {/* Net EV Result */}
          <div className="pt-2 border-t border-slate-800 space-y-1">
            <div className="flex justify-between font-bold">
              <span className="text-rose-300">5. Final Net Expected Value (Decision Gate Input)</span>
              <span className="text-rose-400 text-sm">{data.typical_10s_net_ev_bps.toFixed(2)} bps</span>
            </div>
            <p className="text-[11px] text-slate-400 font-sans mt-1">
              Required Threshold for Approval: <strong className="text-cyan-400 font-mono">+{data.min_net_ev_threshold_bps.toFixed(2)} bps</strong>. Since Net EV is negative, the strategy correctly rejects execution.
            </p>
          </div>
        </div>
      </div>

      {/* Cost Sensitivity Matrix */}
      <div className="terminal-card overflow-hidden">
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider flex items-center gap-2">
            <Scale size={15} className="text-cyan-400" />
            <span>Controlled Cost Sensitivity Scenarios</span>
          </h3>
          <span className="text-xs text-slate-400 font-mono">3 Tiers Evaluated</span>
        </div>
        <div className="overflow-x-auto">
          <table className="terminal-table">
            <thead>
              <tr>
                <th>Cost Scenario</th>
                <th>Horizon</th>
                <th>Taker Fee</th>
                <th>Slippage</th>
                <th>Total Friction Hurdle</th>
                <th>Mean Gross EV</th>
                <th>Mean Net EV</th>
                <th>Approved Trades</th>
              </tr>
            </thead>
            <tbody>
              {costScenarios.map((cs, idx) => (
                <tr key={idx}>
                  <td className="font-mono font-bold text-slate-200">{cs.cost_tier}</td>
                  <td className="font-mono text-cyan-400">{cs.horizon_sec}s</td>
                  <td className="font-mono">{cs.taker_fee_bps.toFixed(1)} bps</td>
                  <td className="font-mono">{cs.slippage_bps.toFixed(1)} bps</td>
                  <td className="font-mono text-rose-400 font-semibold">{cs.total_cost_hurdle_bps.toFixed(2)} bps</td>
                  <td className="font-mono text-slate-300">{cs.mean_gross_ev_bps.toFixed(2)} bps</td>
                  <td className="font-mono font-bold text-rose-400">{cs.mean_net_ev_bps.toFixed(2)} bps</td>
                  <td className="font-mono font-bold text-amber-400">{cs.approved_trades}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
