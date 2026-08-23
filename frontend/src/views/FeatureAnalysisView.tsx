import React from 'react';
import { FeatureData } from '../types';
import { Sliders, BarChart2, ListTree } from 'lucide-react';

interface FeatureAnalysisViewProps {
  data: FeatureData | null;
  loading: boolean;
}

export const FeatureAnalysisView: React.FC<FeatureAnalysisViewProps> = ({ data, loading }) => {
  if (loading || !data) {
    return (
      <div className="flex items-center justify-center h-64 text-slate-400 font-mono text-sm">
        Loading microstructure feature telemetry...
      </div>
    );
  }

  const groupAggs = data.feature_group_aggregates || [];
  const importances = data.feature_importances || [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="terminal-card p-4">
        <h2 className="text-base font-bold font-mono text-white flex items-center gap-2">
          <Sliders size={18} className="text-cyan-400" />
          <span>MICROSTRUCTURE FEATURE GROUP & IMPORTANCE ANALYSIS</span>
        </h2>
        <p className="text-xs text-slate-400 mt-1">
          Isolating where predictive information resides: Order-Book Imbalance vs. Aggressor Trade Flow vs. Spread vs. Volatility/Price Dynamics.
        </p>
      </div>

      {/* Two Column: Feature Group Performance & Feature Importances */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Feature Groups Table */}
        <div className="terminal-card overflow-hidden">
          <div className="p-4 border-b border-slate-800 flex items-center justify-between">
            <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider flex items-center gap-2">
              <ListTree size={15} className="text-cyan-400" />
              <span>Feature Group Aggregates</span>
            </h3>
            <span className="text-xs text-slate-400 font-mono">5 Groups</span>
          </div>
          <div className="overflow-x-auto">
            <table className="terminal-table">
              <thead>
                <tr>
                  <th>Feature Group</th>
                  <th>Mean Acc</th>
                  <th>Mean Gross EV</th>
                  <th>Mean Net EV</th>
                  <th>Trades</th>
                </tr>
              </thead>
              <tbody>
                {groupAggs.map((g, idx) => (
                  <tr key={idx}>
                    <td className="font-mono font-bold text-slate-200">
                      {g.feature_group.replace('GROUP_', '')}
                    </td>
                    <td className="font-mono">{(g.accuracy * 100).toFixed(1)}%</td>
                    <td className="font-mono text-slate-300">{g.mean_gross_ev_bps.toFixed(2)} bps</td>
                    <td className="font-mono font-bold text-rose-400">{g.mean_net_ev_bps.toFixed(2)} bps</td>
                    <td className="font-mono text-amber-400">{g.approved_trades}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Feature Importance Rankings */}
        <div className="terminal-card p-4 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2">
            <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider flex items-center gap-2">
              <BarChart2 size={15} className="text-indigo-400" />
              <span>CatBoost Primary Feature Importance</span>
            </h3>
            <span className="text-xs text-slate-400 font-mono">Relative Weight %</span>
          </div>
          <div className="space-y-3">
            {importances.map((item) => (
              <div key={item.rank} className="space-y-1">
                <div className="flex justify-between text-xs font-mono">
                  <span className="text-slate-300">
                    <span className="text-slate-500 mr-2">#{item.rank}</span>
                    {item.feature}
                  </span>
                  <span className="text-indigo-300 font-bold">{item.importance.toFixed(2)}%</span>
                </div>
                <div className="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden">
                  <div
                    className="bg-indigo-500 h-1.5 rounded-full"
                    style={{ width: `${Math.min(100, item.importance * 4)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Feature Definitions & Mathematical Formulations */}
      <div className="terminal-card p-5 space-y-4">
        <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider border-b border-slate-800 pb-2">
          Mathematical Formulations & Group Definitions
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs font-mono">
          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <div className="text-cyan-400 font-bold">GROUP A: Order Book</div>
            <div className="text-slate-400">`OBI_1`, `OBI_5`, `OBI_10`</div>
            <div className="text-slate-500 mt-2 text-[11px]">
              Cumulative Bid/Ask volume imbalances across 1, 5, and 10 depth levels.
            </div>
          </div>
          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <div className="text-indigo-400 font-bold">GROUP B: Trade Flow</div>
            <div className="text-slate-400">`trade_buy_volume`, `trade_imbalance`, `volume`</div>
            <div className="text-slate-500 mt-2 text-[11px]">
              Aggressor trade volume flow and directional buyer/seller trade imbalance.
            </div>
          </div>
          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <div className="text-emerald-400 font-bold">GROUP C: Spread/Liquidity</div>
            <div className="text-slate-400">`spread`, `spread_pct`</div>
            <div className="text-slate-500 mt-2 text-[11px]">
              Top-of-book absolute and percentage bid-ask spread crossing friction.
            </div>
          </div>
          <div className="p-3 bg-slate-900/60 rounded border border-slate-800/80 space-y-1">
            <div className="text-amber-400 font-bold">GROUP D: Volatility/Price</div>
            <div className="text-slate-400">`return_1s/5s/10s/30s`, `rolling_volatility`</div>
            <div className="text-slate-500 mt-2 text-[11px]">
              Multi-horizon lagged mid-price returns and 60-bar rolling volatility.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
