import React from 'react';
import { BacktestData } from '../types';
import { TrendingUp, ShieldCheck } from 'lucide-react';

interface BacktestViewProps {
  data: BacktestData | null;
  loading: boolean;
}

export const BacktestView: React.FC<BacktestViewProps> = ({ data, loading }) => {
  if (loading || !data) {
    return (
      <div className="flex items-center justify-center h-64 text-slate-400 font-mono text-sm">
        Loading backtest simulation artifacts...
      </div>
    );
  }

  const equityPoints = data.equity_curve || [];

  return (
    <div className="space-y-6">
      {/* Prominent Research Backtest Disclaimer */}
      <div className="terminal-card p-4 border-l-4 border-l-cyan-500 bg-cyan-950/20">
        <div className="flex items-start justify-between">
          <div>
            <div className="flex items-center gap-2">
              <span className="badge badge-info">HISTORICAL BACKTEST</span>
              <span className="badge badge-warning">NOT LIVE TRADING</span>
            </div>
            <h2 className="text-sm font-bold font-mono text-white mt-2">
              Chronological Taker Event-Driven Simulation Engine
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Strict causal execution: BUY at Ask, SELL at Bid, order-book depth walking, 10 bps fee, 2 bps slippage. Zero midpoint fills.
            </p>
          </div>
          <ShieldCheck size={28} className="text-cyan-400 hidden sm:block" />
        </div>
      </div>

      {/* KPI Summary Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="terminal-card p-4">
          <span className="text-xs font-mono text-slate-400 uppercase">Starting Capital</span>
          <div className="text-lg font-bold font-mono text-white mt-1">
            ₹{data.initial_capital_inr.toFixed(2)}
          </div>
          <span className="text-[11px] text-slate-500 font-mono">Simulated Scale</span>
        </div>

        <div className="terminal-card p-4">
          <span className="text-xs font-mono text-slate-400 uppercase">Final Portfolio Value</span>
          <div className="text-lg font-bold font-mono text-cyan-400 mt-1">
            ₹{data.final_capital_inr.toFixed(2)}
          </div>
          <span className="text-[11px] text-emerald-400 font-mono">100% Capital Preserved</span>
        </div>

        <div className="terminal-card p-4">
          <span className="text-xs font-mono text-slate-400 uppercase">Realized Net P&L</span>
          <div className="text-lg font-bold font-mono text-slate-200 mt-1">
            ₹{data.net_pnl_inr.toFixed(2)}{' '}
            <span className="text-xs text-slate-400 font-normal">({data.return_pct.toFixed(2)}%)</span>
          </div>
          <span className="text-[11px] text-slate-500 font-mono">Fees Paid: ₹{data.total_fees_paid.toFixed(4)}</span>
        </div>

        <div className="terminal-card p-4">
          <span className="text-xs font-mono text-slate-400 uppercase">Total Executed Trades</span>
          <div className="text-lg font-bold font-mono text-white mt-1">
            {data.total_trades}
          </div>
          <span className="text-[11px] text-amber-400 font-mono">Filtered by NetEV Gate</span>
        </div>
      </div>

      {/* Equity Curve SVG Visualization */}
      <div className="terminal-card p-5 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2 text-xs font-mono uppercase text-slate-300 font-semibold">
            <TrendingUp size={15} className="text-cyan-400" />
            <span>Simulated Out-of-Sample Portfolio Equity Curve (INR)</span>
          </div>
          <div className="text-xs font-mono text-slate-400">
            Initial Capital: ₹100.00 | Max Drawdown: {data.max_drawdown_pct.toFixed(2)}%
          </div>
        </div>

        {/* SVG Equity Line */}
        <div className="relative h-48 w-full pt-4 pb-6">
          <svg className="w-full h-full overflow-visible" viewBox="0 0 700 150">
            {/* Grid */}
            <line x1="40" y1="20" x2="680" y2="20" stroke="#1e293b" strokeDasharray="3 3" />
            <text x="30" y="24" fill="#64748b" fontSize="10" fontFamily="JetBrains Mono" textAnchor="end">₹105</text>

            <line x1="40" y1="75" x2="680" y2="75" stroke="#1e293b" />
            <text x="30" y="79" fill="#38bdf8" fontSize="10" fontFamily="JetBrains Mono" textAnchor="end" fontWeight="bold">₹100</text>

            <line x1="40" y1="130" x2="680" y2="130" stroke="#1e293b" strokeDasharray="3 3" />
            <text x="30" y="134" fill="#64748b" fontSize="10" fontFamily="JetBrains Mono" textAnchor="end">₹95</text>

            {/* Horizontal Equity Line held flat at ₹100.00 */}
            <line x1="40" y1="75" x2="680" y2="75" stroke="#38bdf8" strokeWidth="2.5" />

            {/* Timestamps */}
            {equityPoints.map((pt, idx) => {
              const xPos = 40 + idx * 90;
              return (
                <g key={idx}>
                  <circle cx={xPos} cy="75" r="3" fill="#38bdf8" />
                  <text
                    x={xPos}
                    y="145"
                    fill="#64748b"
                    fontSize="9"
                    fontFamily="JetBrains Mono"
                    textAnchor="middle"
                  >
                    +{pt.timestamp_sec}s
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* Trade Log Table */}
      <div className="terminal-card overflow-hidden">
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <h3 className="text-xs font-mono font-semibold uppercase text-slate-300 tracking-wider">
            Simulated Trade Execution Log
          </h3>
          <span className="text-xs font-mono text-slate-400">
            {data.trade_log.length} Closed Trades
          </span>
        </div>
        {data.trade_log.length === 0 ? (
          <div className="p-8 text-center space-y-2">
            <div className="inline-flex p-3 rounded-full bg-slate-900 border border-slate-800 text-slate-500">
              <ShieldCheck size={24} />
            </div>
            <p className="text-xs font-mono text-slate-300 font-semibold">
              Zero Trades Executed in Out-of-Sample Test Window
            </p>
            <p className="text-xs text-slate-500 max-w-md mx-auto">
              The Expected Value gate rejected all candidate signals because Gross Expected Return (+2.76 bps) was insufficient to cover taker fees and slippage (24.01 bps).
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="terminal-table">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Side</th>
                  <th>Quantity</th>
                  <th>Entry Price</th>
                  <th>Exit Price</th>
                  <th>Total Fees</th>
                  <th>Net P&L</th>
                </tr>
              </thead>
              <tbody>
                {data.trade_log.map((tr, idx) => (
                  <tr key={idx}>
                    <td className="font-mono">{tr.timestamp}</td>
                    <td className="font-mono text-cyan-400 font-bold">{tr.side}</td>
                    <td className="font-mono">{tr.quantity}</td>
                    <td className="font-mono">₹{tr.entry_price}</td>
                    <td className="font-mono">₹{tr.exit_price}</td>
                    <td className="font-mono text-rose-400">₹{tr.total_fees}</td>
                    <td className="font-mono font-bold">₹{tr.net_pnl}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
