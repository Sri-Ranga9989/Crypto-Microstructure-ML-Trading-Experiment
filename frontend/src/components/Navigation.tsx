import React from 'react';
import { 
  LayoutDashboard, 
  Hourglass, 
  Layers, 
  Sliders, 
  TrendingUp, 
  ShieldAlert, 
  FileText,
  Terminal
} from 'lucide-react';

interface NavigationProps {
  currentTab: string;
  onSelectTab: (tab: string) => void;
}

export const Navigation: React.FC<NavigationProps> = ({ currentTab, onSelectTab }) => {
  const tabs = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'horizons', label: 'Horizon Analysis', icon: Hourglass },
    { id: 'models', label: 'Model Comparison', icon: Layers },
    { id: 'features', label: 'Feature Analysis', icon: Sliders },
    { id: 'backtest', label: 'Backtest', icon: TrendingUp },
    { id: 'risk', label: 'Risk / Cost Analysis', icon: ShieldAlert },
    { id: 'report', label: 'Experiment 3 Report', icon: FileText },
  ];

  return (
    <header className="border-b border-slate-800 bg-slate-900/90 backdrop-blur-md sticky top-0 z-50 px-6 py-3">
      <div className="max-w-7xl mx-auto flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-md bg-cyan-500/10 border border-cyan-500/30 flex items-center justify-center text-cyan-400">
            <Terminal size={18} />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold tracking-tight text-white font-mono">
                CRYPTO MICROSTRUCTURE ML LAB
              </h1>
              <span className="text-xs px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 font-mono border border-slate-700">
                v1.0.0
              </span>
            </div>
            <p className="text-xs text-slate-400">
              High-Frequency Quantitative Machine Learning & Execution Friction Benchmark
            </p>
          </div>
        </div>

        {/* Tab Navigation */}
        <nav className="flex items-center gap-1 overflow-x-auto pb-1 md:pb-0">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = currentTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => onSelectTab(tab.id)}
                className={`flex items-center gap-2 px-3 py-2 rounded-md text-xs font-medium transition-all whitespace-nowrap ${
                  isActive
                    ? 'bg-cyan-500/10 text-cyan-400 border border-cyan-500/30 shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent'
                }`}
              >
                <Icon size={14} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
};
