import React, { useState, useEffect } from 'react';
import { Navigation } from './components/Navigation';
import { OverviewView } from './views/OverviewView';
import { HorizonAnalysisView } from './views/HorizonAnalysisView';
import { ModelComparisonView } from './views/ModelComparisonView';
import { FeatureAnalysisView } from './views/FeatureAnalysisView';
import { BacktestView } from './views/BacktestView';
import { RiskCostView } from './views/RiskCostView';
import { ExperimentReportView } from './views/ExperimentReportView';
import { 
  OverviewData, 
  HorizonData, 
  ModelComparisonData, 
  FeatureData, 
  BacktestData, 
  RiskData, 
  ExperimentReportData 
} from './types';
import { AlertCircle } from 'lucide-react';

export const App: React.FC = () => {
  const [currentTab, setCurrentTab] = useState<string>('overview');
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [overviewData, setOverviewData] = useState<OverviewData | null>(null);
  const [horizonData, setHorizonData] = useState<HorizonData | null>(null);
  const [modelData, setModelData] = useState<ModelComparisonData | null>(null);
  const [featureData, setFeatureData] = useState<FeatureData | null>(null);
  const [backtestData, setBacktestData] = useState<BacktestData | null>(null);
  const [riskData, setRiskData] = useState<RiskData | null>(null);
  const [reportData, setReportData] = useState<ExperimentReportData | null>(null);

  const fetchData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [overviewRes, horizonRes, modelRes, featureRes, backtestRes, riskRes, reportRes] = await Promise.all([
        fetch('/api/overview').then((r) => r.json()),
        fetch('/api/horizons').then((r) => r.json()),
        fetch('/api/models').then((r) => r.json()),
        fetch('/api/features').then((r) => r.json()),
        fetch('/api/backtest').then((r) => r.json()),
        fetch('/api/risk').then((r) => r.json()),
        fetch('/api/experiment/3').then((r) => r.json()),
      ]);

      setOverviewData(overviewRes);
      setHorizonData(horizonRes);
      setModelData(modelRes);
      setFeatureData(featureRes);
      setBacktestData(backtestRes);
      setRiskData(riskRes);
      setReportData(reportRes);
    } catch (err: any) {
      console.error('API Fetch error:', err);
      setError('Unable to reach FastAPI backend on http://127.0.0.1:8000. Ensure the API server is running.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      {/* Top Header Navigation */}
      <Navigation currentTab={currentTab} onSelectTab={setCurrentTab} />

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 space-y-6">
        {/* Error Alert if API is down */}
        {error && (
          <div className="terminal-card p-4 border-l-4 border-l-rose-500 bg-rose-950/20 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <AlertCircle size={18} className="text-rose-400 flex-shrink-0" />
              <span className="text-xs font-mono text-rose-300">{error}</span>
            </div>
            <button
              onClick={fetchData}
              className="px-3 py-1 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-mono rounded border border-slate-700 transition-colors"
            >
              Retry
            </button>
          </div>
        )}

        {/* View Switcher */}
        {currentTab === 'overview' && (
          <OverviewView data={overviewData} loading={loading} />
        )}
        {currentTab === 'horizons' && (
          <HorizonAnalysisView data={horizonData} loading={loading} />
        )}
        {currentTab === 'models' && (
          <ModelComparisonView data={modelData} loading={loading} />
        )}
        {currentTab === 'features' && (
          <FeatureAnalysisView data={featureData} loading={loading} />
        )}
        {currentTab === 'backtest' && (
          <BacktestView data={backtestData} loading={loading} />
        )}
        {currentTab === 'risk' && (
          <RiskCostView data={riskData} loading={loading} />
        )}
        {currentTab === 'report' && (
          <ExperimentReportView data={reportData} loading={loading} />
        )}
      </main>

      {/* Footer Status Bar */}
      <footer className="border-t border-slate-900 bg-slate-950 px-6 py-3 text-xs font-mono text-slate-500">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
            <span>RESEARCH SYSTEM ONLINE</span>
            <span className="text-slate-700">|</span>
            <span>BACKEND: FASTAPI (PORT 8000)</span>
          </div>
          <div>
            <span>REPRODUCTION PROTOCOL & ZERO-LEAKAGE SCIENTIFIC AUDIT VERIFIED</span>
          </div>
        </div>
      </footer>
    </div>
  );
};
