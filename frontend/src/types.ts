export interface StatusBadge {
  label: string;
  type: 'success' | 'warning' | 'danger' | 'info';
  description: string;
}

export interface OverviewData {
  project_name: string;
  system_status: string;
  dataset_identifier: string;
  dataset_period: {
    start_utc: string;
    end_utc: string;
    total_observations: number;
    purged_observations: number;
    feature_count: number;
  };
  models_tested: string[];
  best_candidate: {
    horizon_sec: number;
    feature_group: string;
    model: string;
    mean_net_ev_bps: number;
    accuracy: number;
    approved_trades: number;
    statistical_status: string;
  };
  backtest_summary: {
    starting_capital_inr: number;
    final_capital_inr: number;
    net_pnl_inr: number;
    return_pct: number;
    total_trades: number;
    max_drawdown_pct: number;
    win_rate_pct: number;
    profit_factor: number;
  };
  status_badges: StatusBadge[];
}

export interface TargetMoveStat {
  horizon_sec: number;
  valid_samples: number;
  median_abs_move_bps: number;
  p90_move_bps: number;
  p95_move_bps: number;
  cost_hurdle_bps: number;
  cost_coverage_ratio_median: number;
  cost_coverage_ratio_p95: number;
}

export interface HorizonAggregate {
  horizon_sec: number;
  accuracy: number;
  balanced_accuracy: number;
  mean_gross_ev_bps: number;
  mean_cost_bps: number;
  mean_net_ev_bps: number;
  approved_trades: number;
  total_net_pnl: number;
}

export interface HorizonEvaluation {
  horizon_sec: number;
  feature_group: string;
  model: string;
  test_samples: number;
  accuracy: number;
  balanced_accuracy: number;
  mean_p_up: number;
  mean_p_flat: number;
  mean_p_down: number;
  mean_gross_ev_bps: number;
  mean_cost_bps: number;
  mean_net_ev_bps: number;
  approved_trades: number;
  total_trades: number;
  total_net_pnl: number;
  return_pct: number;
  max_drawdown_pct: number;
  win_rate_pct: number;
  profit_factor: number;
  statistical_status: string;
}

export interface HorizonData {
  cost_hurdle_bps: number;
  target_move_statistics: TargetMoveStat[];
  horizon_aggregates: HorizonAggregate[];
  full_evaluations: HorizonEvaluation[];
}

export interface BenchmarkStrategy {
  strategy_name: string;
  total_predictions: number;
  up_predictions: number;
  flat_predictions: number;
  down_predictions: number;
  trades_executed: number;
  final_equity: number;
  net_pnl: number;
  return_pct: number;
}

export interface ModelComparisonData {
  experiment_1_benchmark_strategies: BenchmarkStrategy[];
  experiment_3_model_summary: {
    model: string;
    accuracy: number;
    balanced_accuracy: number;
    mean_p_up: number;
    mean_p_down: number;
    mean_gross_ev_bps: number;
    mean_net_ev_bps: number;
    approved_trades: number;
    total_net_pnl: number;
  }[];
}

export interface FeatureImportance {
  rank: number;
  feature: string;
  importance: number;
}

export interface FeatureData {
  feature_group_aggregates: {
    feature_group: string;
    accuracy: number;
    balanced_accuracy: number;
    mean_gross_ev_bps: number;
    mean_net_ev_bps: number;
    approved_trades: number;
    total_net_pnl: number;
  }[];
  feature_importances: FeatureImportance[];
  feature_definitions: Record<string, any>;
}

export interface BacktestData {
  execution_type: string;
  label: string;
  initial_capital_inr: number;
  final_capital_inr: number;
  net_pnl_inr: number;
  return_pct: number;
  max_drawdown_pct: number;
  total_trades: number;
  win_rate_pct: number;
  profit_factor: number;
  total_fees_paid: number;
  equity_curve: {
    timestamp_sec: number;
    timestamp_utc: string;
    equity: number;
    cash: number;
    drawdown_pct: number;
  }[];
  trade_log: any[];
}

export interface RiskBarrier {
  component: string;
  bps: number;
  type: 'positive' | 'negative' | 'net';
}

export interface RiskData {
  taker_fee_per_side_bps: number;
  fixed_slippage_per_side_bps: number;
  round_trip_fee_bps: number;
  round_trip_slippage_bps: number;
  spread_crossing_bps: number;
  total_cost_hurdle_bps: number;
  typical_10s_gross_edge_bps: number;
  typical_10s_net_ev_bps: number;
  min_net_ev_threshold_bps: number;
  min_win_prob_threshold: number;
  decision_gate_status: string;
  barrier_comparison: RiskBarrier[];
  cost_sensitivity_scenarios: {
    cost_tier: string;
    horizon_sec: number;
    taker_fee_bps: number;
    slippage_bps: number;
    total_cost_hurdle_bps: number;
    mean_gross_ev_bps: number;
    mean_net_ev_bps: number;
    approved_trades: number;
  }[];
}

export interface ExperimentReportData {
  manifest: any;
  report_markdown: string;
  results_matrix: HorizonEvaluation[];
  walk_forward_windows: any[];
}
