export type DataMode = "live" | "backtest" | "research";

export interface Alert {
  level: "CRITICAL" | "WARNING" | "INFO";
  message: string;
}

export interface PipelineStep {
  id: string;
  label: string;
  status: "pending" | "running" | "completed" | "failed" | "skipped";
  detail: string;
  error?: string | null;
}

export interface PipelineStatus {
  run_id?: string;
  overall_status: string;
  current_step?: string | null;
  steps: PipelineStep[];
  message?: string;
}

export interface Provenance {
  run_id?: string | null;
  mode: string;
  git_commit: string;
  git_dirty: boolean;
  config_hash: string;
  config: Record<string, unknown>;
  data_vendor: string;
  model_size: string;
  as_of_date?: string | null;
  pipeline_status: string;
  last_pipeline_at?: string | null;
  targets_updated_at?: string | null;
  trading_status: string;
}

export interface LiveKpis {
  portfolio_value: number | null;
  portfolio_value_delta: number | null;
  gross_exposure: number | null;
  gross_exposure_target: number;
  net_exposure: number | null;
  net_exposure_label: string;
  num_positions: number;
  macro_regime: string | null;
  vix: number | null;
  trading_status: string;
}

export interface HoldingRow {
  Ticker?: string;
  Weight?: number;
  Sector?: string;
  Predicted_Return?: number;
  Qty?: number;
  Unrealized_PnL?: number;
  [key: string]: unknown;
}

export interface DriftRow {
  Ticker: string;
  Target_Weight: number;
  Actual_Weight: number;
  Drift: number;
  Abs_Drift: number;
}

export interface LiveDashboard {
  provenance: Provenance;
  alerts: Alert[];
  kpis: LiveKpis;
  pipeline_status: PipelineStatus | null;
  snapshot: Record<string, unknown>;
  halt_state: Record<string, unknown>;
  ensemble_weights: Record<string, number> | null;
  holdings: {
    target: HoldingRow[];
    actual: HoldingRow[];
    drift: DriftRow[];
  };
  signals: HoldingRow[];
  execution: {
    fills: Record<string, unknown>[];
    broker_connected: boolean;
    broker_updated_at: string | null;
  };
  risk: Record<string, unknown> | null;
  sector_allocation: Record<string, number>;
  news: Record<string, unknown>[];
  ic_history_available: boolean;
  backtest_available: boolean;
  equity_history: Array<{
    date: string;
    value: number;
    drawdown?: number;
    source?: string;
  }>;
  data_freshness: Record<string, string | null>;
  stream_ts?: string | null;
}

export interface BacktestResults {
  metrics: Record<string, number | string>;
  equity_curve: Array<{
    date: string;
    value: number;
    net_ret: number;
    drawdown: number;
    should_halt?: boolean;
    halt_reason?: string;
  }>;
  config: Record<string, unknown>;
  run_timestamp: string;
}

export interface ResearchIc {
  ensemble_weights: Record<string, number> | null;
  models: Record<
    string,
    { available: boolean; series: number[]; latest?: number | null }
  >;
  pending_settlement: number | null;
}
