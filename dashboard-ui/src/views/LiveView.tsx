import { useCallback } from "react";
import { getResearchIc } from "../api/client";
import { usePolling } from "../hooks/usePolling";
import type { LiveDashboard } from "../types/api";
import { AlertBanner } from "../components/AlertBanner";
import { KpiRow } from "../components/KpiRow";
import { ProvenanceBar } from "../components/ProvenanceBar";
import { EquityChart, SignalQualityPanel } from "../components/Charts";
import { ExecutionStrip } from "../components/ExecutionStrip";
import { HoldingsTable } from "../components/HoldingsTable";
import { NewsPanel } from "../components/NewsPanel";

interface LiveViewProps {
  data: LiveDashboard | null;
  error: string | null;
  loading: boolean;
  equityCurve: Array<{ date: string; value: number; drawdown?: number }>;
  streamConnected?: boolean;
}

export function LiveView({
  data,
  error,
  loading,
  equityCurve,
  streamConnected,
}: LiveViewProps) {
  const fetchIc = useCallback(() => getResearchIc(), []);
  const { data: ic } = usePolling(fetchIc, 60_000, !!data?.ic_history_available);

  if (loading && !data) {
    return <div className="empty-state">Loading live dashboard…</div>;
  }

  if (error && !data) {
    return (
      <div className="error-banner">
        API unreachable — start backend: python3 scripts/run_dashboard_api.py
        <br />
        {error}
      </div>
    );
  }

  if (!data) return null;

  const mode = data.provenance.mode?.toLowerCase() ?? "dry";
  const halted = Boolean(data.halt_state?.halted);
  const liveEquity = data.equity_history ?? [];
  const chartData = liveEquity.length ? liveEquity : equityCurve;
  const chartTitle = liveEquity.length
    ? "Live Account Equity"
    : equityCurve.length
      ? "Backtest Equity (reference)"
      : "Performance Analytics";

  return (
    <>
      <ProvenanceBar p={data.provenance} />
      <AlertBanner alerts={data.alerts} />

      {data.pipeline_status?.overall_status === "running" && (
        <div className="pipeline-running-banner">
          <strong>Pipeline in progress</strong> — step:{" "}
          {data.pipeline_status.current_step ?? "starting"}
          . News, snapshot, and sidebar status update when the run finishes.
          {data.provenance.config &&
            !(data.provenance.config as Record<string, unknown>).UNIVERSE_LIMIT && (
              <span>
                {" "}
                Full universe + medium model can take 30–60 minutes. For faster
                runs:{" "}
                <code>KRONOS_MODE=dry UNIVERSE_LIMIT=10 python3 scripts/run_production.py --once</code>
              </span>
            )}
        </div>
      )}

      <div className="page-header">
        <div>
          <h1 className="page-title">Live Pipeline Monitor</h1>
          <p className="page-sub">
            Real-time portfolio, signals, risk & execution
            {streamConnected && (
              <span className="stream-badge" title="WebSocket live stream">
                {" "}
                · live
              </span>
            )}
          </p>
        </div>
        <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
          <span className={`mode-banner ${mode}`}>{mode}</span>
          <span
            className={`status-badge ${halted ? "halted" : mode === "dry" ? "dry" : ""}`}
          >
            <span className="status-dot" />
            {halted ? "Trading Halted" : data.kpis.trading_status}
          </span>
        </div>
      </div>

      <KpiRow kpis={data.kpis} />

      <div className="grid-2">
        <EquityChart title={chartTitle} data={chartData} />
        <SignalQualityPanel
          weights={data.ensemble_weights}
          icAvailable={data.ic_history_available}
          models={ic?.models}
        />
      </div>

      <ExecutionStrip
        fills={data.execution.fills}
        brokerConnected={data.execution.broker_connected}
      />

      <div className="grid-2">
        <HoldingsTable
          target={data.holdings.target}
          actual={data.holdings.actual}
          drift={data.holdings.drift}
        />
        <NewsPanel news={data.news} />
      </div>
    </>
  );
}
