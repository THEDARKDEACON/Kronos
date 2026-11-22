import type { LiveKpis } from "../types/api";

function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v == null) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function fmtMoney(v: number | null | undefined): string {
  if (v == null) return "—";
  if (v >= 1_000_000) return `$${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1_000) return `$${(v / 1_000).toFixed(1)}K`;
  return `$${v.toFixed(0)}`;
}

export function KpiRow({ kpis }: { kpis: LiveKpis }) {
  return (
    <div className="kpi-row">
      <div className="kpi-card">
        <div className="kpi-label">Portfolio Value</div>
        <div className="kpi-value">{fmtMoney(kpis.portfolio_value)}</div>
        {kpis.portfolio_value_delta != null && (
          <div
            className={`kpi-delta ${
              kpis.portfolio_value_delta >= 0 ? "positive" : "negative"
            }`}
          >
            {kpis.portfolio_value_delta >= 0 ? "+" : ""}
            {fmtPct(kpis.portfolio_value_delta, 2)} vs prior day
          </div>
        )}
      </div>
      <div className="kpi-card">
        <div className="kpi-label">Gross Exposure</div>
        <div className="kpi-value">{fmtPct(kpis.gross_exposure)}</div>
        <div className="kpi-sub">Target {(kpis.gross_exposure_target * 100).toFixed(0)}%</div>
      </div>
      <div className="kpi-card">
        <div className="kpi-label">Net Exposure</div>
        <div className="kpi-value">{fmtPct(kpis.net_exposure)}</div>
        <div className="kpi-sub">{kpis.net_exposure_label}</div>
      </div>
      <div className="kpi-card">
        <div className="kpi-label">Positions</div>
        <div className="kpi-value">{kpis.num_positions}</div>
      </div>
      <div className="kpi-card">
        <div className="kpi-label">Macro Regime</div>
        <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
          {kpis.macro_regime ?? "—"}
        </div>
        <div className="kpi-sub">
          {kpis.vix != null ? `VIX ${kpis.vix.toFixed(1)}` : "—"}
        </div>
      </div>
    </div>
  );
}
