import { useCallback } from "react";
import { getResearchIc } from "../api/client";
import { usePolling } from "../hooks/usePolling";
import { SignalQualityPanel } from "../components/Charts";

export function ResearchView() {
  const fetchIc = useCallback(() => getResearchIc(), []);
  const { data, error, loading } = usePolling(fetchIc, 60_000);

  if (loading && !data) {
    return <div className="empty-state">Loading research data…</div>;
  }

  if (error && !data) {
    return <div className="error-banner">{error}</div>;
  }

  if (!data) return null;

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Research Analysis</h1>
          <p className="panel-sub">IC history, ensemble weights, alpha governance</p>
        </div>
      </div>

      <SignalQualityPanel
        weights={data.ensemble_weights}
        icAvailable={
          data.models.kronos?.available ||
          data.models.sentiment?.available ||
          false
        }
        models={data.models}
      />

      <div className="panel">
        <h3 className="panel-title">Model IC Summary</h3>
        <table className="data-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Available</th>
              <th>Latest IC</th>
              <th>Observations</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(data.models).map(([name, m]) => (
              <tr key={name}>
                <td style={{ textTransform: "capitalize" }}>{name}</td>
                <td>{m.available ? "✓" : "—"}</td>
                <td>
                  {m.latest != null ? m.latest.toFixed(4) : "pending"}
                </td>
                <td>{m.series?.length ?? 0}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {data.pending_settlement != null && (
          <p style={{ fontSize: "0.85rem", color: "#6b7280", marginTop: 12 }}>
            {data.pending_settlement} predictions pending 5-day IC settlement
          </p>
        )}
      </div>
    </>
  );
}
