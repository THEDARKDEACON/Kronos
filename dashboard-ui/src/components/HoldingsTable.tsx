import { useState } from "react";
import type { DriftRow, HoldingRow } from "../types/api";

type Tab = "target" | "actual" | "drift";

export function HoldingsTable({
  target,
  actual,
  drift,
}: {
  target: HoldingRow[];
  actual: HoldingRow[];
  drift: DriftRow[];
}) {
  const [tab, setTab] = useState<Tab>("target");

  return (
    <div className="panel">
      <h3 className="panel-title">Portfolio Holdings</h3>
      <div className="tabs">
        {(["target", "actual", "drift"] as Tab[]).map((t) => (
          <button
            key={t}
            type="button"
            className={`tab ${tab === t ? "active" : ""}`}
            onClick={() => setTab(t)}
          >
            {t.charAt(0).toUpperCase() + t.slice(1)}
          </button>
        ))}
      </div>

      {tab === "target" && (
        <HoldingsTarget rows={target} />
      )}
      {tab === "actual" && (
        <HoldingsActual rows={actual} />
      )}
      {tab === "drift" && (
        <HoldingsDrift rows={drift} />
      )}
    </div>
  );
}

function HoldingsTarget({ rows }: { rows: HoldingRow[] }) {
  if (!rows.length) {
    return (
      <div className="empty-state">
        No target portfolio. Run: python3 scripts/run_production.py --once
      </div>
    );
  }
  return (
    <table className="data-table">
      <thead>
        <tr>
          <th>Ticker</th>
          <th>Weight</th>
          <th>Signal</th>
          <th>Sector</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={String(r.Ticker)}>
            <td>{String(r.Ticker)}</td>
            <td>{((Number(r.Weight) || 0) * 100).toFixed(1)}%</td>
            <td>
              {r.Predicted_Return != null
                ? Number(r.Predicted_Return).toFixed(3)
                : "—"}
            </td>
            <td>{String(r.Sector ?? "—")}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function HoldingsActual({ rows }: { rows: HoldingRow[] }) {
  if (!rows.length) {
    return (
      <div className="empty-state">
        Connect Alpaca (ALPACA_API_KEY) for live holdings.
      </div>
    );
  }
  return (
    <table className="data-table">
      <thead>
        <tr>
          <th>Ticker</th>
          <th>Qty</th>
          <th>Weight</th>
          <th>Unrealized P&L</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={String(r.Ticker)}>
            <td>{String(r.Ticker)}</td>
            <td>{Number(r.Qty ?? 0).toFixed(0)}</td>
            <td>{((Number(r.Weight) || 0) * 100).toFixed(1)}%</td>
            <td>
              {r.Unrealized_PnL != null
                ? `$${Number(r.Unrealized_PnL).toFixed(0)}`
                : "—"}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function HoldingsDrift({ rows }: { rows: DriftRow[] }) {
  if (!rows.length) {
    return (
      <div className="empty-state">
        Drift requires both pipeline targets and broker positions.
      </div>
    );
  }
  return (
    <table className="data-table">
      <thead>
        <tr>
          <th>Ticker</th>
          <th>Target</th>
          <th>Actual</th>
          <th>Drift</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.Ticker}>
            <td>{r.Ticker}</td>
            <td>{(r.Target_Weight * 100).toFixed(1)}%</td>
            <td>{(r.Actual_Weight * 100).toFixed(1)}%</td>
            <td
              style={{
                color: Math.abs(r.Drift) > 0.02 ? "#b91c1c" : undefined,
                fontWeight: Math.abs(r.Drift) > 0.02 ? 600 : 400,
              }}
            >
              {(r.Drift * 100).toFixed(2)}%
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
