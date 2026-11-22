import { useCallback } from "react";
import { getBacktest } from "../api/client";
import { usePolling } from "../hooks/usePolling";
import { EquityChart } from "../components/Charts";

export function BacktestView() {
  const fetchBt = useCallback(() => getBacktest(), []);
  const { data, error, loading } = usePolling(fetchBt, 120_000);

  if (loading && !data) {
    return <div className="empty-state">Loading backtest results…</div>;
  }

  if (error) {
    return (
      <div className="empty-state">
        <p>No backtest data.</p>
        <code>python3 simulator/backtest.py --start 2020-01-01 --end 2024-01-01</code>
        <p style={{ marginTop: 12, color: "#b91c1c", fontSize: "0.8rem" }}>{error}</p>
      </div>
    );
  }

  if (!data) return null;

  const m = data.metrics;
  const halts = data.equity_curve.filter((r) => r.should_halt).length;

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Backtest Results</h1>
          <p className="page-sub">
            {String(m.start_date)} → {String(m.end_date)} · {String(m.n_rebalances)} rebalances
          </p>
        </div>
        <span className="status-badge">
          <span className="status-dot" />
          Run {new Date(data.run_timestamp).toLocaleString()}
        </span>
      </div>

      <div className="provenance-bar">
        <span>
          <strong>Sharpe</strong> {Number(m.sharpe_ratio).toFixed(2)}
        </span>
        <span>
          <strong>Max DD</strong> {(Number(m.max_drawdown) * 100).toFixed(1)}%
        </span>
        <span>
          <strong>Ann Return</strong> {(Number(m.ann_return) * 100).toFixed(1)}%
        </span>
        <span>
          <strong>Calmar</strong> {Number(m.calmar_ratio).toFixed(2)}
        </span>
        <span>
          <strong>Halts</strong> {halts}
        </span>
        <span>
          <strong>Config</strong>{" "}
          {JSON.stringify(data.config)}
        </span>
      </div>

      <EquityChart
        title="Walk-Forward Equity Curve"
        data={data.equity_curve.map((r) => ({
          date: r.date,
          value: r.value,
          drawdown: r.drawdown,
        }))}
      />

      <div className="panel">
        <h3 className="panel-title">Rebalance Log</h3>
        <table className="data-table">
          <thead>
            <tr>
              <th>Date</th>
              <th>Net Return</th>
              <th>Drawdown</th>
              <th>Halt</th>
            </tr>
          </thead>
          <tbody>
            {data.equity_curve.map((r) => (
              <tr key={r.date}>
                <td>{r.date}</td>
                <td>{(r.net_ret * 100).toFixed(2)}%</td>
                <td>{(r.drawdown * 100).toFixed(2)}%</td>
                <td>{r.should_halt ? "⏸" : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
