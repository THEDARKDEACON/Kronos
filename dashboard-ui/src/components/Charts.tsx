import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export function SignalQualityPanel({
  weights,
  icAvailable,
  models,
}: {
  weights: Record<string, number> | null;
  icAvailable: boolean;
  models?: Record<string, { available: boolean; series: number[] }>;
}) {
  const icData =
    models?.kronos?.series?.slice(-12).map((v, i) => ({
      step: `t-${12 - i}`,
      kronos: v,
      finbert: models?.sentiment?.series?.slice(-12)[i] ?? null,
      macro: models?.macro?.series?.slice(-12)[i] ?? null,
    })) ?? [];

  return (
    <div className="panel">
      <h3 className="panel-title">Signal Quality</h3>
      <p className="panel-sub">Ensemble IC decay by model</p>

      {weights && (
        <div style={{ display: "flex", gap: 16, marginBottom: 16, fontSize: "0.85rem" }}>
          {Object.entries(weights).map(([k, v]) => (
            <span key={k}>
              <strong>{k}</strong>: {(v * 100).toFixed(0)}%
            </span>
          ))}
        </div>
      )}

      {!icAvailable || !icData.length ? (
        <div className="empty-state">
          Awaiting IC settlement — run pipeline for 5+ days.
        </div>
      ) : (
        <ResponsiveContainer width="100%" height={180}>
          <BarChart data={icData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
            <XAxis dataKey="step" tick={{ fontSize: 11 }} />
            <YAxis tick={{ fontSize: 11 }} />
            <Tooltip />
            <Legend />
            <Bar dataKey="kronos" fill="#667eea" name="Kronos" />
            {models?.sentiment?.available && (
              <Bar dataKey="finbert" fill="#f093fb" name="FinBERT" />
            )}
            {models?.macro?.available && (
              <Bar dataKey="macro" fill="#4facfe" name="Macro" />
            )}
          </BarChart>
        </ResponsiveContainer>
      )}
    </div>
  );
}

export function EquityChart({
  data,
  title = "Performance Analytics",
}: {
  data: Array<{ date: string; value: number; drawdown?: number }>;
  title?: string;
}) {
  if (!data.length) {
    return (
      <div className="panel">
        <h3 className="panel-title">{title}</h3>
        <div className="empty-state">No equity data available.</div>
      </div>
    );
  }

  const normalized = data.map((d) => ({
    ...d,
    equity: (d.value / data[0].value) * 100,
    dd: (d.drawdown ?? 0) * 100,
  }));

  return (
    <div className="panel">
      <h3 className="panel-title">{title}</h3>
      <p className="panel-sub">Equity curve with drawdown overlay</p>
      <ResponsiveContainer width="100%" height={280}>
        <LineChart data={normalized}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis dataKey="date" tick={{ fontSize: 10 }} />
          <YAxis yAxisId="left" tick={{ fontSize: 10 }} />
          <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 10 }} />
          <Tooltip />
          <Legend />
          <Line
            yAxisId="left"
            type="monotone"
            dataKey="equity"
            stroke="#667eea"
            strokeWidth={2}
            dot={false}
            name="Equity (indexed)"
          />
          <Line
            yAxisId="right"
            type="monotone"
            dataKey="dd"
            stroke="#ef4444"
            strokeWidth={1}
            dot={false}
            name="Drawdown %"
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
