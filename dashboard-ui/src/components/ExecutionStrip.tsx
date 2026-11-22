export function ExecutionStrip({
  fills,
  brokerConnected,
}: {
  fills: Record<string, unknown>[];
  brokerConnected: boolean;
}) {
  return (
    <div className="panel">
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
        <h3 className="panel-title" style={{ margin: 0 }}>
          Live Trade Execution
        </h3>
        <span style={{ fontSize: "0.8rem", color: "#6b7280" }}>
          {brokerConnected ? "● Alpaca connected" : "○ Broker offline"} — {fills.length} fills
        </span>
      </div>
      {!fills.length ? (
        <div className="empty-state">No fills recorded yet.</div>
      ) : (
        <div className="fill-strip">
          {fills.map((f, i) => {
            const side = String(f.side ?? f.Side ?? "BUY").toUpperCase();
            const ticker = String(f.symbol ?? f.Ticker ?? f.ticker ?? "—");
            const qty = String(f.qty ?? f.quantity ?? f.Qty ?? "—");
            const price =
              f.price ??
              f.fill_price ??
              f.Price ??
              f.filled_avg_price ??
              f.Filled_Avg_Price;
            return (
              <div key={i} className="fill-card">
                <span className={`side-badge ${side === "SELL" ? "sell" : "buy"}`}>
                  {side}
                </span>
                <span>
                  {qty} {ticker}
                </span>
                {price != null && (
                  <span style={{ color: "#6b7280" }}>@ ${Number(price).toFixed(2)}</span>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
