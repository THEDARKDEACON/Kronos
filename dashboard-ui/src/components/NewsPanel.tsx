export function NewsPanel({ news }: { news: Record<string, unknown>[] }) {
  if (!news.length) {
    return (
      <div className="panel">
        <h3 className="panel-title">News & Sentiment</h3>
        <div className="empty-state">
          No cached news — pipeline writes latest_news.json when FinBERT runs.
        </div>
      </div>
    );
  }

  return (
    <div className="panel">
      <h3 className="panel-title">News & Sentiment</h3>
      <p className="panel-sub">FinBERT-scored headlines</p>
      {news.map((item, i) => {
        const score = Number(item.score ?? item.sentiment ?? 0);
        const ticker = String(item.ticker ?? item.Ticker ?? "");
        const title = String(item.title ?? item.headline ?? "—");
        return (
          <div key={i} className="news-item">
            <div>
              {ticker && <strong>{ticker} </strong>}
              <span className={score >= 0 ? "sentiment-pos" : "sentiment-neg"}>
                {score >= 0 ? "+" : ""}
                {score.toFixed(2)}
              </span>
            </div>
            <div style={{ color: "#4b5563", marginTop: 4 }}>{title}</div>
          </div>
        );
      })}
    </div>
  );
}
