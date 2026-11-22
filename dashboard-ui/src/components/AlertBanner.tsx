import type { Alert } from "../types/api";

export function AlertBanner({ alerts }: { alerts: Alert[] }) {
  if (!alerts.length) return null;

  return (
    <>
      {alerts.map((a, i) => (
        <div
          key={i}
          className={`alert-banner ${a.level === "CRITICAL" ? "critical" : ""}`}
        >
          <span>{a.level === "CRITICAL" ? "🔴" : "⚠️"}</span>
          <p>{a.message}</p>
        </div>
      ))}
    </>
  );
}
