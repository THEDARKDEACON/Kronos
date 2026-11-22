import type { Provenance } from "../types/api";

function formatAge(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  const mins = Math.floor((Date.now() - d.getTime()) / 60000);
  if (mins < 1) return "<1m ago";
  if (mins < 60) return `${mins}m ago`;
  return `${Math.floor(mins / 60)}h ago`;
}

export function ProvenanceBar({ p }: { p: Provenance }) {
  return (
    <div className="provenance-bar">
      <span>
        <strong>Mode</strong> {p.mode?.toUpperCase()}
      </span>
      <span>
        <strong>Run</strong> {p.run_id ?? "—"}
      </span>
      <span>
        <strong>Git</strong> {p.git_commit}
        {p.git_dirty ? "*" : ""}
      </span>
      <span>
        <strong>Vendor</strong> {p.data_vendor}
      </span>
      <span>
        <strong>Model</strong> {p.model_size}
      </span>
      <span>
        <strong>Pipeline</strong> {formatAge(p.last_pipeline_at)}
      </span>
      <span>
        <strong>Status</strong> {p.trading_status}
      </span>
    </div>
  );
}
