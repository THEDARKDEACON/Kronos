import type { DataMode } from "../types/api";

interface SidebarProps {
  mode: DataMode;
  onModeChange: (m: DataMode) => void;
  pipelineSteps: Array<{
    id: string;
    label: string;
    status: string;
    detail: string;
  }>;
  sectorAllocation: Record<string, number>;
  dataFreshness: Record<string, string | null>;
  brokerConnected: boolean;
  onHalt?: () => void;
  onResume?: () => void;
  halted: boolean;
  onOpenSettings: () => void;
  wsConnected?: boolean;
}

export function Sidebar({
  mode,
  onModeChange,
  pipelineSteps,
  sectorAllocation,
  dataFreshness,
  brokerConnected,
  onHalt,
  onResume,
  halted,
  onOpenSettings,
  wsConnected,
}: SidebarProps) {
  const sectors = Object.entries(sectorAllocation).sort((a, b) => b[1] - a[1]);
  const maxSector = sectors[0]?.[1] ?? 1;

  return (
    <aside className="sidebar">
      <div className="logo-row">
        <div className="logo-icon">K</div>
        <div>
          <div className="logo-title">Kronos</div>
          <div className="logo-sub">Quant Pipeline</div>
        </div>
        <button
          type="button"
          className="settings-btn"
          onClick={onOpenSettings}
          title="Settings"
          aria-label="Open settings"
        >
          ⚙
        </button>
      </div>

      <div className="nav-label">DASHBOARD</div>
      <button
        type="button"
        className={`nav-btn ${mode === "live" ? "active" : ""}`}
        onClick={() => onModeChange("live")}
      >
        ● Live Pipeline
      </button>
      <button
        type="button"
        className={`nav-btn ${mode === "backtest" ? "active" : ""}`}
        onClick={() => onModeChange("backtest")}
      >
        ◐ Backtest Results
      </button>
      <button
        type="button"
        className={`nav-btn ${mode === "research" ? "active" : ""}`}
        onClick={() => onModeChange("research")}
      >
        ◑ Research Analysis
      </button>

      {mode === "live" && pipelineSteps.length > 0 && (
        <>
          <div className="sidebar-divider" />
          <div className="nav-label">PIPELINE STATUS</div>
          <div className="stepper">
            {pipelineSteps.map((step) => (
              <div key={step.id} className="step">
                <div className={`step-dot ${step.status}`} />
                <div>
                  <div className="step-label">{step.label}</div>
                  <div className="step-detail">{step.detail || step.status}</div>
                </div>
              </div>
            ))}
          </div>
        </>
      )}

      {sectors.length > 0 && (
        <>
          <div className="sidebar-divider" />
          <div className="nav-label">SECTOR ALLOCATION</div>
          {sectors.slice(0, 5).map(([name, weight]) => (
            <div key={name} className="sector-row">
              <span style={{ width: 72 }}>{name}</span>
              <div className="sector-bar">
                <div
                  className="sector-fill"
                  style={{ width: `${(weight / maxSector) * 100}%` }}
                />
              </div>
              <span>{(weight * 100).toFixed(0)}%</span>
            </div>
          ))}
        </>
      )}

      {mode === "live" && (onHalt || onResume) && (
        <>
          <div className="sidebar-divider" />
          <div className="nav-label">QUICK ACTIONS</div>
          <div className="controls-row">
            {halted ? (
              <button type="button" className="btn btn-primary" onClick={onResume}>
                Resume
              </button>
            ) : (
              <button type="button" className="btn btn-danger" onClick={onHalt}>
                Halt Trading
              </button>
            )}
          </div>
        </>
      )}

      <div className="data-status">
        <div>📡 Data Status</div>
        <div>
          Stream:{" "}
          <span className="dot">{wsConnected ? "●" : "○"}</span>{" "}
          {wsConnected ? "WebSocket" : "Polling"}
        </div>
        <div>
          Targets:{" "}
          <span className="dot">●</span>{" "}
          {dataFreshness.positions ? "cached" : "no data"}
        </div>
        <div>
          Broker:{" "}
          <span className="dot">{brokerConnected ? "●" : "○"}</span>{" "}
          {brokerConnected ? "Connected" : "Not connected"}
        </div>
      </div>
    </aside>
  );
}
