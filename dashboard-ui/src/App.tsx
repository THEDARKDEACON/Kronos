import { useCallback, useEffect, useState } from "react";
import { getBacktest, getLive, haltTrading, resumeTrading } from "./api/client";
import { useLiveWebSocket } from "./hooks/useLiveWebSocket";
import { usePolling } from "./hooks/usePolling";
import { useSettings } from "./hooks/useSettings";
import { Sidebar } from "./components/Sidebar";
import { SettingsModal } from "./components/SettingsModal";
import { LiveView } from "./views/LiveView";
import { BacktestView } from "./views/BacktestView";
import { ResearchView } from "./views/ResearchView";
import type { BacktestResults, DataMode } from "./types/api";

export default function App() {
  const [mode, setMode] = useState<DataMode>("live");
  const { apiKey, setApiKey, settingsOpen, openSettings, closeSettings } =
    useSettings();

  const liveEnabled = mode === "live";
  const {
    data: wsLive,
    error: wsError,
    connected: wsConnected,
    loading: wsLoading,
  } = useLiveWebSocket(liveEnabled);

  const fetchLive = useCallback(() => getLive(), []);
  const pollEnabled = liveEnabled && !wsConnected;
  const {
    data: pollLive,
    error: pollError,
    loading: pollLoading,
    refresh,
  } = usePolling(fetchLive, 30_000, pollEnabled);

  const live = wsLive ?? pollLive;
  const error = wsConnected ? wsError : pollError ?? wsError;
  const loading = wsConnected ? wsLoading : pollLoading;

  const [btEquity, setBtEquity] = useState<BacktestResults["equity_curve"]>([]);

  useEffect(() => {
    if (!live?.backtest_available || (live.equity_history?.length ?? 0) > 0) {
      setBtEquity([]);
      return;
    }
    getBacktest()
      .then((bt) => setBtEquity(bt.equity_curve))
      .catch(() => setBtEquity([]));
  }, [live?.backtest_available, live?.equity_history?.length]);

  const handleHalt = async () => {
    if (!apiKey) {
      openSettings();
      return;
    }
    try {
      await haltTrading(apiKey, "Manual halt from dashboard UI");
      refresh();
    } catch (e) {
      alert(e instanceof Error ? e.message : "Halt failed");
    }
  };

  const handleResume = async () => {
    if (!apiKey) {
      openSettings();
      return;
    }
    try {
      await resumeTrading(apiKey);
      refresh();
    } catch (e) {
      alert(e instanceof Error ? e.message : "Resume failed");
    }
  };

  const steps = live?.pipeline_status?.steps ?? [];
  const halted = Boolean(live?.halt_state?.halted);

  return (
    <div className="app-shell">
      <Sidebar
        mode={mode}
        onModeChange={setMode}
        pipelineSteps={steps}
        sectorAllocation={live?.sector_allocation ?? {}}
        dataFreshness={live?.data_freshness ?? {}}
        brokerConnected={live?.execution?.broker_connected ?? false}
        onHalt={mode === "live" ? handleHalt : undefined}
        onResume={mode === "live" ? handleResume : undefined}
        halted={halted}
        onOpenSettings={openSettings}
        wsConnected={wsConnected}
      />
      <main className="main">
        {mode === "live" && (
          <LiveView
            data={live}
            error={error}
            loading={loading}
            equityCurve={btEquity}
            streamConnected={wsConnected}
          />
        )}
        {mode === "backtest" && <BacktestView />}
        {mode === "research" && <ResearchView />}
      </main>
      <SettingsModal
        open={settingsOpen}
        apiKey={apiKey}
        onSave={setApiKey}
        onClose={closeSettings}
      />
    </div>
  );
}
