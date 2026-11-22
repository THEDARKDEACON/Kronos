import { useCallback, useState } from "react";

const STORAGE_KEY = "kronos_dashboard_api_key";

function readStoredKey(): string {
  try {
    return localStorage.getItem(STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

export function useSettings() {
  const [apiKey, setApiKeyState] = useState(readStoredKey);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const setApiKey = useCallback((key: string) => {
    const trimmed = key.trim();
    try {
      if (trimmed) {
        localStorage.setItem(STORAGE_KEY, trimmed);
      } else {
        localStorage.removeItem(STORAGE_KEY);
      }
    } catch {
      /* ignore quota / private mode */
    }
    setApiKeyState(trimmed);
  }, []);

  return {
    apiKey,
    setApiKey,
    settingsOpen,
    openSettings: () => setSettingsOpen(true),
    closeSettings: () => setSettingsOpen(false),
  };
}
