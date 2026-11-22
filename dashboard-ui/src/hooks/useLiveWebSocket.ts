import { useCallback, useEffect, useRef, useState } from "react";
import type { LiveDashboard } from "../types/api";

const WS_PATH = "/api/v1/ws/live";
const RECONNECT_MS = 3000;

function wsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}${WS_PATH}`;
}

export function useLiveWebSocket(enabled: boolean) {
  const [data, setData] = useState<LiveDashboard | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(true);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const disconnect = useCallback(() => {
    if (reconnectRef.current) {
      clearTimeout(reconnectRef.current);
      reconnectRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setConnected(false);
  }, []);

  useEffect(() => {
    if (!enabled) {
      disconnect();
      return;
    }

    let cancelled = false;

    const connect = () => {
      if (cancelled) return;
      const ws = new WebSocket(wsUrl());
      wsRef.current = ws;

      ws.onopen = () => {
        if (cancelled) return;
        setConnected(true);
        setError(null);
      };

      ws.onmessage = (event) => {
        if (cancelled) return;
        try {
          const payload = JSON.parse(event.data) as LiveDashboard;
          setData(payload);
          setError(null);
          setLoading(false);
        } catch {
          setError("Invalid WebSocket payload");
        }
      };

      ws.onerror = () => {
        if (cancelled) return;
        setError("WebSocket connection error");
        setConnected(false);
      };

      ws.onclose = () => {
        if (cancelled) return;
        setConnected(false);
        reconnectRef.current = setTimeout(connect, RECONNECT_MS);
      };
    };

    connect();

    return () => {
      cancelled = true;
      disconnect();
    };
  }, [enabled, disconnect]);

  return { data, error, connected, loading };
}
