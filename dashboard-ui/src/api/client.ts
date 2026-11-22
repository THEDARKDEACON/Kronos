import type {
  BacktestResults,
  LiveDashboard,
  PipelineStatus,
  Provenance,
  ResearchIc,
} from "../types/api";

const BASE = "/api/v1";

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export function getLive(): Promise<LiveDashboard> {
  return fetchJson<LiveDashboard>("/live");
}

export function getProvenance(): Promise<Provenance> {
  return fetchJson<Provenance>("/provenance");
}

export function getPipelineStatus(): Promise<PipelineStatus> {
  return fetchJson<PipelineStatus>("/pipeline/status");
}

export function getBacktest(): Promise<BacktestResults> {
  return fetchJson<BacktestResults>("/backtest");
}

export function getResearchIc(): Promise<ResearchIc> {
  return fetchJson<ResearchIc>("/research/ic");
}

export function haltTrading(apiKey: string, reason: string): Promise<unknown> {
  return fetchJson("/controls/halt", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Dashboard-Key": apiKey,
    },
    body: JSON.stringify({ reason }),
  });
}

export function resumeTrading(apiKey: string): Promise<unknown> {
  return fetchJson("/controls/resume", {
    method: "POST",
    headers: { "X-Dashboard-Key": apiKey },
  });
}
