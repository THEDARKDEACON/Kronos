# Archived modules

Moved during Phase 8 remediation. These are not on the production path.

| Path | Reason |
|------|--------|
| `webui_full/` | Replaced by `dashboard_api/` + `dashboard-ui/` |
| `dashboard_streamlit/` | Streamlit UI superseded by React dashboard |
| `data/pit_database.py` | Unused; PIT via parquet snapshots + vendors |
| `data/async_ingestion.py` | Unused |
| `data/intraday_fetcher.py` | Unused (daily pipeline) |
| `execution/fix_engine.py` | Unused FIX path |
| `execution/algorithmic_execution.py` | Unused; broker rebalance is primary |
| `research/experiment_tracker.py` | MLflow optional; not wired |

Useful modules that were **wired in** (not archived):
`risk/factor_model.py`, `risk/stress_testing.py`, `optimization/walk_forward.py`,
`research/alpha_monitor.py`, `execution/market_impact.py`, `simulator/backtest_tca.py` (costs merged via `simulator/costs.py`).

Restore by moving files back if needed.
