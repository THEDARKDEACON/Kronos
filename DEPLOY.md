# Kronos Quant Pipeline - Deployment Guide

## Quick Start (remediated stack)

```bash
# 1. Clone and setup
cd /home/gareth-joel/Downloads/Kronos
cp -n .env.example .env   # -n: never overwrite an existing .env
# Edit .env — set KRONOS_MODE=dry|paper, LONG_ONLY=true, REBALANCE_TIME=15:45

# 2. Python env + state dir
bash scripts/setup_venv.sh
source .venv/bin/activate

# 3. Validate env
python scripts/validate_env.py

# 4. Dry run once (no orders)
KRONOS_MODE=dry python scripts/run_production.py --once

# 5. Dashboard API + React UI
python scripts/run_dashboard_api.py   # :8000
python scripts/run_dashboard_ui.py    # Vite :5173

# 6. Docker (TZ=America/New_York; ./state is mounted at /app/state)
docker compose up -d                      # runner only
docker compose --profile full up -d       # + dashboard API on 127.0.0.1:8000
```

### Laptop GPU host (systemd user timers)

Kronos needs a GPU for this schedule (~5 min on the laptop RTX 3050 vs ~46 min on CPU
for the S&P 500). `deploy/systemd/` holds three oneshot services with timers in New York
time (daylight saving handled by systemd):

| Timer | When (America/New_York) | What |
|---|---|---|
| `kronos-paper.timer` | Mon–Fri 15:30 | Paper book (`KRONOS_MODE` from `.env`); trades only on refresh / de-risk days |
| `kronos-shadow-sp1500.timer` | Mon–Fri 16:30 | Stage 11 S&P 1500 shadow book, dry run only |
| `kronos-market-exit.timer` | Sat 06:00 | Stage 17 market exit rule: logs the weekly signal, never trades |

The two books force `DATA_VENDOR=yfinance`, share a GPU lock and can wake the laptop from suspend; the
market exit log runs at the next wake if its slot was missed. All log to `logs/*_timer.log`.
`./scripts/install_timers.sh shadow` enables only the dry timers;
`./scripts/install_timers.sh` also enables the paper book (starts paper trading). Timers run while
you are logged in; `loginctl enable-linger $USER` lets them run when logged out.

### Operating notes

- **Schedule:** fires at `rebalance.time_et` on the first NYSE session of each
  day/week/month (holidays shift the run forward). Restarts never trade; set
  `RUN_ON_START=1` to force one run at startup.
- **Turnover:** exits and trims always execute. Exposure-adding trades are scaled to
  `PreTradeLimits.max_daily_turnover` (50%), so a build from cash takes ~2 rebalances.
- **Kill switch:** `touch state/KILL_SWITCH` blocks all execution (the file lives on
  the host because `./state` is mounted).
- **Drawdown ladder:** at -10% gross is halved; at -15% the book is **sold to cash**
  and stays flat until you reset `peak` in `state/cache/drawdown_peak.json`.
- **Dashboard controls** need `DASHBOARD_API_KEY`; without it halt/resume return 503.
- **Daily runs, 4-week target refresh** (stage 5 decision): the pipeline runs every
  trading day (signals, live IC, drawdown ladder, kill switch, VIX halt). The target
  portfolio is adopted on the first run of every 4th week from `refresh_anchor`
  (2026-11-30) and kept in `state/cache/standing_target.json`. Other days trade only to
  finish a turnover-limited move, flatten on the drawdown ladder, or cut exposure that is
  more than 2% above target; otherwise they hold (no daily drift trading). A target older
  than 4 weeks + 3 days is refreshed on the next run.
- **Frozen blend** (`signal.mode: kronos_momentum_blend`): Kronos-small, 10 samples,
  T=1.0, top_p=0.9, 5-day horizon, 400-day lookback, daily runs with the 4-week refresh. These override
  `MODEL_SIZE`, `KRONOS_SAMPLE_COUNT`, `SIGNAL_HORIZON_DAYS`, `LOOKBACK_DAYS` and
  `REBALANCE_FREQUENCY` (a warning is logged). No fundamentals calls are made; the run
  aborts if prices are missing for more than 10% of the universe.
- **Data vendor:** the blend was evaluated on yfinance (split- and dividend-adjusted).
  Use `DATA_VENDOR=yfinance` for the paper test; Polygon's `adjusted=true` is
  split-only, and `auto` picks Polygon whenever a key is present.
- **Paper test is judged on live IC**, not Sharpe (overlays stay on and may hold
  cash). Set `live_ic.paper_start_date` in `config/go_live.yaml` to the first
  scheduled paper run, then check any time with
  `python scripts/check_go_live_gates.py --gate live-ic` (exit 0 continue/confirmed,
  1 stop, 3 collecting). Rules, fixed before any live data: from week 13 stop if mean
  IC < backtest - 2 SE; from week 26 also stop if mean <= 0; from week 52 confirmed
  at t >= 2. Each run logs the status and alerts on STOP. Expect 13 weeks to catch
  only a broken signal; confirmation takes ~1.5-2 years of weekly IC.

Research loop:

```bash
# Out-of-sample eval of Kronos, the frozen blend and baselines (PIT S&P 500, weekly)
python -m research.oos_eval prices
python -m research.oos_eval signals   # GPU recommended, ~5 h for 128 weeks on an RTX 3050
python -m research.oos_eval eval      # writes state/experiments/kronos_oos_eval.md
# Gates: config/go_live.yaml
```

## Monitoring stack (optional)

```bash
GRAFANA_PASSWORD=... docker compose --profile monitoring up -d
curl http://127.0.0.1:9090  # Prometheus
curl http://127.0.0.1:3000  # Grafana
```

## Deployment Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Dashboard     │     │  Pipeline Runner │     │    Scheduler    │
│  (Streamlit)    │◄────│   (Python)       │────►│   (Cron)        │
│    :8501        │     │   Main Logic     │     │   Rebalancing   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
           │                       │
           ▼                       ▼
┌─────────────────┐     ┌──────────────────┐
│     Redis       │     │    MLflow        │
│   Cache/Queue   │     │  Experiment      │
│     :6379       │     │   Tracking       │
└─────────────────┘     └──────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────┐
│              Monitoring Stack                   │
│  Prometheus (:9090)  ◄───  Grafana (:3000)     │
└─────────────────────────────────────────────────┘
```

## Configuration

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `KRONOS_MODE` | Yes | `backtest`, `paper`, or `live` |
| `POLYGON_API_KEY` | No | Alternative to yFinance |
| `NEWSAPI_KEY` | No | Real news sentiment |
| `ALPACA_API_KEY` | For paper/live | Broker API key |
| `ALPACA_SECRET_KEY` | For paper/live | Broker secret |
| `S3_BUCKET` | No | Cloud data storage |
| `SLACK_WEBHOOK_URL` | No | Error alerts |

### Modes

| Mode | Data | Broker | Risk |
|------|------|--------|------|
| `backtest` | Historical | Simulated | None |
| `paper` | Real-time | Paper trading | Fake money |
| `live` | Real-time | Real broker | **Real money** |

## Cloud Deployment

### AWS (Recommended)

```bash
# 1. Create ECR repository
aws ecr create-repository --repository-name kronos-quant

# 2. Build and push
docker build -t kronos-quant .
docker tag kronos-quant:latest $AWS_ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/kronos-quant:latest
docker push $AWS_ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/kronos-quant:latest

# 3. Deploy to ECS or EC2
# Use provided terraform/ or cloudformation/ templates
```

### GCP

```bash
# 1. Build and push to GCR
docker build -t gcr.io/$PROJECT_ID/kronos-quant .
docker push gcr.io/$PROJECT_ID/kronos-quant

# 2. Deploy to Cloud Run
gcloud run deploy kronos-pipeline \
  --image gcr.io/$PROJECT_ID/kronos-quant \
  --set-env-vars KRONOS_MODE=paper
```

### Azure

```bash
# 1. Build and push to ACR
az acr build --registry $ACR_NAME --image kronos-quant .

# 2. Deploy to Container Instances
az container create \
  --resource-group $RG \
  --name kronos-pipeline \
  --image $ACR_NAME.azurecr.io/kronos-quant \
  --cpu 2 --memory 4
```

## Monitoring

### Health Checks

```bash
# System health
python scripts/health_check.py

# Component status
python -c "from scripts.health_check import HealthChecker; c = HealthChecker(); print(c.run_all_checks())"
```

### Prometheus Metrics

| Metric | Description |
|--------|-------------|
| `kronos_health_status` | 1 if healthy, 0 if not |
| `kronos_cpu_usage` | CPU percent |
| `kronos_memory_usage` | Memory percent |
| `kronos_data_sources_up` | Number of working data sources |

### Alerts

Configure in `alertmanager.yml`:

- Pipeline fails 3 times in a row
- Data source down > 15 minutes
- Memory usage > 90%
- No trades executed in 24h (live mode)

## Troubleshooting

### Common Issues

**FinBERT sentiment is 0**
- Normal with mock news (neutral headlines)
- Add NEWSAPI_KEY for real sentiment

**yFinance timeout**
- Add POLYGON_API_KEY for reliable data
- Check internet connection

**Model not loading**
- Ensure GPU available: `nvidia-smi`
- Check disk space: `df -h`

**Docker fails to start**
- Check logs: `docker-compose logs kronos-pipeline`
- Verify .env file exists and is readable

## Security Checklist

- [ ] API keys in .env (not committed)
- [ ] .env in .gitignore
- [ ] Encryption key set for sensitive data
- [ ] Paper trading tested before live
- [ ] IP whitelist for dashboard
- [ ] HTTPS for production dashboard
- [ ] Database backups configured

## Scaling

### Horizontal Scaling

```yaml
# docker-compose.yml
services:
  kronos-pipeline-1:
    ...
  kronos-pipeline-2:
    ...
  
  # Use Redis to coordinate
```

### Database Scaling

- S3 for historical data storage
- RDS/Cloud SQL for structured data
- ElastiCache for Redis

## Maintenance

### Daily
- Check dashboard for errors
- Verify positions match target
- Review execution logs

### Weekly
- Review performance metrics
- Check alpha decay
- Update universe if needed

### Monthly
- Model retraining
- Risk parameter review
- Cost analysis
- Strategy evaluation

## Support

For issues:
1. Check logs: `docker-compose logs`
2. Run health check: `python scripts/health_check.py`
3. Review: `docs/TROUBLESHOOTING.md`
