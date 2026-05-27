# Football Odds Arbitrage Scanner

A high-performance microservice that concurrently scrapes football betting odds from multiple leagues, detects risk-free arbitrage opportunities using statistical analysis, and exposes results through a single FastAPI endpoint.

---

## Architecture overview

```
main.py
└── source/
    ├── config.py       — all constants and env-var secrets
    ├── models.py       — Pydantic request / response schemas
    ├── scraper.py      — async HTTP fetching (asyncio + aiohttp)
    ├── processor.py    — pandas normalisation + memory optimisation
    ├── analyzer.py     — arbitrage detection + scipy z-scores
    ├── demo_data.py    — reproducible synthetic data (no API key needed)
    └── api.py          — FastAPI application (GET /api/arbitrage)
tests/
    ├── conftest.py
    ├── test_processor.py   — parametrized pandas transformation tests
    ├── test_analyzer.py    — arbitrage math + statistical enrichment tests
    └── test_scraper.py     — mocked async HTTP tests (unittest.mock)
```

---

## Concurrency design choice

| Workload | Bottleneck | Best tool |
|---|---|---|
| Fetching odds from 6+ leagues | Network I/O (GIL released during waits) | **asyncio + aiohttp** |
| Heavy pandas computation | CPU-bound (GIL held) | multiprocessing |

Because odds fetching spends ~95 % of its time waiting on the network, asyncio is the correct choice: a single OS thread handles all coroutines without the overhead of spawning processes or threads. `asyncio.gather` fires all 6 HTTP requests simultaneously; a `Semaphore(10)` prevents socket exhaustion.

---

## Memory management highlights

- `float64 → float32` downcast on the `price` column (halves float memory usage)  
- Low-cardinality string columns (`sport_key`, `bookmaker_key`, `outcome_name`) encoded as `pandas.Categorical` — up to 80 % RAM reduction for those columns  
- `drop_duplicates` called **before** any groupby to minimise working set size

---

## Quick start

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### 2 — (Optional) Set your Odds API key

Get a free key at <https://the-odds-api.com> (500 requests / month).

```bash
# Windows PowerShell
$env:ODDS_API_KEY = "your_key_here"

# macOS / Linux
export ODDS_API_KEY=your_key_here
```

If no key is set the server automatically falls back to **demo mode** with synthetic data.

### 3 — Start the server

```bash
python main.py
```

The server starts on `http://localhost:8000`.  
Interactive docs: `http://localhost:8000/docs`

### 4 — Call the API

```bash
# Demo mode (no API key needed)
curl "http://localhost:8000/api/arbitrage?demo=true"

# Live mode (requires ODDS_API_KEY)
curl "http://localhost:8000/api/arbitrage"

# Filter: only scan EPL and La Liga, minimum 1 % profit
curl "http://localhost:8000/api/arbitrage?demo=true&min_profit=0.01&sports=soccer_epl,soccer_spain_la_liga"
```

### 5 — Run the test suite

```bash
pytest -v
```

---

## API reference

### `GET /api/arbitrage`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `demo` | bool | false | Use synthetic data instead of live API |
| `min_profit` | float | 0.005 | Minimum arbitrage margin (0.005 = 0.5 %) |
| `sports` | string | all | Comma-separated Odds API sport keys |

**Example response**

```json
{
  "scan_timestamp": "2026-05-21T17:00:00Z",
  "demo_mode": true,
  "opportunities": [
    {
      "match_id": "demo_soccer_epl_001",
      "home_team": "Manchester City",
      "away_team": "Liverpool",
      "sport": "Premier League",
      "arbitrage_margin": 0.0821,
      "profit_percentage": 8.21,
      "best_odds": {
        "Manchester City": 3.15,
        "Draw": 3.68,
        "Liverpool": 3.42
      },
      "optimal_stakes": {
        "Manchester City": 33.84,
        "Draw": 28.97,
        "Liverpool": 37.19
      },
      "bookmakers_used": ["Bet365", "Betfair", "Unibet"],
      "z_score": 1.42
    }
  ],
  "metrics": {
    "total_matches_scanned": 10,
    "total_opportunities_found": 3,
    "avg_profit_percentage": 6.14,
    "max_profit_percentage": 8.21,
    "sports_scanned": ["soccer_epl", "soccer_spain_la_liga"],
    "scan_duration_seconds": 0.031
  }
}
```

---

## Running tests for the presentation

```bash
# Full verbose run showing each test name and parametrize ID
pytest -v

# Show which tests use parametrize
pytest -v --collect-only | grep PARAM

# Run only the mocked scraper tests (instant, no network)
pytest tests/test_scraper.py -v
```
