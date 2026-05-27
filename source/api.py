"""
FastAPI application for the Football Odds Arbitrage Scanner.

Endpoint summary
-----------------
GET /                    — Service info and endpoint directory
GET /api/health          — Liveness probe
GET /api/arbitrage       — Trigger a full concurrent odds scan and return
                           detected arbitrage opportunities as structured JSON

The arbitrage endpoint orchestrates the full pipeline:
  1. Concurrent HTTP fetches via asyncio + aiohttp  (scraper module)
  2. JSON → tidy DataFrame + memory downcast         (processor module)
  3. Best-odds extraction                            (processor module)
  4. Arbitrage detection                             (analyzer module)
  5. Z-score enrichment via scipy                    (analyzer module)
  6. Pydantic response serialisation                 (models module)
"""

import logging
import time
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from source import config
from source.analyzer import (
    calculate_optimal_stakes,
    detect_arbitrage_opportunities,
    enrich_with_z_scores,
)
from source.demo_data import generate_demo_odds
from source.models import (
    ArbitrageOpportunity,
    ArbitrageScanResult,
    ScanMetrics,
)
from source.processor import clean_odds_data, extract_best_odds, normalize_odds_to_dataframe
from source.scraper import fetch_all_football_odds

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Football Odds Arbitrage Scanner",
    description=(
        "Real-time microservice that concurrently scrapes football betting odds "
        "from multiple leagues, detects arbitrage opportunities with scipy, and "
        "returns structured profit insights via a single GET endpoint."
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Info / health
# ---------------------------------------------------------------------------


@app.get("/", tags=["Info"])
async def root() -> dict:
    """Return service metadata and a directory of available endpoints."""
    return {
        "service": "Football Odds Arbitrage Scanner",
        "version": "1.0.0",
        "endpoints": {
            "arbitrage_scan": "/api/arbitrage",
            "health": "/api/health",
            "interactive_docs": "/docs",
        },
        "tip": "Add ?demo=true to /api/arbitrage to run without an API key.",
    }


@app.get("/api/health", tags=["Health"])
async def health_check() -> dict:
    """
    Liveness probe for container orchestrators (Kubernetes, Docker Compose).

    Returns:
        JSON with status 'healthy' and the current UTC timestamp.
    """
    return {"status": "healthy", "timestamp": datetime.now(timezone.utc).isoformat()}


# ---------------------------------------------------------------------------
# Core arbitrage endpoint
# ---------------------------------------------------------------------------


@app.get(
    "/api/arbitrage",
    response_model=ArbitrageScanResult,
    tags=["Arbitrage"],
    summary="Scan football odds for arbitrage opportunities",
)
async def get_arbitrage_opportunities(
    demo: bool = Query(
        default=False,
        description=(
            "Use synthetic demo data instead of the live Odds API. "
            "Enabled automatically when ODDS_API_KEY is not set."
        ),
    ),
    min_profit: float = Query(
        default=0.005,
        ge=0.0,
        le=1.0,
        description="Minimum arbitrage margin to include (0.005 = 0.5 %).",
    ),
    sports: Optional[str] = Query(
        default=None,
        description=(
            "Comma-separated Odds API sport keys to scan. "
            "Leave empty to scan all configured leagues."
        ),
    ),
) -> ArbitrageScanResult:
    """
    Run a full concurrent football odds scan and return arbitrage opportunities.

    **Pipeline steps**

    1. **Fetch** — asyncio.gather fires one aiohttp coroutine per league simultaneously.
    2. **Normalise** — nested JSON is flattened into a tidy pandas DataFrame.
    3. **Clean** — invalid prices (≤ 1.0) and duplicates are removed.
    4. **Best odds** — highest price per outcome per match is selected.
    5. **Detect** — sum(1/odds) < 1 identifies risk-free profit.
    6. **Enrich** — scipy z-scores flag statistically exceptional opportunities.
    7. **Respond** — Pydantic validates and serialises the result to JSON.

    **Demo mode** is activated automatically when no `ODDS_API_KEY` environment
    variable is set, or when `demo=true` is passed explicitly.
    """
    start_time = time.perf_counter()
    scan_timestamp = datetime.now(timezone.utc)
    is_demo = demo or not config.ODDS_API_KEY

    try:
        # -----------------------------------------------------------------
        # Step 1 — Fetch raw odds
        # -----------------------------------------------------------------
        if is_demo:
            raw_matches = generate_demo_odds()
            logger.info("Demo mode: generated %d synthetic matches", len(raw_matches))
        else:
            target_sports = (
                [s.strip() for s in sports.split(",")] if sports else None
            )
            raw_matches = await fetch_all_football_odds(
                api_key=config.ODDS_API_KEY,
                sports=target_sports,
            )

        if not raw_matches:
            raise HTTPException(
                status_code=503,
                detail=(
                    "No odds data available. "
                    "Check your ODDS_API_KEY or add ?demo=true to use synthetic data."
                ),
            )

        # -----------------------------------------------------------------
        # Step 2–4 — Process data
        # -----------------------------------------------------------------
        df = normalize_odds_to_dataframe(raw_matches)
        df = clean_odds_data(df)
        best_df = extract_best_odds(df)

        if best_df.empty:
            raise HTTPException(
                status_code=422,
                detail="Data was fetched but contained no valid h2h odds after cleaning.",
            )

        # -----------------------------------------------------------------
        # Step 5–6 — Detect and enrich
        # -----------------------------------------------------------------
        opportunities_df = detect_arbitrage_opportunities(best_df)

        if not opportunities_df.empty:
            opportunities_df = opportunities_df[
                opportunities_df["arbitrage_margin"] >= min_profit
            ].copy()
            opportunities_df = enrich_with_z_scores(opportunities_df)

        # -----------------------------------------------------------------
        # Step 7 — Build Pydantic response
        # -----------------------------------------------------------------
        opportunities = []
        for _, row in opportunities_df.iterrows():
            outcome_prices: dict = row["outcome_prices"]
            optimal_stakes = calculate_optimal_stakes(outcome_prices)

            # commence_time may be an ISO string, NaT, or None
            commence_time = row.get("commence_time")
            if commence_time is not None and not isinstance(commence_time, str):
                # NaT-like objects
                try:
                    commence_time = str(commence_time) if str(commence_time) != "NaT" else None
                except Exception:
                    commence_time = None

            opportunities.append(
                ArbitrageOpportunity(
                    match_id=str(row["match_id"]),
                    home_team=str(row["home_team"]),
                    away_team=str(row["away_team"]),
                    sport=str(row.get("sport_title") or row.get("sport_key", "")),
                    commence_time=commence_time,
                    arbitrage_margin=float(row["arbitrage_margin"]),
                    profit_percentage=float(row["profit_percentage"]),
                    best_odds=outcome_prices,
                    optimal_stakes=optimal_stakes,
                    bookmakers_used=list(row["bookmakers_used"]),
                    z_score=float(row.get("z_score", 0.0)),
                )
            )

        # Sort highest profit first
        opportunities.sort(key=lambda o: o.profit_percentage, reverse=True)

        scan_duration = time.perf_counter() - start_time
        sports_scanned = (
            best_df["sport_key"].astype(str).unique().tolist()
            if not best_df.empty
            else []
        )
        match_count = int(best_df["match_id"].nunique()) if not best_df.empty else 0

        metrics = ScanMetrics(
            total_matches_scanned=match_count,
            total_opportunities_found=len(opportunities),
            avg_profit_percentage=(
                float(opportunities_df["profit_percentage"].mean())
                if not opportunities_df.empty
                else None
            ),
            max_profit_percentage=(
                float(opportunities_df["profit_percentage"].max())
                if not opportunities_df.empty
                else None
            ),
            sports_scanned=sports_scanned,
            scan_duration_seconds=round(scan_duration, 4),
        )

        return ArbitrageScanResult(
            scan_timestamp=scan_timestamp,
            opportunities=opportunities,
            metrics=metrics,
            demo_mode=is_demo,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unhandled error during arbitrage scan")
        raise HTTPException(status_code=500, detail=f"Scan failed: {exc}") from exc
