"""
Configuration settings for the Football Odds Arbitrage Scanner.

All tuneable constants are defined here so no magic numbers are scattered
throughout the codebase.  Runtime secrets (API keys) are read from
environment variables so they are never hard-coded.
"""

import os
from typing import List

from dotenv import load_dotenv

# Load .env file so ODDS_API_KEY is available even without setting it manually
load_dotenv()

# ---------------------------------------------------------------------------
# API credentials
# ---------------------------------------------------------------------------
ODDS_API_KEY: str = os.getenv("ODDS_API_KEY", "")
ODDS_API_BASE_URL: str = "https://api.the-odds-api.com/v4"

# ---------------------------------------------------------------------------
# HTTP client settings
# ---------------------------------------------------------------------------
REQUEST_TIMEOUT: int = 10          # seconds per individual request
MAX_CONCURRENT_REQUESTS: int = 10  # semaphore cap for aiohttp connections

# ---------------------------------------------------------------------------
# Leagues to scan (The Odds API sport keys)
# ---------------------------------------------------------------------------
FOOTBALL_SPORTS: List[str] = [
    # Top European leagues (off-season May–Jul, active Aug–May)
    "soccer_epl",
    "soccer_spain_la_liga",
    "soccer_germany_bundesliga",
    "soccer_italy_serie_a",
    "soccer_france_ligue_one",
    "soccer_uefa_champs_league",
    # Currently active leagues
    "soccer_fifa_world_cup",
    "soccer_conmebol_copa_libertadores",
    "soccer_conmebol_copa_sudamericana",
    "soccer_brazil_campeonato",
]

MARKETS: List[str] = ["h2h"]  # head-to-head: win / draw / lose
REGIONS: str = "eu"            # European bookmaker region

# ---------------------------------------------------------------------------
# Arbitrage thresholds
# ---------------------------------------------------------------------------
MIN_PROFIT_THRESHOLD: float = 0.005   # 0.5 % — ignore noise below this
