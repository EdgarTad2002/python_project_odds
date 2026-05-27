"""
Async web scraper for fetching live football odds from The Odds API.

Concurrency strategy — asyncio + aiohttp
-----------------------------------------
Fetching odds is a classic I/O-bound workload: each HTTP round-trip
spends ~95 % of its time waiting on the network.  The Python GIL is
*released* during I/O waits, so threading would work, but asyncio is
preferable because:

  • A single OS thread handles all coroutines → no thread-creation
    overhead or context-switch cost even at 100+ concurrent requests.
  • asyncio.Semaphore gives fine-grained back-pressure without locks.
  • aiohttp's connection pool (TCPConnector) reuses TCP sockets across
    requests to the same host, cutting latency further.

Multiprocessing would add overhead here because the bottleneck is not
CPU computation but waiting for bytes to arrive from the network.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

import aiohttp

from source.config import (
    FOOTBALL_SPORTS,
    MARKETS,
    MAX_CONCURRENT_REQUESTS,
    ODDS_API_BASE_URL,
    ODDS_API_KEY,
    REGIONS,
    REQUEST_TIMEOUT,
)

logger = logging.getLogger(__name__)


async def fetch_odds_for_sport(
    session: aiohttp.ClientSession,
    sport_key: str,
    api_key: str,
    semaphore: asyncio.Semaphore,
) -> Optional[List[Dict[str, Any]]]:
    """
    Fetch head-to-head odds for one football league from The Odds API.

    The function acquires the shared semaphore before opening the connection,
    capping total simultaneous outbound requests at MAX_CONCURRENT_REQUESTS
    regardless of how many coroutines are scheduled.

    Args:
        session: Shared aiohttp client session (reuses the TCP connection pool).
        sport_key: League identifier accepted by The Odds API (e.g. 'soccer_epl').
        api_key: The Odds API authentication key.
        semaphore: Shared asyncio.Semaphore that limits concurrent HTTP calls.

    Returns:
        Parsed list of match-odds dicts on success, empty list if the league
        has no upcoming fixtures, or None if the request fails.
    """
    url = f"{ODDS_API_BASE_URL}/sports/{sport_key}/odds"
    params = {
        "apiKey": api_key,
        "regions": REGIONS,
        "markets": ",".join(MARKETS),
        "oddsFormat": "decimal",
    }

    async with semaphore:
        try:
            timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
            async with session.get(url, params=params, timeout=timeout) as response:
                if response.status == 200:
                    data: List[Dict[str, Any]] = await response.json()
                    logger.info("Fetched %d matches for %s", len(data), sport_key)
                    return data
                if response.status == 401:
                    logger.error("Invalid or missing API key (sport=%s)", sport_key)
                    return None
                if response.status == 422:
                    logger.warning("No upcoming fixtures for %s", sport_key)
                    return []
                logger.warning("HTTP %d for %s", response.status, sport_key)
                return None

        except asyncio.TimeoutError:
            logger.error("Request timed out for %s", sport_key)
            return None
        except aiohttp.ClientError as exc:
            logger.error("Connection error for %s: %s", sport_key, exc)
            return None


async def fetch_all_football_odds(
    api_key: str = ODDS_API_KEY,
    sports: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Concurrently fetch live odds for every configured football league.

    Launches one coroutine per league via asyncio.gather so all HTTP
    requests are in-flight simultaneously rather than sequentially.
    A shared Semaphore caps the number of live connections, and a
    single TCPConnector with ``limit`` set prevents socket exhaustion.

    Args:
        api_key: The Odds API authentication key (defaults to env var).
        sports: Explicit list of sport keys to query; falls back to
            FOOTBALL_SPORTS from config when omitted.

    Returns:
        Flat list of all match-odds dicts across every requested league.
        Leagues that fail or have no fixtures contribute zero entries.
    """
    target_sports = sports or FOOTBALL_SPORTS
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    all_matches: List[Dict[str, Any]] = []

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT_REQUESTS)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            fetch_odds_for_sport(session, sport, api_key, semaphore)
            for sport in target_sports
        ]
        results = await asyncio.gather(*tasks)

    for result in results:
        if result:
            all_matches.extend(result)

    logger.info("Total matches fetched across all leagues: %d", len(all_matches))
    return all_matches
