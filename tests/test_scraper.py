"""
Tests for source/scraper.py — async HTTP fetching with mocked network calls.

Test design rationale
----------------------
• unittest.mock is used exclusively so tests run instantly without any
  real network traffic.  This is a pure unit test: we verify our code's
  behaviour, not The Odds API's availability.

• MockResponse is a minimal async context-manager stub that replaces
  aiohttp.ClientSession.get(...) and controls the HTTP status + JSON body.

• fetch_all_football_odds is tested at two levels:
    1. It correctly aggregates results from a mocked fetch_odds_for_sport.
    2. It degrades gracefully when some leagues return None (simulating
       partial network failures).

• fetch_odds_for_sport is tested against the three key HTTP statuses:
    200 → returns parsed JSON list
    401 → returns None (bad API key)
    422 → returns [] (no fixtures available)
"""

import asyncio
from typing import Any, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from source.scraper import fetch_all_football_odds, fetch_odds_for_sport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MOCK_MATCH = {
    "id": "mock_001",
    "sport_key": "soccer_epl",
    "sport_title": "Premier League",
    "home_team": "Arsenal",
    "away_team": "Chelsea",
    "commence_time": "2026-05-25T15:00:00Z",
    "bookmakers": [],
}


class _MockResponse:
    """
    Minimal async context-manager stub for aiohttp.ClientSession.get().

    Replaces the full aiohttp response cycle so tests never open a socket.
    """

    def __init__(self, data: Any, status: int = 200) -> None:
        self.status = status
        self._data = data

    async def json(self) -> Any:
        return self._data

    async def __aenter__(self) -> "_MockResponse":
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass


# ---------------------------------------------------------------------------
# fetch_odds_for_sport
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_odds_for_sport_returns_data_on_200():
    """
    On HTTP 200, fetch_odds_for_sport should return the parsed JSON list.

    The mock bypasses the real network; we test that our code reads the
    status, calls .json(), and returns the result untouched.
    """
    mock_session = MagicMock()
    mock_session.get.return_value = _MockResponse([_MOCK_MATCH], status=200)
    semaphore = asyncio.Semaphore(1)

    result = await fetch_odds_for_sport(mock_session, "soccer_epl", "valid_key", semaphore)

    assert result == [_MOCK_MATCH]


@pytest.mark.asyncio
async def test_fetch_odds_for_sport_returns_none_on_401():
    """
    On HTTP 401 (invalid API key), the function must return None so the
    caller knows authentication failed rather than seeing an empty list.
    """
    mock_session = MagicMock()
    mock_session.get.return_value = _MockResponse(None, status=401)
    semaphore = asyncio.Semaphore(1)

    result = await fetch_odds_for_sport(mock_session, "soccer_epl", "bad_key", semaphore)

    assert result is None


@pytest.mark.asyncio
async def test_fetch_odds_for_sport_returns_empty_list_on_422():
    """
    HTTP 422 signals no upcoming fixtures for the sport.
    The function must return [] (not None) so the caller can distinguish
    'no games scheduled' from 'request failed'.
    """
    mock_session = MagicMock()
    mock_session.get.return_value = _MockResponse(None, status=422)
    semaphore = asyncio.Semaphore(1)

    result = await fetch_odds_for_sport(mock_session, "soccer_epl", "valid_key", semaphore)

    assert result == []


@pytest.mark.asyncio
async def test_fetch_odds_for_sport_returns_none_on_timeout():
    """
    A network timeout (asyncio.TimeoutError) must be caught and return None
    rather than propagating the exception up to the caller.
    """
    mock_session = MagicMock()
    mock_session.get.side_effect = asyncio.TimeoutError()

    semaphore = asyncio.Semaphore(1)
    result = await fetch_odds_for_sport(mock_session, "soccer_epl", "key", semaphore)

    assert result is None


# ---------------------------------------------------------------------------
# fetch_all_football_odds
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_all_football_odds_aggregates_all_leagues():
    """
    fetch_all_football_odds must call fetch_odds_for_sport once per sport
    and flatten all returned matches into a single list.
    """
    with patch(
        "source.scraper.fetch_odds_for_sport", new_callable=AsyncMock
    ) as mock_fetch:
        mock_fetch.return_value = [_MOCK_MATCH]

        result = await fetch_all_football_odds(
            api_key="test_key",
            sports=["soccer_epl", "soccer_spain_la_liga"],
        )

        assert mock_fetch.call_count == 2
        assert len(result) == 2  # one match per league


@pytest.mark.asyncio
async def test_fetch_all_football_odds_handles_partial_failure():
    """
    When some leagues return None (network error), the remaining results
    should still be aggregated and the failed leagues silently skipped.

    This test proves the pipeline is resilient: one bad league does not
    invalidate the entire scan.
    """

    async def selective_fetch(session, sport, api_key, semaphore):
        if sport == "soccer_epl":
            return [_MOCK_MATCH]
        return None  # simulate failure for all other sports

    with patch("source.scraper.fetch_odds_for_sport", side_effect=selective_fetch):
        result = await fetch_all_football_odds(
            api_key="test_key",
            sports=["soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga"],
        )

    assert len(result) == 1  # only EPL match survived


@pytest.mark.asyncio
async def test_fetch_all_football_odds_returns_empty_when_all_fail():
    """
    If every league fetch fails, the result must be an empty list, not None
    or an exception.
    """
    with patch(
        "source.scraper.fetch_odds_for_sport", new_callable=AsyncMock
    ) as mock_fetch:
        mock_fetch.return_value = None

        result = await fetch_all_football_odds(
            api_key="test_key",
            sports=["soccer_epl", "soccer_spain_la_liga"],
        )

    assert result == []
