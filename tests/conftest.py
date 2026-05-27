"""
Shared pytest fixtures and configuration.

pytest-asyncio is set to 'auto' mode in pytest.ini so every async test
function is automatically treated as a coroutine without needing an
explicit @pytest.mark.asyncio decorator on each one.
"""

import pytest

# ---------------------------------------------------------------------------
# Reusable sample data fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_raw_match() -> dict:
    """
    One fully-formed match dict in The Odds API /odds response format.

    Two bookmakers (Bet365, Unibet) each offering three outcomes.
    Bet365 has the best price on the Draw (3.2) and Chelsea (3.5).
    Unibet has the best price on Arsenal (2.2).
    """
    return {
        "id": "test_match_001",
        "sport_key": "soccer_epl",
        "sport_title": "Premier League",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "commence_time": "2026-05-25T15:00:00Z",
        "bookmakers": [
            {
                "key": "bet365",
                "title": "Bet365",
                "last_update": "2026-05-21T09:00:00Z",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Arsenal", "price": 2.1},
                            {"name": "Draw", "price": 3.2},
                            {"name": "Chelsea", "price": 3.5},
                        ],
                    }
                ],
            },
            {
                "key": "unibet",
                "title": "Unibet",
                "last_update": "2026-05-21T09:05:00Z",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Arsenal", "price": 2.2},
                            {"name": "Draw", "price": 3.1},
                            {"name": "Chelsea", "price": 3.4},
                        ],
                    }
                ],
            },
        ],
    }
