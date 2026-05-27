"""
Synthetic demo-data generator for the Football Odds Arbitrage Scanner.

Produces realistic-looking match odds in The Odds API JSON format,
with a configurable number of matches deliberately seeded with arbitrage
so the full pipeline can be demonstrated without a live API key.
"""

import random
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

_BOOKMAKERS: List[Tuple[str, str]] = [
    ("bet365", "Bet365"),
    ("betfair", "Betfair"),
    ("unibet", "Unibet"),
    ("draftkings", "DraftKings"),
    ("williamhill", "William Hill"),
    ("paddypower", "Paddy Power"),
    ("betway", "Betway"),
    ("bwin", "Bwin"),
]

_MATCHES: List[Tuple[str, str, str, str]] = [
    ("soccer_epl", "Premier League", "Arsenal", "Chelsea"),
    ("soccer_epl", "Premier League", "Manchester City", "Liverpool"),
    ("soccer_spain_la_liga", "La Liga", "Real Madrid", "Barcelona"),
    ("soccer_spain_la_liga", "La Liga", "Atletico Madrid", "Sevilla"),
    ("soccer_germany_bundesliga", "Bundesliga", "Bayern Munich", "Borussia Dortmund"),
    ("soccer_germany_bundesliga", "Bundesliga", "RB Leipzig", "Bayer Leverkusen"),
    ("soccer_italy_serie_a", "Serie A", "Juventus", "AC Milan"),
    ("soccer_france_ligue_one", "Ligue 1", "Paris Saint-Germain", "Olympique Lyon"),
    ("soccer_uefa_champs_league", "Champions League", "Inter Milan", "Porto"),
    ("soccer_uefa_champs_league", "Champions League", "Borussia Dortmund", "Real Madrid"),
]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _build_bookmaker_entry(
    bk_key: str,
    bk_title: str,
    home: str,
    away: str,
    home_price: float,
    draw_price: float,
    away_price: float,
) -> Dict[str, Any]:
    """Assemble one bookmaker node in The Odds API format."""
    return {
        "key": bk_key,
        "title": bk_title,
        "last_update": datetime.now(timezone.utc).isoformat(),
        "markets": [
            {
                "key": "h2h",
                "outcomes": [
                    {"name": home, "price": home_price},
                    {"name": "Draw", "price": draw_price},
                    {"name": away, "price": away_price},
                ],
            }
        ],
    }


def _generate_match_odds(
    match_id: str,
    sport_key: str,
    sport_title: str,
    home: str,
    away: str,
    inject_arbitrage: bool,
    rng: random.Random,
) -> Dict[str, Any]:
    """
    Build a full match node with synthetic odds for 5–7 random bookmakers.

    When inject_arbitrage is True, each bookmaker specialises in one outcome
    (offering a ~10 % premium on it), which guarantees that the best odds
    across bookmakers sum to an arbitrage margin of roughly 3–12 %.

    Args:
        match_id: Unique identifier for the match.
        sport_key: The Odds API sport key.
        sport_title: Human-readable league name.
        home: Home team name.
        away: Away team name.
        inject_arbitrage: Whether to inflate odds to create a detectable arb.
        rng: Seeded Random instance for reproducibility.

    Returns:
        Dict in The Odds API /odds response format.
    """
    # Realistic base odds: home slight favourite
    base_home = round(rng.uniform(1.6, 3.5), 2)
    base_draw = round(rng.uniform(3.0, 4.2), 2)
    base_away = round(rng.uniform(2.0, 5.0), 2)
    base_prices = [base_home, base_draw, base_away]
    outcomes_order = [home, "Draw", away]

    bookmakers_sample = rng.sample(_BOOKMAKERS, k=rng.randint(5, 7))
    bookmaker_list = []

    for bm_idx, (bk_key, bk_title) in enumerate(bookmakers_sample):
        if inject_arbitrage:
            # Bookmaker bm_idx specialises in outcome (bm_idx % 3),
            # offering a 9–13 % premium on it and a slight haircut on others.
            prices = []
            for o_idx, base in enumerate(base_prices):
                if o_idx == bm_idx % 3:
                    multiplier = rng.uniform(1.09, 1.13)
                else:
                    multiplier = rng.uniform(0.94, 0.99)
                prices.append(round(base * multiplier, 2))
        else:
            # Normal competitive market: small variance around base
            prices = [round(p * rng.uniform(0.97, 1.03), 2) for p in base_prices]

        bookmaker_list.append(
            _build_bookmaker_entry(bk_key, bk_title, home, away, *prices)
        )

    return {
        "id": match_id,
        "sport_key": sport_key,
        "sport_title": sport_title,
        "commence_time": (
            datetime.now(timezone.utc) + timedelta(days=rng.randint(1, 7))
        ).isoformat(),
        "home_team": home,
        "away_team": away,
        "bookmakers": bookmaker_list,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_demo_odds(num_arbitrage_matches: int = 3) -> List[Dict[str, Any]]:
    """
    Generate a full set of synthetic football match odds for demo / testing.

    A fixed random seed (42) guarantees identical output on every call,
    making the demo reproducible during presentations.

    Args:
        num_arbitrage_matches: How many matches to seed with detectable
            arbitrage (capped at the total number of available matches).

    Returns:
        List of match dicts in The Odds API /v4/sports/{sport}/odds format.
    """
    rng = random.Random(42)
    arb_indices = set(
        rng.sample(range(len(_MATCHES)), k=min(num_arbitrage_matches, len(_MATCHES)))
    )
    matches = []
    for i, (sport_key, sport_title, home, away) in enumerate(_MATCHES):
        match_id = f"demo_{sport_key}_{i:03d}"
        matches.append(
            _generate_match_odds(
                match_id=match_id,
                sport_key=sport_key,
                sport_title=sport_title,
                home=home,
                away=away,
                inject_arbitrage=(i in arb_indices),
                rng=rng,
            )
        )
    return matches
