"""
Tests for source/analyzer.py — arbitrage detection and statistical enrichment.

Test design rationale
----------------------
• @pytest.mark.parametrize covers the sign and boundary of
  calculate_arbitrage_margin: profitable, break-even, no-arb, and the
  invalid-input sentinel value.

• The stakes test verifies the mathematical invariant (stakes sum to the
  total budget) independently of the exact odds values.

• The z-score test confirms the statistical enrichment column is added and
  contains finite float values, not NaN.
"""

import pandas as pd
import pytest

from source.analyzer import (
    calculate_arbitrage_margin,
    calculate_optimal_stakes,
    detect_arbitrage_opportunities,
    enrich_with_z_scores,
)


# ---------------------------------------------------------------------------
# calculate_arbitrage_margin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prices, expected_sign",
    [
        pytest.param([3.5, 3.5, 3.5], 1, id="equal_odds_positive_arb"),
        pytest.param([2.0, 2.0], 1, id="two_outcome_equal_arb"),
        pytest.param([2.1, 3.5, 3.2], -1, id="typical_market_no_arb"),
        pytest.param([1.5, 2.5, 4.0], -1, id="favourite_market_no_arb"),
        pytest.param([], -1, id="empty_prices_returns_sentinel"),
        pytest.param([0.5, 2.0, 3.0], -1, id="invalid_price_below_1_returns_sentinel"),
        pytest.param([1.0, 2.0, 3.0], -1, id="boundary_price_exactly_1_returns_sentinel"),
    ],
)
def test_calculate_arbitrage_margin_sign(prices, expected_sign):
    """
    calculate_arbitrage_margin must return a value with the correct sign.

    Positive → risk-free profit.
    Negative (or −1.0 sentinel) → no opportunity or invalid input.
    """
    margin = calculate_arbitrage_margin(prices)
    if expected_sign == 1:
        assert margin >= 0.0, f"Expected positive margin for prices={prices}, got {margin}"
    else:
        assert margin < 0.0, f"Expected negative/sentinel for prices={prices}, got {margin}"


def test_calculate_arbitrage_margin_value_accuracy():
    """
    Verify the margin formula:  1 − Σ(1/price_i).

    For prices [3.0, 3.0, 3.0]:
        Σ(1/3) = 1.0  →  margin = 0.0  (break-even, no profit)
    """
    margin = calculate_arbitrage_margin([3.0, 3.0, 3.0])
    assert margin == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# calculate_optimal_stakes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "outcome_prices, total_stake",
    [
        pytest.param({"Home": 3.5, "Draw": 3.5, "Away": 3.5}, 100.0, id="equal_three_way"),
        pytest.param({"Home": 1.8, "Away": 2.1}, 50.0, id="two_way_market"),
        pytest.param({"Win": 4.0, "Draw": 5.0, "Lose": 3.0}, 200.0, id="asymmetric_three_way"),
    ],
)
def test_optimal_stakes_sum_to_total(outcome_prices, total_stake):
    """
    Stakes must always sum to exactly total_stake (within float rounding).

    This is the key invariant: if you place the recommended stakes across
    all bookmakers, your total outlay equals total_stake regardless of outcome.
    """
    stakes = calculate_optimal_stakes(outcome_prices, total_stake=total_stake)
    assert sum(stakes.values()) == pytest.approx(total_stake, rel=1e-3)


def test_optimal_stakes_empty_input():
    """calculate_optimal_stakes on an empty dict must return an empty dict."""
    assert calculate_optimal_stakes({}) == {}


# ---------------------------------------------------------------------------
# detect_arbitrage_opportunities
# ---------------------------------------------------------------------------


def _make_best_odds_df(
    match_id: str,
    prices: list,
    outcomes: list,
    sport: str = "soccer_epl",
) -> pd.DataFrame:
    """Helper to build the minimal DataFrame expected by detect_arbitrage_opportunities."""
    n = len(prices)
    return pd.DataFrame(
        {
            "match_id": [match_id] * n,
            "home_team": ["Arsenal"] * n,
            "away_team": ["Chelsea"] * n,
            "sport_key": [sport] * n,
            "sport_title": ["Premier League"] * n,
            "commence_time": [None] * n,
            "outcome_name": outcomes,
            "best_price": prices,
            "best_bookmaker_key": ["bk"] * n,
            "best_bookmaker_title": ["Bookmaker"] * n,
        }
    )


def test_detect_arbitrage_finds_known_opportunity():
    """
    detect_arbitrage_opportunities must flag a match with odds [3.5, 3.5, 3.5].

    Σ(1/3.5) × 3 ≈ 0.857  →  margin ≈ 14.3 %  (well above MIN_PROFIT_THRESHOLD).
    """
    df = _make_best_odds_df(
        match_id="m1",
        prices=[3.5, 3.5, 3.5],
        outcomes=["Arsenal", "Draw", "Chelsea"],
    )
    result = detect_arbitrage_opportunities(df)
    assert len(result) == 1
    assert float(result.iloc[0]["arbitrage_margin"]) > 0.0


def test_detect_arbitrage_ignores_normal_market():
    """
    A typical bookmaker market (sum of inverses > 1) must produce no results.
    """
    df = _make_best_odds_df(
        match_id="m2",
        prices=[2.1, 3.5, 3.2],
        outcomes=["Arsenal", "Draw", "Chelsea"],
    )
    result = detect_arbitrage_opportunities(df)
    assert result.empty


def test_detect_arbitrage_empty_input():
    """detect_arbitrage_opportunities on an empty DataFrame must return empty."""
    result = detect_arbitrage_opportunities(pd.DataFrame())
    assert result.empty


# ---------------------------------------------------------------------------
# enrich_with_z_scores
# ---------------------------------------------------------------------------


def test_enrich_z_scores_adds_column():
    """enrich_with_z_scores must add a numeric 'z_score' column."""
    df = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "profit_percentage": [2.0, 5.0, 3.5],
        }
    )
    result = enrich_with_z_scores(df)
    assert "z_score" in result.columns
    assert result["z_score"].notna().all()


def test_enrich_z_scores_single_row_defaults_to_zero():
    """
    With only one opportunity the standard deviation is undefined.
    The function should default z_score to 0.0 rather than NaN.
    """
    df = pd.DataFrame({"match_id": ["m1"], "profit_percentage": [4.0]})
    result = enrich_with_z_scores(df)
    assert float(result["z_score"].iloc[0]) == pytest.approx(0.0)
