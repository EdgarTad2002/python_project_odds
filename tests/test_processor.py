"""
Tests for source/processor.py — data normalisation and memory management.

Test design rationale
----------------------
• @pytest.mark.parametrize is used for data-driven tests so a single
  assertion function covers the normal path, boundary values, and
  edge cases without code duplication.

• The best-odds test checks a concrete numerical claim (Unibet's 2.2 beats
  Bet365's 2.1 for Arsenal) so a regression would be immediately obvious.

• The memory-optimisation test quantifies the benefit: verifying that the
  downcast produces float32 columns confirms the stated ~50 % RAM saving.
"""

import numpy as np
import pandas as pd
import pytest

from source.processor import (
    clean_odds_data,
    extract_best_odds,
    normalize_odds_to_dataframe,
)


# ---------------------------------------------------------------------------
# normalize_odds_to_dataframe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_matches, expected_row_count",
    [
        pytest.param([], 0, id="empty_input"),
        pytest.param("single_match", 6, id="single_match_2_bookmakers_3_outcomes"),
        pytest.param("triple_match", 18, id="three_identical_matches"),
    ],
)
def test_normalize_row_count(raw_matches, expected_row_count, sample_raw_match):
    """
    normalize_odds_to_dataframe should produce one row per (bookmaker × outcome).

    Covers: empty input, a single match, and multiple matches.
    """
    if raw_matches == "single_match":
        raw_matches = [sample_raw_match]
    elif raw_matches == "triple_match":
        raw_matches = [sample_raw_match] * 3

    df = normalize_odds_to_dataframe(raw_matches)
    assert len(df) == expected_row_count


def test_normalize_returns_float32_price(sample_raw_match):
    """
    Memory optimisation: price column must be float32 after normalisation,
    not the default float64, halving the memory footprint for that column.
    """
    df = normalize_odds_to_dataframe([sample_raw_match])
    assert df["price"].dtype == np.float32, (
        "price should be downcast to float32 to halve memory usage"
    )


def test_normalize_outcome_columns_are_categorical(sample_raw_match):
    """
    Low-cardinality string columns should be stored as Categorical to
    avoid repeated Python str objects in memory.
    """
    df = normalize_odds_to_dataframe([sample_raw_match])
    assert str(df["sport_key"].dtype) == "category"
    assert str(df["outcome_name"].dtype) == "category"


# ---------------------------------------------------------------------------
# clean_odds_data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "price, should_survive",
    [
        pytest.param(1.5, True, id="valid_price_1.5"),
        pytest.param(100.0, True, id="valid_high_price_100"),
        pytest.param(1.0, False, id="boundary_price_exactly_1"),
        pytest.param(0.5, False, id="invalid_price_below_1"),
        pytest.param(-2.0, False, id="negative_price"),
    ],
)
def test_clean_odds_filters_prices(price, should_survive):
    """
    clean_odds_data must drop rows whose price is ≤ 1.0.

    A decimal odd of ≤ 1.0 is mathematically nonsensical (implies the
    bookmaker pays back less than the stake or nothing at all) and would
    corrupt the arbitrage margin formula.
    """
    df = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "bookmaker_key": "bet365",
                "bookmaker_title": "Bet365",
                "outcome_name": "Home",
                "price": price,
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "sport_key": "soccer_epl",
                "sport_title": "EPL",
                "commence_time": None,
                "last_update": None,
            }
        ]
    )
    result = clean_odds_data(df)
    assert (len(result) == 1) == should_survive


def test_clean_odds_deduplicates_on_bookmaker_outcome(sample_raw_match):
    """
    Duplicate (match_id, bookmaker_key, outcome_name) rows should be
    collapsed to one, keeping only the last (most recent) entry.
    """
    df = normalize_odds_to_dataframe([sample_raw_match, sample_raw_match])
    cleaned = clean_odds_data(df)
    # Each match has 2 bookmakers × 3 outcomes = 6 unique combos.
    # With two identical copies we should still get 6 rows after dedup.
    assert len(cleaned) == 6


# ---------------------------------------------------------------------------
# extract_best_odds
# ---------------------------------------------------------------------------


def test_extract_best_odds_selects_highest_price(sample_raw_match):
    """
    extract_best_odds should select the bookmaker offering the highest
    price for each outcome.

    Arsenal: Bet365=2.1, Unibet=2.2 → best should be 2.2 (Unibet).
    Draw:    Bet365=3.2, Unibet=3.1 → best should be 3.2 (Bet365).
    Chelsea: Bet365=3.5, Unibet=3.4 → best should be 3.5 (Bet365).
    """
    df = normalize_odds_to_dataframe([sample_raw_match])
    df = clean_odds_data(df)
    best = extract_best_odds(df)

    arsenal_row = best[best["outcome_name"].astype(str) == "Arsenal"]
    assert not arsenal_row.empty
    assert float(arsenal_row["best_price"].iloc[0]) == pytest.approx(2.2, rel=1e-3)

    draw_row = best[best["outcome_name"].astype(str) == "Draw"]
    assert float(draw_row["best_price"].iloc[0]) == pytest.approx(3.2, rel=1e-3)


def test_extract_best_odds_empty_input():
    """extract_best_odds on an empty DataFrame must return an empty DataFrame."""
    result = extract_best_odds(pd.DataFrame())
    assert result.empty
