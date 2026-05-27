"""
Statistical analysis engine for detecting football odds arbitrage.

Arbitrage mathematics
----------------------
Given decimal odds o_1, o_2, … o_n for the n mutually-exclusive outcomes
of a match, an arbitrage opportunity exists when:

    Σ (1 / o_i)  <  1

The guaranteed profit margin on a total stake S is:

    margin = 1 − Σ (1 / o_i)

To realise the profit, the optimal stake on outcome i is:

    stake_i = S / (o_i × Σ (1 / o_j))

This guarantees that every possible return equals  S / Σ (1 / o_j)  > S.

Statistical enrichment (scipy)
-------------------------------
After collecting all opportunities in a scan, scipy.stats.zscore is used
to compute how many standard deviations each opportunity's profit sits
above the mean.  A high z-score flags statistically exceptional mispricings
that warrant immediate attention.
"""

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from source.config import MIN_PROFIT_THRESHOLD

logger = logging.getLogger(__name__)


def calculate_arbitrage_margin(prices: List[float]) -> float:
    """
    Compute the arbitrage margin for a set of mutually-exclusive outcome prices.

    Args:
        prices: Decimal odds for each outcome of one match.  All values must
            be strictly greater than 1.0; any value ≤ 1.0 is considered
            invalid and causes the function to return -1.0.

    Returns:
        Arbitrage margin as a float:
            > 0  → risk-free profit available
              0  → break-even (no profit, no loss)
            < 0  → bookmaker holds a margin (normal market)
           -1.0  → invalid input (at least one price ≤ 1.0 or list empty)
    """
    if not prices or any(p <= 1.0 for p in prices):
        return -1.0

    inverse_sum = sum(1.0 / p for p in prices)
    return float(1.0 - inverse_sum)


def calculate_optimal_stakes(
    outcome_prices: Dict[str, float],
    total_stake: float = 100.0,
) -> Dict[str, float]:
    """
    Compute the stake to place on each outcome for a guaranteed equal return.

    The algorithm derives a common target return R then back-calculates
    each individual stake as R / price_i.  The last stake absorbs any
    floating-point rounding residual so that stakes always sum exactly
    to total_stake.

    Args:
        outcome_prices: Mapping of outcome name → best decimal odds.
        total_stake: Total budget to distribute (default £100).

    Returns:
        Mapping of outcome name → recommended stake (rounded to 2 d.p.).
        Returns an empty dict if outcome_prices is empty.
    """
    if not outcome_prices:
        return {}

    inverse_sum = sum(1.0 / p for p in outcome_prices.values())
    if inverse_sum == 0:
        return {}

    stakes: Dict[str, float] = {}
    cumulative = 0.0
    items = list(outcome_prices.items())

    for i, (outcome, price) in enumerate(items):
        if i < len(items) - 1:
            stake = round(total_stake / (price * inverse_sum), 2)
            stakes[outcome] = stake
            cumulative += stake
        else:
            # Last stake: assign remainder to avoid floating-point drift
            stakes[outcome] = round(total_stake - cumulative, 2)

    return stakes


def detect_arbitrage_opportunities(best_odds_df: pd.DataFrame) -> pd.DataFrame:
    """
    Scan the best-odds DataFrame and return every match with a positive margin.

    For each match, the function collects the best price per outcome,
    calls calculate_arbitrage_margin, and retains the match only when
    the margin exceeds MIN_PROFIT_THRESHOLD.

    Args:
        best_odds_df: DataFrame produced by processor.extract_best_odds.
            Expected columns: match_id, home_team, away_team, sport_key,
            sport_title, commence_time, outcome_name, best_price,
            best_bookmaker_title.

    Returns:
        DataFrame with one row per arbitrage opportunity containing:
            match_id, home_team, away_team, sport_key, sport_title,
            commence_time, arbitrage_margin, profit_percentage,
            outcome_prices (dict), bookmakers_used (list).
        Returns an empty DataFrame when no opportunities are found.
    """
    if best_odds_df.empty:
        return pd.DataFrame()

    records = []
    for match_id, group in best_odds_df.groupby("match_id"):
        prices = group["best_price"].astype(float).tolist()
        margin = calculate_arbitrage_margin(prices)

        if margin < MIN_PROFIT_THRESHOLD:
            continue

        outcome_names = group["outcome_name"].astype(str).tolist()
        bookmakers = group["best_bookmaker_title"].astype(str).tolist()

        records.append(
            {
                "match_id": str(match_id),
                "home_team": str(group["home_team"].iloc[0]),
                "away_team": str(group["away_team"].iloc[0]),
                "sport_key": str(group["sport_key"].iloc[0]),
                "sport_title": str(group["sport_title"].iloc[0]),
                "commence_time": group["commence_time"].iloc[0],
                "arbitrage_margin": margin,
                "profit_percentage": round(margin * 100, 4),
                "outcome_prices": dict(zip(outcome_names, prices)),
                "bookmakers_used": bookmakers,
            }
        )

    if not records:
        logger.info("No arbitrage opportunities found above threshold %.1f %%",
                    MIN_PROFIT_THRESHOLD * 100)
        return pd.DataFrame()

    result_df = pd.DataFrame(records)
    result_df = result_df.sort_values("profit_percentage", ascending=False).reset_index(drop=True)
    logger.info("Detected %d arbitrage opportunities", len(result_df))
    return result_df


def enrich_with_z_scores(opportunities_df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach a scipy z-score to each opportunity's profit_percentage.

    The z-score measures how many standard deviations a given profit sits
    above the mean profit across all opportunities found in this scan.
    A high z-score ( > 2 ) flags statistically exceptional mispricings.

    When fewer than two opportunities exist the z-score is set to 0.0
    (a single sample has no meaningful standard deviation).

    Args:
        opportunities_df: DataFrame from detect_arbitrage_opportunities.

    Returns:
        Copy of the input DataFrame with an additional float 'z_score' column.
    """
    df = opportunities_df.copy()

    if len(df) < 2:
        df["z_score"] = 0.0
        return df

    z_values = stats.zscore(df["profit_percentage"].astype(float))
    df["z_score"] = np.round(z_values, 4)
    return df
