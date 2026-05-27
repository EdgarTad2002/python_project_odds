"""
Pandas-based data processing with deliberate memory management.

Memory optimisation strategy
-----------------------------
Raw API responses arrive as deeply-nested JSON, which pandas would
default to storing as float64 and object (Python str) columns.  This
module applies three targeted optimisations:

1. float64 → float32 downcast  (price column only needs ~7 sig. figs.)
   Halves the memory footprint of every numeric column.

2. Low-cardinality string columns → Categorical dtype
   Columns such as sport_key, bookmaker_key, and outcome_name have
   << 50 unique values across millions of rows.  Storing them as
   pandas Categorical replaces repeated string objects with small
   integer codes, cutting memory by up to 80 % for those columns.

3. Early deduplication before any heavy groupby/merge operations,
   so downstream work operates on the smallest possible dataset.
"""

import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Columns that benefit most from Categorical encoding
_CATEGORICAL_COLUMNS = frozenset(
    {
        "sport_key",
        "sport_title",
        "home_team",
        "away_team",
        "bookmaker_key",
        "bookmaker_title",
        "outcome_name",
    }
)


def normalize_odds_to_dataframe(raw_matches: List[dict]) -> pd.DataFrame:
    """
    Flatten the nested JSON odds structure into a tidy, row-per-outcome DataFrame.

    Each row represents one bookmaker's price for one outcome of one match.
    The schema is intentionally denormalised so that downstream groupby
    operations never need a join.

    Args:
        raw_matches: List of match dicts as returned by The Odds API /odds endpoint.
            Each dict contains a 'bookmakers' list → 'markets' list → 'outcomes' list.

    Returns:
        Tidy DataFrame with columns:
            match_id, sport_key, sport_title, home_team, away_team,
            commence_time, bookmaker_key, bookmaker_title, last_update,
            outcome_name, price.
        Returns an empty DataFrame when raw_matches is empty or contains no h2h markets.
    """
    rows = []
    for match in raw_matches:
        match_meta = {
            "match_id": match.get("id", ""),
            "sport_key": match.get("sport_key", ""),
            "sport_title": match.get("sport_title", ""),
            "home_team": match.get("home_team", ""),
            "away_team": match.get("away_team", ""),
            "commence_time": match.get("commence_time"),
        }
        for bookmaker in match.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                for outcome in market.get("outcomes", []):
                    rows.append(
                        {
                            **match_meta,
                            "bookmaker_key": bookmaker.get("key", ""),
                            "bookmaker_title": bookmaker.get("title", ""),
                            "last_update": bookmaker.get("last_update"),
                            "outcome_name": outcome.get("name", ""),
                            "price": float(outcome.get("price", 0.0)),
                        }
                    )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return _downcast_dataframe(df)


def _downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce DataFrame memory usage without changing any values.

    Two passes:
    - Float columns are cast from float64 to float32.
      Odds prices (e.g. 2.35) are accurately representable in 32-bit float.
    - String columns in _CATEGORICAL_COLUMNS are encoded as Categorical.
      This replaces repeated Python str objects with small integer codes.

    Args:
        df: DataFrame to optimise (modified in-place on a copy).

    Returns:
        Memory-optimised DataFrame with identical logical content.
    """
    df = df.copy()

    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype(np.float32)

    for col in df.select_dtypes(include=["object", "str"]).columns:
        if col in _CATEGORICAL_COLUMNS:
            df[col] = df[col].astype("category")

    return df


def clean_odds_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with invalid or stale odds.

    Rules applied:
    - price must be strictly greater than 1.0 (a price ≤ 1 is not a valid
      decimal odd and would corrupt the arbitrage calculation).
    - outcome_name must be non-null and non-empty.
    - Duplicates on (match_id, bookmaker_key, outcome_name) are dropped,
      retaining only the last (most recent) entry.

    Args:
        df: Raw normalised DataFrame from normalize_odds_to_dataframe.

    Returns:
        Cleaned DataFrame, or the original empty DataFrame if nothing remains.
    """
    if df.empty:
        return df

    before = len(df)

    df = df[df["price"] > 1.0].copy()

    outcome_series = df["outcome_name"]
    if hasattr(outcome_series, "cat"):
        outcome_series = outcome_series.astype(str)
    df = df[outcome_series.notna() & (outcome_series != "")].copy()

    df = df.drop_duplicates(
        subset=["match_id", "bookmaker_key", "outcome_name"], keep="last"
    )

    logger.info(
        "clean_odds_data: removed %d invalid rows; %d rows remain",
        before - len(df),
        len(df),
    )
    return df


def extract_best_odds(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each match, find the single best (highest) price per outcome.

    This is the core data reduction step: from N bookmaker rows per outcome
    we select the one maximising the potential payout, which is the price
    used in the arbitrage margin formula.

    Args:
        df: Cleaned odds DataFrame from clean_odds_data.

    Returns:
        DataFrame indexed by (match_id, outcome_name) with columns:
            match_id, home_team, away_team, sport_key, sport_title,
            commence_time, outcome_name, best_price,
            best_bookmaker_key, best_bookmaker_title.
        Returns an empty DataFrame if input is empty.
    """
    if df.empty:
        return df

    # idxmax selects the row index where price is highest per group
    idx = df.groupby(["match_id", "outcome_name"])["price"].idxmax()
    best_df = df.loc[
        idx,
        [
            "match_id",
            "home_team",
            "away_team",
            "sport_key",
            "sport_title",
            "commence_time",
            "outcome_name",
            "price",
            "bookmaker_key",
            "bookmaker_title",
        ],
    ].copy()

    best_df = best_df.rename(
        columns={
            "price": "best_price",
            "bookmaker_key": "best_bookmaker_key",
            "bookmaker_title": "best_bookmaker_title",
        }
    )

    logger.info(
        "extract_best_odds: %d unique (match, outcome) pairs identified",
        len(best_df),
    )
    return best_df
