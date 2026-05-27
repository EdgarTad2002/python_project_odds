"""
Pydantic data models for the Football Odds Arbitrage Scanner.

All API request / response shapes are validated here, ensuring that
malformed data never reaches the analysis layer or the HTTP consumer.
"""

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class OddsOutcome(BaseModel):
    """A single betting outcome (e.g. 'Arsenal wins') with its decimal price."""

    name: str
    price: float = Field(gt=1.0, description="Decimal odds; must be strictly greater than 1")


class BookmakerOdds(BaseModel):
    """Odds offered by one bookmaker for all outcomes of a match."""

    bookmaker_key: str
    bookmaker_title: str
    last_update: Optional[datetime] = None
    outcomes: List[OddsOutcome]


class MatchOdds(BaseModel):
    """Complete odds data for a single football match across all bookmakers."""

    match_id: str
    sport_key: str
    sport_title: str
    commence_time: Optional[datetime] = None
    home_team: str
    away_team: str
    bookmakers: List[BookmakerOdds]


class ArbitrageOpportunity(BaseModel):
    """
    A detected arbitrage opportunity with full profit and stake calculations.

    arbitrage_margin > 0 means a risk-free profit is available by
    distributing a stake across the listed bookmakers at optimal_stakes.
    """

    match_id: str
    home_team: str
    away_team: str
    sport: str
    commence_time: Optional[datetime] = None
    arbitrage_margin: float = Field(
        description="Profit margin as a decimal — e.g. 0.02 means 2 % guaranteed profit"
    )
    profit_percentage: float = Field(
        description="Same margin expressed as a percentage (arbitrage_margin × 100)"
    )
    best_odds: Dict[str, float] = Field(
        description="Best available decimal odds per outcome across all bookmakers"
    )
    optimal_stakes: Dict[str, float] = Field(
        description="How to split a £100 total stake to guarantee equal returns"
    )
    bookmakers_used: List[str] = Field(
        description="Bookmakers that provide the best price for each outcome"
    )
    z_score: Optional[float] = Field(
        default=None,
        description="Standard deviations above the mean profit among all opportunities found",
    )


class ScanMetrics(BaseModel):
    """Aggregate statistics produced by a single arbitrage scan run."""

    total_matches_scanned: int
    total_opportunities_found: int
    avg_profit_percentage: Optional[float] = None
    max_profit_percentage: Optional[float] = None
    sports_scanned: List[str]
    scan_duration_seconds: float


class ArbitrageScanResult(BaseModel):
    """Top-level response envelope returned by the /api/arbitrage endpoint."""

    scan_timestamp: datetime
    opportunities: List[ArbitrageOpportunity]
    metrics: ScanMetrics
    demo_mode: bool = False
