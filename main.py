"""
Entry point for the Football Odds Arbitrage Scanner.

Run with:
    python main.py

Or directly via uvicorn for production:
    uvicorn source.api:app --host 0.0.0.0 --port 8000
"""

import logging

import uvicorn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

if __name__ == "__main__":
    uvicorn.run(
        "source.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
