"""
News Event Filter — Block trading around high-impact economic events.

Uses a static weekly schedule + optional API fetch from financialmodelingprep.com (free tier).
Falls back to hardcoded recurring events if API unavailable.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from loguru import logger

from ..config import get_settings, DATA_DIR

NEWS_CACHE_FILE = DATA_DIR / "news_schedule.json"

# Recurring high-impact events (day_of_week, hour_utc, currency, event_name)
# These are approximate — actual times vary but this covers the window
RECURRING_EVENTS = [
    # US events
    (4, 13, "USD", "NFP / Employment"),           # First Friday, 13:30 UTC
    (2, 19, "USD", "FOMC Rate Decision"),         # Wednesday, varies
    (1, 13, "USD", "CPI"),                        # Tuesday, 13:30 UTC
    (3, 13, "USD", "Retail Sales"),               # Thursday, 13:30 UTC
    (3, 13, "USD", "GDP"),                        # Thursday, 13:30 UTC
    # EUR events
    (3, 12, "EUR", "ECB Rate Decision"),          # Thursday, 12:45 UTC
    (0, 9, "EUR", "PMI"),                         # Monday, 9:00 UTC
    # GBP events
    (3, 12, "GBP", "BOE Rate Decision"),          # Thursday, 12:00 UTC
    # JPY events
    (4, 0, "JPY", "BOJ Rate Decision"),           # Friday, varies
    # AUD events
    (1, 3, "AUD", "RBA Rate Decision"),           # Tuesday, 3:30 UTC
    # CAD events
    (2, 14, "CAD", "BOC Rate Decision"),          # Wednesday, 14:00 UTC
    # NZD events
    (2, 1, "NZD", "RBNZ Rate Decision"),          # Wednesday, 1:00 UTC
    # CHF events
    (3, 8, "CHF", "SNB Rate Decision"),           # Thursday, 8:30 UTC
]

# Currency → affected pairs mapping
CURRENCY_PAIRS: Dict[str, List[str]] = {
    "USD": ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURJPY", "GBPJPY", "XAUUSD"],
    "EUR": ["EURUSD", "EURGBP", "EURAUD", "EURJPY"],
    "GBP": ["GBPUSD", "EURGBP", "GBPJPY"],
    "JPY": ["USDJPY", "EURJPY", "GBPJPY"],
    "AUD": ["AUDUSD", "AUDNZD", "EURAUD"],
    "CAD": ["USDCAD"],
    "NZD": ["NZDUSD", "AUDNZD"],
    "CHF": ["USDCHF"],
}


class NewsFilter:
    def __init__(self):
        self.settings = get_settings()
        self._cache: List[Dict] = []
        self._cache_loaded_at: Optional[datetime] = None
        self._load_cache()

    def _load_cache(self):
        """Load cached news schedule from disk."""
        if NEWS_CACHE_FILE.exists():
            try:
                with open(NEWS_CACHE_FILE, "r") as f:
                    data = json.load(f)
                self._cache = data.get("events", [])
                loaded = data.get("fetched_at")
                if loaded:
                    self._cache_loaded_at = datetime.fromisoformat(loaded)
            except Exception as e:
                logger.warning(f"[news_filter] Failed to load cache: {e}")

    def _save_cache(self):
        """Save news schedule to disk."""
        try:
            data = {
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "events": self._cache
            }
            with open(NEWS_CACHE_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"[news_filter] Failed to save cache: {e}")

    async def refresh_schedule(self):
        """Fetch news schedule from API or use recurring fallback."""
        settings = get_settings()
        if not settings.ENABLE_NEWS_FILTER:
            return

        # Try FMP API (free tier: 250 calls/day)
        try:
            import httpx
            api_key = getattr(settings, 'FMP_API_KEY', '')
            if api_key:
                async with httpx.AsyncClient(timeout=10) as client:
                    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                    end = (datetime.now(timezone.utc) + timedelta(days=7)).strftime("%Y-%m-%d")
                    url = f"https://financialmodelingprep.com/api/v3/economic_calendar?from={today}&to={end}&apikey={api_key}"
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        events = resp.json()
                        self._cache = [
                            {
                                "date": e.get("date"),
                                "currency": e.get("currency", ""),
                                "event": e.get("event", ""),
                                "impact": e.get("impact", "Low"),
                            }
                            for e in events
                            if e.get("impact", "").lower() == "high"
                        ]
                        self._cache_loaded_at = datetime.now(timezone.utc)
                        self._save_cache()
                        logger.info(f"[news_filter] Fetched {len(self._cache)} high-impact events from API")
                        return
        except Exception as e:
            logger.debug(f"[news_filter] API fetch failed: {e}, using recurring schedule")

        # Fallback: generate from recurring events for next 7 days
        self._generate_recurring_schedule()

    def _generate_recurring_schedule(self):
        """Generate news schedule from hardcoded recurring events."""
        now = datetime.now(timezone.utc)
        events = []
        for day_offset in range(7):
            check_date = now + timedelta(days=day_offset)
            for dow, hour, currency, event_name in RECURRING_EVENTS:
                if check_date.weekday() == dow:
                    event_time = check_date.replace(hour=hour, minute=30, second=0, microsecond=0)
                    events.append({
                        "date": event_time.isoformat(),
                        "currency": currency,
                        "event": event_name,
                        "impact": "High",
                    })
        self._cache = events
        self._cache_loaded_at = now
        self._save_cache()
        logger.info(f"[news_filter] Generated {len(events)} recurring events for next 7 days")

    def is_blocked(self, pair: str) -> Tuple[bool, Optional[str]]:
        """Check if a pair is blocked due to upcoming/recent news.

        Returns:
            (is_blocked, reason) — reason is None if not blocked
        """
        settings = get_settings()
        if not settings.ENABLE_NEWS_FILTER:
            return False, None

        now = datetime.now(timezone.utc)
        before_minutes = settings.NEWS_BLOCK_MINUTES_BEFORE
        after_minutes = settings.NEWS_BLOCK_MINUTES_AFTER

        pair_upper = pair.upper().replace("/", "")

        for event in self._cache:
            try:
                event_time = datetime.fromisoformat(event["date"])
                if event_time.tzinfo is None:
                    event_time = event_time.replace(tzinfo=timezone.utc)
            except Exception:
                continue

            currency = event.get("currency", "")
            affected_pairs = CURRENCY_PAIRS.get(currency, [])

            if pair_upper not in affected_pairs:
                continue

            window_start = event_time - timedelta(minutes=before_minutes)
            window_end = event_time + timedelta(minutes=after_minutes)

            if window_start <= now <= window_end:
                event_name = event.get("event", "Unknown")
                minutes_to = int((event_time - now).total_seconds() / 60)
                if minutes_to > 0:
                    reason = f"News: {event_name} ({currency}) in {minutes_to}min"
                else:
                    reason = f"News: {event_name} ({currency}) {abs(minutes_to)}min ago"
                return True, reason

        return False, None

    def get_upcoming_events(self, hours: int = 24) -> List[Dict]:
        """Get upcoming high-impact events within N hours."""
        now = datetime.now(timezone.utc)
        cutoff = now + timedelta(hours=hours)
        upcoming = []
        for event in self._cache:
            try:
                event_time = datetime.fromisoformat(event["date"])
                if event_time.tzinfo is None:
                    event_time = event_time.replace(tzinfo=timezone.utc)
                if now <= event_time <= cutoff:
                    upcoming.append(event)
            except Exception:
                continue
        return upcoming


# Singleton
_news_filter: Optional[NewsFilter] = None

def get_news_filter() -> NewsFilter:
    global _news_filter
    if _news_filter is None:
        _news_filter = NewsFilter()
    return _news_filter
