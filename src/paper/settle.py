"""Settle pending paper signals against Kalshi market results.

Read-only: the client is only asked for ``get_market``. The rules match
src/jobs/track.py: only ``determined``/``finalized`` markets are final (``closed``
just means trading stopped, ``disputed`` can still flip), ``void`` is a refund,
and a missing or non-binary result is never booked.
"""
import logging
from typing import Optional

from src.paper.tracker import get_pending_signals, settle_signal

logger = logging.getLogger(__name__)


async def settle_pending(client, strategy: Optional[str] = None) -> int:
    """Settle every pending signal (only ``strategy``'s when given) whose market is
    final. Returns how many were settled. Per-signal lookup errors are logged and
    skipped, leaving that signal pending."""
    pending = get_pending_signals(strategy)
    settled_count = 0

    for sig in pending:
        try:
            market = await client.get_market(sig["market_id"])
            if not market:
                continue
            # KalshiClient.get_market returns {"market": {...}}; fakes may return the market.
            if isinstance(market.get("market"), dict):
                market = market["market"]

            status = str(market.get("status") or "").strip().lower()
            result = str(market.get("result") or "").strip().lower()

            if status not in ("determined", "finalized"):
                continue

            if result == "void":
                settle_signal(sig["id"], None, void=True)
                logger.info("🏁 Paper signal #%s voided (refund): %s", sig["id"], sig["market_title"])
                settled_count += 1
                continue
            if result not in ("yes", "no"):
                continue  # missing/empty/scalar result: never booked

            settle_signal(sig["id"], 1.0 if result == "yes" else 0.0)
            logger.info("🏁 Paper signal #%s settled (%s): %s", sig["id"], result, sig["market_title"])
            settled_count += 1

        except Exception as e:
            logger.warning("Settlement check failed for %s: %s", sig["market_id"], e)

    return settled_count
