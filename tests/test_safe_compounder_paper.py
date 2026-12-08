"""Dry-run paper ledger for the Safe Compounder.

A dry run records each paper order in src/paper/tracker.py (strategy
"safe_compounder", with its contract count), never books the same open market
twice, and settles paper trades from Kalshi market results with read-only lookups.
Live runs never touch the ledger. No network, no credentials: the ledger is the
tmp DB conftest points every test at, and clients are recording fakes.
"""
import asyncio
import sqlite3

import pytest

from src.paper import tracker
from src.paper.settle import settle_pending
from src.strategies.safe_compounder import PAPER_STRATEGY
from tests.test_compounder_live_path import FakeClient, _compounder, _opp


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    async def _instant(*a, **k):
        return None
    monkeypatch.setattr("src.strategies.safe_compounder.asyncio.sleep", _instant)


class SettlingClient(FakeClient):
    """FakeClient plus a read-only get_market shaped like KalshiClient's reply."""

    def __init__(self, markets=None, **kw):
        super().__init__(**kw)
        self.markets = markets or {}
        self.market_calls = []

    async def get_market(self, ticker):
        self.market_calls.append(ticker)
        m = self.markets.get(ticker)
        if isinstance(m, Exception):
            raise m
        return {"market": m} if m is not None else {}


def _place(client, opps, dry_run=True, cash=100_000):
    return asyncio.run(_compounder(client, dry_run=dry_run)._place_resting_orders(
        opps, portfolio=cash, cash=cash))


def _ledger():
    return tracker.get_all_signals()


# ---- recording -----------------------------------------------------------------------
def test_dry_run_records_each_paper_order_with_its_size():
    client = FakeClient()
    stats = _place(client, [_opp("KXA", price=0.89), _opp("KXB", price=0.93)])
    rows = sorted(_ledger(), key=lambda r: r["market_id"])
    assert stats["placed"] == 2 and client.placed == []          # nothing sent to Kalshi
    assert [(r["market_id"], r["side"], r["entry_price"], r["contracts"], r["strategy"], r["outcome"])
            for r in rows] == [("KXA", "NO", 0.89, 112, PAPER_STRATEGY, "pending"),
                               ("KXB", "NO", 0.93, 107, PAPER_STRATEGY, "pending")]


def test_an_open_paper_trade_is_not_booked_again_next_cycle():
    client = FakeClient()
    _place(client, [_opp("KXA")])
    again = _place(client, [_opp("KXA"), _opp("KXB")])
    assert again["placed"] == 1 and again["skipped_existing"] == 1
    assert sorted(r["market_id"] for r in _ledger()) == ["KXA", "KXB"]


def test_live_run_never_writes_the_paper_ledger():
    client = FakeClient()
    stats = _place(client, [_opp("KXA")], dry_run=False)
    assert stats["placed"] == 1 and len(client.placed) == 1
    assert _ledger() == []


def test_other_strategies_open_signals_do_not_block_the_compounder():
    tracker.log_signal("KXA", "t", "NO", 0.80, 0.9, "x", strategy="directional")
    stats = _place(FakeClient(), [_opp("KXA")])
    assert stats["placed"] == 1


def test_an_unreadable_ledger_still_runs_the_cycle_without_recording(monkeypatch):
    def boom(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(tracker, "get_pending_signals", boom)
    logged = []
    monkeypatch.setattr(tracker, "log_signal", lambda *a, **k: logged.append(k))
    stats = _place(FakeClient(), [_opp("KXA")])
    assert stats["placed"] == 1 and stats["errors"] == 0 and logged == []


def test_a_failed_write_does_not_stop_the_other_orders(monkeypatch):
    real = tracker.log_signal

    def flaky(**k):
        if k["market_id"] == "KXA":
            raise sqlite3.OperationalError("database is locked")
        return real(**k)
    monkeypatch.setattr(tracker, "log_signal", flaky)
    stats = _place(FakeClient(), [_opp("KXA"), _opp("KXB")])
    assert stats["placed"] == 2 and [r["market_id"] for r in _ledger()] == ["KXB"]


# ---- settlement ----------------------------------------------------------------------
def test_settle_pending_reads_the_wrapped_kalshi_reply_and_books_dollars():
    _place(FakeClient(), [_opp("KXA", price=0.95)])                        # NO x105 @ .95
    client = SettlingClient(markets={"KXA": {"status": "finalized", "result": "no"}})
    assert asyncio.run(settle_pending(client, PAPER_STRATEGY)) == 1
    (r,) = _ledger()
    assert r["outcome"] == "win" and r["pnl"] == pytest.approx(0.05)       # per contract
    s = tracker.get_strategy_summary(PAPER_STRATEGY)
    assert s["wins"] == 1 and s["total_pnl"] == pytest.approx(round(105 * 0.05, 2))
    assert client.placed == []                                             # read-only


def test_a_loss_costs_the_whole_stake():
    _place(FakeClient(), [_opp("KXA", price=0.95)])
    client = SettlingClient(markets={"KXA": {"status": "determined", "result": "yes"}})
    asyncio.run(settle_pending(client, PAPER_STRATEGY))
    s = tracker.get_strategy_summary(PAPER_STRATEGY)
    assert s["losses"] == 1 and s["total_pnl"] == pytest.approx(-round(105 * 0.95, 2))


@pytest.mark.parametrize("market", [{"status": "closed", "result": "no"},
                                    {"status": "active"},
                                    {"status": "finalized", "result": ""}])
def test_unfinished_markets_stay_open(market):
    _place(FakeClient(), [_opp("KXA")])
    client = SettlingClient(markets={"KXA": market})
    assert asyncio.run(settle_pending(client, PAPER_STRATEGY)) == 0
    assert _ledger()[0]["outcome"] == "pending"


def test_settlement_only_touches_the_given_strategy():
    tracker.log_signal("KXZ", "t", "NO", 0.80, 0.9, "x", strategy="directional")
    _place(FakeClient(), [_opp("KXA")])
    client = SettlingClient(markets={"KXA": {"status": "finalized", "result": "no"},
                                     "KXZ": {"status": "finalized", "result": "no"}})
    asyncio.run(settle_pending(client, PAPER_STRATEGY))
    assert client.market_calls == ["KXA"]


def test_a_lookup_error_leaves_the_trade_open_and_settles_the_rest():
    _place(FakeClient(), [_opp("KXA"), _opp("KXB")])
    client = SettlingClient(markets={"KXA": RuntimeError("429"),
                                     "KXB": {"status": "finalized", "result": "no"}})
    assert asyncio.run(settle_pending(client, PAPER_STRATEGY)) == 1
    assert {r["market_id"]: r["outcome"] for r in _ledger()} == {"KXA": "pending", "KXB": "win"}


def test_a_settled_market_can_be_paper_traded_again():
    _place(FakeClient(), [_opp("KXA")])
    asyncio.run(settle_pending(
        SettlingClient(markets={"KXA": {"status": "finalized", "result": "no"}}), PAPER_STRATEGY))
    assert _place(FakeClient(), [_opp("KXA")])["placed"] == 1


# ---- ledger --------------------------------------------------------------------------
def test_an_existing_ledger_without_contracts_is_migrated(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE signals (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
        market_id TEXT NOT NULL, market_title TEXT NOT NULL, side TEXT NOT NULL DEFAULT 'NO',
        entry_price REAL NOT NULL, confidence REAL, reasoning TEXT, strategy TEXT,
        outcome TEXT DEFAULT 'pending', settlement_price REAL, pnl REAL, settled_at TEXT)""")
    conn.execute("INSERT INTO signals (timestamp, market_id, market_title, entry_price) "
                 "VALUES ('2026-01-01', 'OLD', 'old', 0.5)")
    conn.commit()
    conn.close()
    monkeypatch.setattr(tracker, "DB_PATH", str(path))
    assert tracker.get_all_signals()[0]["contracts"] == 1


@pytest.mark.parametrize("bad", [0, -3, 1.5, True, "2", None])
def test_contracts_must_be_a_positive_whole_number(bad):
    with pytest.raises(ValueError):
        tracker.log_signal("KXA", "t", "NO", 0.9, 0.9, "x", contracts=bad)
    assert _ledger() == []


def test_strategy_summary_counts_open_capital():
    tracker.log_signal("KXA", "t", "NO", 0.95, 0.99, "x", strategy=PAPER_STRATEGY, contracts=9)
    s = tracker.get_strategy_summary(PAPER_STRATEGY)
    assert (s["trades"], s["open"], s["open_cost"], s["settled"], s["total_pnl"]) == (1, 1, 8.55, 0, 0.0)
