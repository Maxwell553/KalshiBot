from decimal import Decimal as D

import pytest

from kalshi_weather.maker_audit import compare, public_trades, stamp, windows


START = stamp("2026-12-17T02:00:00Z")
END = stamp("2026-12-17T03:00:00Z")
DECISION = ("one", "ticker", .15)
ORDER = dict(order_id="one", ticker="ticker", book_side="ask", yes_price_dollars=".1500",
             status="canceled", created_time="2026-12-17T02:01:00Z",
             last_update_time="2026-12-17T02:04:00Z", expiration_time="2026-12-17T02:16:00Z",
             remaining_count_fp="0", initial_count_fp="5", fill_count_fp="0.5")


def test_end_at_cancel_and_exclude_open_orders():
    groups, pending = windows([DECISION], [ORDER], START, END)
    assert pending == 0
    assert groups["ticker"][0]["end"] == stamp(ORDER["last_update_time"])
    for order in (dict(ORDER, status="resting"), dict(ORDER, last_update_time="2026-12-17T03:01:00Z")):
        groups, pending = windows([DECISION], [order], START, END)
        assert not groups and pending == 1


def test_missing_wrong_or_overlapping_evidence_rejected():
    for orders in ([], [dict(ORDER, book_side="bid")], [dict(ORDER, ticker="other")],
                   [dict(ORDER, yes_price_dollars=".20")], [dict(ORDER, fill_count_fp="6")]):
        with pytest.raises(ValueError):
            windows([DECISION], orders, START, END)
    with pytest.raises(ValueError, match="Overlapping"):
        windows([DECISION, ("two", "ticker", .15)], [ORDER, dict(ORDER, order_id="two")], START, END)


def test_public_volume_is_capped_and_separate_from_demo():
    groups, _ = windows([DECISION], [ORDER], START, END)
    base = dict(is_block_trade=False, taker_outcome_side="yes", created_time="2026-12-17T02:02:00Z",
                yes_price_dollars=".16", count_fp="1.25")
    trades = [base, dict(base, yes_price_dollars=".15", count_fp="10"),
              dict(base, created_time="2026-12-17T02:01:02Z"),
              dict(base, created_time=ORDER["last_update_time"]),
              dict(base, is_block_trade=True), dict(base, taker_outcome_side="no"),
              dict(base, yes_price_dollars=".14")]
    row, = compare("ticker", groups["ticker"], trades)
    assert row["strictly_above"] == D("1.25")
    assert row["at_or_above"] == 5
    assert row["demo_filled"] == D(".5")


def test_public_pages_are_deduplicated_and_loops_fail():
    groups, _ = windows([DECISION], [ORDER], START, END)
    class Pages:
        def __init__(self, again):
            self.again = again

        def get_json(self, url, params):
            return dict(trades=[dict(ticker="ticker", trade_id="id")],
                        cursor="page" if self.again or "cursor" not in params else "")

    assert len(public_trades(Pages(False), "ticker", groups["ticker"])) == 1
    with pytest.raises(ValueError, match="pagination"):
        public_trades(Pages(True), "ticker", groups["ticker"])
