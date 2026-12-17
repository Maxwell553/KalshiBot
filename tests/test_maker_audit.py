from decimal import Decimal as D

import pytest

from kalshi_weather.maker_audit import (
    account_history, closed_pairs, compare, public_trades, stamp, volume, volume_by_fill, windows,
)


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


@pytest.mark.parametrize("key,field", [("fills", "fill_id"), ("orders", "order_id")])
def test_account_history_reads_all_pages_and_rejects_ambiguous_totals(key, field):
    class Pages:
        def _request_json(self, method, path, *, params):
            assert method == "GET" and path == "/portfolio/" + key
            if "cursor" not in params:
                return {key: [{field: "a"}], "cursor": "next"}
            assert params["cursor"] == "next"
            return self.second
    client = Pages()
    client.second = {key: [{field: "b"}], "cursor": ""}
    assert account_history(client, key) == [{field: "a"}, {field: "b"}]
    for client.second in ({key: [{field: "a"}], "cursor": ""}, {key: []},
                          {key: [], "cursor": "next"}, {"cursor": ""}):
        with pytest.raises(ValueError):
            account_history(client, key)


def test_pairs_use_actual_fees_and_opposite_public_taker():
    entry = dict(ORDER, maker_fill_cost_dollars=".425", maker_fees_dollars=".01",
                 taker_fill_cost_dollars="0", taker_fees_dollars="0")
    close = dict(entry, order_id="two", book_side="bid", yes_price_dollars=".05",
                 created_time="2026-12-17T02:05:00Z", last_update_time="2026-12-17T02:08:00Z",
                 maker_fill_cost_dollars=".025", maker_fees_dollars=".005")
    groups, _ = windows([DECISION], [entry, close], START, END)
    first = dict(fill_id="f1", order_id="one", ticker="ticker", book_side="ask", is_taker=False,
                 count_fp=".5", yes_price_dollars=".15", fee_cost=".01", created_time=entry["last_update_time"])
    last = dict(first, fill_id="f2", order_id="two", book_side="bid", yes_price_dollars=".05",
                fee_cost=".005", created_time=close["last_update_time"])
    def pairs(order, ids=("one", "two"), cutoff=END, fills=(first, last)):
        return list(closed_pairs(groups["ticker"], [order, entry], ids, cutoff, fills))
    pair, = pairs(close)
    assert pair["demo_net"] == D(".035")
    assert not pairs(close, ids=("one",))
    assert not pairs(close, cutoff=stamp("2026-12-17T02:07:00Z"))
    assert not pairs(dict(close, fill_count_fp=".1"))
    assert not pairs(dict(close, created_time=entry["created_time"]))
    with pytest.raises(ValueError, match="costs"):
        pairs(dict(close, maker_fill_cost_dollars="0"))
    for invalid in ([], [first, first, last], [first, dict(last, is_taker=True)],
                    [first, dict(last, fee_cost="0")], [first, dict(last, count_fp=".3")],
                    [first, dict(last, created_time=first["created_time"])]):
        with pytest.raises(ValueError):
            pairs(close, fills=invalid)
    for when in ("2026-12-17T01:58:00Z", "2026-12-17T02:06:00Z"):
        other = dict(first, fill_id="f0", order_id="other", created_time=when)
        assert not pairs(close, fills=[other, first, last])
    trade = dict(is_block_trade=False, taker_outcome_side="no", created_time="2026-12-17T02:06:00Z",
                 yes_price_dollars=".05", count_fp=".5")
    assert volume(pair["exit"], [trade, dict(trade, taker_outcome_side="yes"),
                                 dict(trade, yes_price_dollars=".04"),
                                 dict(trade, yes_price_dollars=".06")], ask=False) == (1, D(".5"))


def test_partial_fill_cannot_use_later_prints_or_reuse_earlier_volume():
    groups, _ = windows([DECISION], [ORDER], START, END)
    window, = groups["ticker"]
    early = dict(is_block_trade=False, taker_outcome_side="yes", count_fp=".1",
                 yes_price_dollars=".16", created_time="2026-12-17T02:01:10Z")
    late = dict(early, count_fp="5", yes_price_dollars=".15", created_time="2026-12-17T02:02:00Z")
    schedule = [(stamp(late["created_time"]), D(".3")), (window["end"], D(".2"))]
    assert volume_by_fill(window, [early, late], schedule, ask=True) == (D(".3"), D(".1"))
    assert volume_by_fill(window, [early], schedule, ask=True) == (D(".1"), D(".1"))
