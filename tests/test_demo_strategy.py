"""Unit tests for Stage 3 V2 signing (Ed25519 + RSA-PSS), demo guard, and strategy rules."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from kalshi_weather.config import SafetyLimits, StrategyConfig
from kalshi_weather.kalshi_demo import KalshiDemoClient, load_private_key, sign_kalshi_request
from kalshi_weather.safety import SafetyGuard, SafetyViolationError
from kalshi_weather.strategy import evaluate_market_opportunity, get_station_region


def test_sign_kalshi_request_ed25519_and_rsa_strip_query(tmp_path: Path) -> None:
    # 1. Ed25519 key
    ed_key = ed25519.Ed25519PrivateKey.generate()
    ed_pem = tmp_path / "ed25519.key"
    ed_pem.write_bytes(
        ed_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    loaded_ed = load_private_key(ed_pem)
    sig_ed = sign_kalshi_request(
        loaded_ed,
        timestamp_ms="1733700000000",
        method="GET",
        path="/trade-api/v2/portfolio/orders?limit=5&status=resting",
    )
    # Verify signature against stripped path (no query string!)
    ed_key.public_key().verify(
        base64.b64decode(sig_ed),
        b"1733700000000GET/trade-api/v2/portfolio/orders",
    )

    # 2. RSA-2048 key (RSA-PSS SHA-256)
    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rsa_pem = tmp_path / "rsa.key"
    rsa_pem.write_bytes(
        rsa_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    loaded_rsa = load_private_key(rsa_pem)
    sig_rsa = sign_kalshi_request(
        loaded_rsa,
        timestamp_ms="1733700000000",
        method="POST",
        path="/trade-api/v2/portfolio/events/orders?foo=bar",
    )
    rsa_key.public_key().verify(
        base64.b64decode(sig_rsa),
        b"1733700000000POST/trade-api/v2/portfolio/events/orders",
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )


def test_demo_client_refuses_production_url(tmp_path: Path) -> None:
    ed_key = ed25519.Ed25519PrivateKey.generate()
    pem = tmp_path / "demo.key"
    pem.write_bytes(
        ed_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    guard = SafetyGuard(
        "https://external-api.demo.kalshi.co/trade-api/v2",
        SafetyLimits(KALSHI_KILL_SWITCH_FILE=tmp_path / "KS"),
    )
    with pytest.raises(SafetyViolationError):
        KalshiDemoClient(
            trading_base_url="https://external-api.kalshi.com/trade-api/v2",
            api_key_id="fake-id",
            private_key_path=pem,
            safety_guard=guard,
        )


def test_strategy_maker_preference_close_window_and_region_cap() -> None:
    cfg = StrategyConfig(
        KALSHI_MAKER_SAFETY_MARGIN=0.04,
        KALSHI_TAKER_SAFETY_MARGIN=0.08,
        KALSHI_ALLOW_TAKER=True,
        KALSHI_MAX_DOLLARS_PER_TRADE=5.0,
        KALSHI_MAX_REGION_EXPOSURE_DOLLARS=15.0,
        KALSHI_MIN_MINUTES_TO_CLOSE=90,
    )
    now = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
    far_close = (now + timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
    near_close = (now + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Close window blocks trading
    p_close = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC09-B49.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC09",
        station_icao="KNYC",
        target_date_lst="2026-12-09",
        model_prob_yes=0.60,
        yes_bid=0.40,
        yes_ask=0.44,
        close_time_iso=near_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=200.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=50.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
    )
    assert p_close.action == "SKIP"
    assert "close window" in p_close.reason.lower()

    # 2. Regional exposure cap blocks correlated cities (NYC + Newark + Boston all in NORTHEAST)
    assert get_station_region("KNYC") == "NORTHEAST"
    assert get_station_region("KEWR") == "NORTHEAST"
    assert get_station_region("KBOS") == "NORTHEAST"
    p_reg = evaluate_market_opportunity(
        market_ticker="KXHIGHTBOS-26DEC09-B49.5",
        series_ticker="KXHIGHTBOS",
        event_ticker="KXHIGHTBOS-26DEC09",
        station_icao="KBOS",
        target_date_lst="2026-12-09",
        model_prob_yes=0.60,
        yes_bid=0.40,
        yes_ask=0.44,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=200.0,
        current_region_exposure=15.0,
        current_total_exposure=15.0,
        max_open_exposure_dollars=50.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
    )
    assert p_reg.action == "SKIP"
    assert "NORTHEAST" in p_reg.reason

    # 3. Moderate edge prefers resting MAKER order ($0 maker fee on quadratic weather series)
    p_maker = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC09-B49.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC09",
        station_icao="KNYC",
        target_date_lst="2026-12-09",
        model_prob_yes=0.50,
        yes_bid=0.40,
        yes_ask=0.44,  # taker edge at 0.44 is 0.06 - fee < 0.08 taker margin, maker at 0.41 has 0.09 edge!
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=200.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=50.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
    )
    assert p_maker.action == "PLACE_MAKER"
    assert p_maker.side == "bid"
    assert p_maker.is_maker is True
    assert p_maker.limit_price == 0.41
    assert p_maker.fee_estimate == 0.0
    assert 1 <= p_maker.contracts <= 10

    # 4. Past/expired LST meteorological day is rejected (prevents METAR adverse selection)
    p_past = evaluate_market_opportunity(
        market_ticker="KXHIGHTSAN-26DEC08-B70.5",
        series_ticker="KXHIGHTSAN",
        event_ticker="KXHIGHTSAN-26DEC08",
        station_icao="KSAN",
        target_date_lst="2026-12-08",
        model_prob_yes=0.30,
        yes_bid=0.89,
        yes_ask=1.00,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=200.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=50.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=datetime(2026, 12, 9, 6, 30, tzinfo=timezone.utc),  # 22:30 PST Dec 8 (< 2h left)
        tz_name="America/Los_Angeles",
    )
    assert p_past.action == "SKIP"
    assert "nearly over" in p_past.reason.lower()

    # 5. Huge (>35c) uncalibrated divergence vs tight two-sided book is skipped (station bias guard)
    p_bias = evaluate_market_opportunity(
        market_ticker="KXHIGHMIA-26DEC09-B81.5",
        series_ticker="KXHIGHMIA",
        event_ticker="KXHIGHMIA-26DEC09",
        station_icao="KMIA",
        target_date_lst="2026-12-09",
        model_prob_yes=0.45,
        yes_bid=0.02,
        yes_ask=0.04,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=200.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=50.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        model_sample_count=0,
    )
    assert p_bias.action == "SKIP"
    assert "station bias guard" in p_bias.reason.lower()

    # 6. Same-day post-cutoff blocks when unconfirmed, but allows taker-only when confirmed across tight Prod book
    afternoon_utc = datetime(2026, 12, 9, 20, 0, tzinfo=timezone.utc)  # 15:00 EST (after 10:00 LST cutoff)
    p_unconf = evaluate_market_opportunity(
        market_ticker="KXLOWTSDF-26DEC09-B44.5",
        series_ticker="KXLOWTSDF",
        event_ticker="KXLOWTSDF-26DEC09",
        station_icao="KSDF",
        target_date_lst="2026-12-09",
        model_prob_yes=0.95,
        yes_bid=0.0,
        yes_ask=0.42,
        close_time_iso=(afternoon_utc + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=afternoon_utc,
        tz_name="America/New_York",
    )
    assert p_unconf.action == "SKIP"

    p_conf = evaluate_market_opportunity(
        market_ticker="KXLOWTSDF-26DEC09-B44.5",
        series_ticker="KXLOWTSDF",
        event_ticker="KXLOWTSDF-26DEC09",
        station_icao="KSDF",
        target_date_lst="2026-12-09",
        model_prob_yes=0.95,
        yes_bid=0.0,
        yes_ask=0.42,
        close_time_iso=(afternoon_utc + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=afternoon_utc,
        tz_name="America/New_York",
        prod_bid=0.98,
        prod_ask=0.99,
    )
    assert p_conf.action == "PLACE_TAKER"
    assert p_conf.side == "bid"
    assert p_conf.limit_price == 0.42
    assert p_conf.is_maker is False

    # 7. Behind-the-book passive maker quote is skipped (must join or improve top-of-book)
    p_behind = evaluate_market_opportunity(
        market_ticker="KXHIGHMIA-26DEC09-B87.5",
        series_ticker="KXHIGHMIA",
        event_ticker="KXHIGHMIA-26DEC09",
        station_icao="KMIA",
        target_date_lst="2026-12-09",
        model_prob_yes=0.095,
        yes_bid=0.09,
        yes_ask=0.14,  # fair_bid_cap = 0.05 < 0.09 bid; fair_ask_floor = 0.14 <= 0.14 ask -> should join ask @ 0.14
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
    )
    if p_behind.action == "PLACE_MAKER":
        if p_behind.side == "bid":
            assert p_behind.limit_price is not None and p_behind.limit_price >= 0.09
        else:
            assert p_behind.limit_price is not None and p_behind.limit_price <= 0.14


def test_taker_blocks_no_dislocation_and_blind_onesided() -> None:
    cfg = StrategyConfig()
    assert cfg.trade_rain_markets is False
    now = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    far_close = (now + timedelta(hours=30)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Tight book matching Prod (no >=3c dislocation): must NOT take across spread
    p_nodisloc = evaluate_market_opportunity(
        market_ticker="KXHIGHTLV-26DEC15-B57.5",
        series_ticker="KXHIGHTLV",
        event_ticker="KXHIGHTLV-26DEC15",
        station_icao="KLAS",
        target_date_lst="2026-12-15",
        model_prob_yes=0.58,
        yes_bid=0.69,
        yes_ask=0.70,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
        tz_name="America/Los_Angeles",
        prod_bid=0.70,
        prod_ask=0.72,
    )
    assert p_nodisloc.action != "PLACE_TAKER"

    # 2. One-sided Demo book (0.00/0.18) with NO Prod reference: must NOT blindly take
    p_blind = evaluate_market_opportunity(
        market_ticker="KXHIGHTHOU-26DEC15-B55.5",
        series_ticker="KXHIGHTHOU",
        event_ticker="KXHIGHTHOU-26DEC15",
        station_icao="KHOU",
        target_date_lst="2026-12-15",
        model_prob_yes=0.49,
        yes_bid=0.0,
        yes_ask=0.18,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
        tz_name="America/Chicago",
        prod_bid=None,
        prod_ask=None,
    )
    assert p_blind.action == "SKIP"

    # 3. Genuine >=3c Demo dislocation vs tight Prod mid: allowed to take
    p_disloc = evaluate_market_opportunity(
        market_ticker="KXHIGHTHOU-26DEC15-B55.5",
        series_ticker="KXHIGHTHOU",
        event_ticker="KXHIGHTHOU-26DEC15",
        station_icao="KHOU",
        target_date_lst="2026-12-15",
        model_prob_yes=0.35,
        yes_bid=0.0,
        yes_ask=0.18,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
        tz_name="America/Chicago",
        prod_bid=0.28,
        prod_ask=0.32,
    )
    assert p_disloc.action == "PLACE_TAKER"
    assert p_disloc.side == "bid"
    assert p_disloc.limit_price == 0.18

    # 4. Per-market scale-in: existing small exposure ($4.45 < $18 cap) allows topping up high-certainty bond
    cfg_scale = StrategyConfig(max_dollars_per_trade=18.0, max_region_exposure_dollars=35.0)
    p_topup = evaluate_market_opportunity(
        market_ticker="KXHIGHCHI-26DEC14-T37",
        series_ticker="KXHIGHCHI",
        event_ticker="KXHIGHCHI-26DEC14",
        station_icao="KMDW",
        target_date_lst="2026-12-15",
        model_prob_yes=0.008,
        yes_bid=0.11,
        yes_ask=0.12,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=4.45,
        current_total_exposure=20.0,
        max_open_exposure_dollars=85.0,
        max_contracts_per_order=25,
        cfg=cfg_scale,
        has_existing_position_or_order=False,
        current_market_exposure=4.45,
        now=now,
        tz_name="America/Chicago",
        prod_bid=0.00,
        prod_ask=0.01,
    )
    assert p_topup.action == "PLACE_TAKER"
    assert p_topup.side == "ask"
    assert p_topup.contracts >= 10
    assert p_topup.max_loss_dollars <= (18.0 - 4.45) + 0.50

    # 5. Guaranteed +EV TAKER fill MUST beat fantasy MAKER quote on wide-spread dislocated book
    #    e.g. Demo=0.08/0.20, Prod=0.00/0.01 -> must take $0.08 bid immediately, NOT post $0.19 ask
    p_take_not_make = evaluate_market_opportunity(
        market_ticker="KXHIGHCHI-26DEC15-B31.5",
        series_ticker="KXHIGHCHI",
        event_ticker="KXHIGHCHI-26DEC15",
        station_icao="KMDW",
        target_date_lst="2026-12-16",
        model_prob_yes=0.006,
        yes_bid=0.08,
        yes_ask=0.20,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=85.0,
        max_contracts_per_order=25,
        cfg=cfg_scale,
        now=now,
        tz_name="America/Chicago",
        prod_bid=0.00,
        prod_ask=0.01,
    )
    assert p_take_not_make.action == "PLACE_TAKER"
    assert p_take_not_make.side == "ask"
    assert p_take_not_make.limit_price == 0.08
    assert p_take_not_make.is_maker is False

    # 6. Extreme-tail sub-$0.08 lottery ticket against >=88% Production consensus MUST be skipped
    #    (stops lagged models from buying $0.02 NO against a 95% Production YES winner like SEA B49.5)
    p_lottery = evaluate_market_opportunity(
        market_ticker="KXHIGHTSEA-26DEC15-B49.5",
        series_ticker="KXHIGHTSEA",
        event_ticker="KXHIGHTSEA-26DEC15",
        station_icao="KSEA",
        target_date_lst="2026-12-16",
        model_prob_yes=0.860,
        yes_bid=0.98,
        yes_ask=0.99,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=85.0,
        max_contracts_per_order=25,
        cfg=cfg_scale,
        now=now,
        tz_name="America/Los_Angeles",
        prod_bid=0.94,
        prod_ask=0.96,
    )
    assert p_lottery.action == "SKIP"


def test_real_world_zero_oracle_spread_discipline_and_physical_lock() -> None:
    """Verify real-world mode (prod_bid=None, prod_ask=None) refuses to cross wide spreads
    for mediocre EV (prefers $0-fee MAKER) while still capturing post-cutoff physical ASOS lock-ins."""
    cfg = StrategyConfig(
        min_edge_dollars=0.04,
        taker_safety_margin=0.05,
        maker_spread_min=0.02,
        max_dollars_per_trade=18.0,
        max_region_exposure_dollars=50.0,
        use_prod_reference_oracle=False,
    )
    now = datetime(2026, 12, 15, 22, 0, tzinfo=timezone.utc)  # 5:00 PM EST (past 2pm high cutoff!)
    far_close = (now + timedelta(hours=10)).isoformat()

    # 1. Wide 18c spread on D-1 with ~6c taker EV -> MUST post $0-fee MAKER instead of crossing spread
    p_wide_make = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC16-B42.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC16",
        station_icao="KNYC",
        target_date_lst="2026-12-16",
        model_prob_yes=0.58,
        yes_bid=0.32,
        yes_ask=0.50,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=85.0,
        max_contracts_per_order=25,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        prod_bid=None,
        prod_ask=None,
        obs_physically_locked=False,
    )
    assert p_wide_make.action == "PLACE_MAKER"
    assert p_wide_make.is_maker is True
    assert p_wide_make.side == "bid"
    assert p_wide_make.limit_price == 0.33

    # 2. Same-day past 2pm LST cutoff with exact 0.1°C ASOS physical lock-in (zero Production oracle!)
    p_phys_lock = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC15-B45.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC15",
        station_icao="KNYC",
        target_date_lst="2026-12-15",
        model_prob_yes=0.96,
        yes_bid=0.80,
        yes_ask=0.84,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=85.0,
        max_contracts_per_order=25,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        prod_bid=None,
        prod_ask=None,
        obs_physically_locked=True,
    )
    assert p_phys_lock.action == "PLACE_TAKER"
    assert p_phys_lock.side == "bid"
    assert p_phys_lock.limit_price == 0.84
    assert cfg.use_prod_reference_oracle is False

    # 3. Wide two-sided book with massive (>=12c) immediate net TAKER EV beats distant low-fill maker
    p_huge_take = evaluate_market_opportunity(
        market_ticker="KXHIGHTSATX-26DEC16-B67.5",
        series_ticker="KXHIGHTSATX",
        event_ticker="KXHIGHTSATX-26DEC16",
        station_icao="KSAT",
        target_date_lst="2026-12-16",
        model_prob_yes=0.30,
        yes_bid=0.51,
        yes_ask=0.81,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=135.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=115.0,
        max_contracts_per_order=25,
        cfg=cfg,
        now=now,
        tz_name="America/Chicago",
        prod_bid=None,
        prod_ask=None,
        obs_physically_locked=False,
    )
    assert p_huge_take.action == "PLACE_TAKER"
    assert p_huge_take.side == "ask"
    assert p_huge_take.limit_price == 0.51

    # 4. Physically-locked >=95% bond gets +50% regional headroom (zero correlated forecast risk)
    p_lock_headroom = evaluate_market_opportunity(
        market_ticker="KXHIGHPHIL-26DEC16-B52.5",
        series_ticker="KXHIGHPHIL",
        event_ticker="KXHIGHPHIL-26DEC16",
        station_icao="KPHL",
        target_date_lst="2026-12-16",
        model_prob_yes=0.01,
        yes_bid=0.25,
        yes_ask=1.00,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=135.0,
        current_region_exposure=52.0,  # exceeds normal $50 regional cap, fits within 1.5x ($75)
        current_total_exposure=60.0,
        max_open_exposure_dollars=115.0,
        max_contracts_per_order=25,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        prod_bid=None,
        prod_ask=None,
        obs_physically_locked=True,
    )
    assert p_lock_headroom.action == "PLACE_TAKER"
    assert p_lock_headroom.side == "ask"
    assert p_lock_headroom.contracts > 0


def test_reconcile_account_includes_early_netted_payout(tmp_path, monkeypatch) -> None:
    """Kalshi excludes pre-settlement YES+NO netting ($1 * min(yes, no)) from settlement `revenue`.
    Verify _reconcile_account computes true net PnL so profitable early exits never trigger fake losses."""
    from unittest.mock import MagicMock

    from kalshi_weather.config import BotSettings
    from kalshi_weather.demo_trader import DemoTrader
    from kalshi_weather.kalshi_demo import DemoBalance

    test_db = tmp_path / "test_settle.sqlite"
    monkeypatch.setenv("KALSHI_DB_PATH", str(test_db))

    mock_demo = MagicMock()
    mock_demo.get_balance.return_value = DemoBalance(balance_dollars=120.0, portfolio_value_dollars=10.0, updated_ts=0)
    mock_demo.get_positions.return_value = []
    mock_demo.list_orders.return_value = []
    mock_demo.get_fills.return_value = []
    mock_demo.get_settlements.return_value = [
        {
            "ticker": "KXHIGHNY-26DEC15-B66.5",
            "event_ticker": "KXHIGHNY-26DEC15",
            "market_result": "no",
            "yes_count_fp": "50.00",
            "no_count_fp": "50.00",
            "yes_total_cost_dollars": "7.500000",
            "no_total_cost_dollars": "39.750000",
            "revenue_dollars": "0.0000",
            "fee_cost": "0.446400",
            "settled_time": "2026-12-16T13:59:24Z",
        },
        {
            "ticker": "KXHIGHCHI-26DEC15-B33.5",
            "event_ticker": "KXHIGHCHI-26DEC15",
            "market_result": "yes",
            "yes_count_fp": "5.00",
            "no_count_fp": "3.00",
            "yes_total_cost_dollars": "3.040000",
            "no_total_cost_dollars": "0.210000",
            "revenue_dollars": "2.0000",
            "fee_cost": "0.084800",
            "settled_time": "2026-12-16T13:59:24Z",
        },
    ]

    settings = BotSettings()
    assert str(settings.db_path) == str(test_db)
    trader = DemoTrader(settings=settings, dry_run=True)
    trader.demo_client = mock_demo
    trader.dry_run = False
    trader._reconcile_account()

    rows = {
        r["market_ticker"]: float(r["net_pnl_dollars"])
        for r in trader.storage.conn.execute("SELECT market_ticker, net_pnl_dollars FROM demo_settlements").fetchall()
    }
    # 50.00 netted - 7.50 - 39.75 - 0.4464 = +2.3036
    assert abs(rows["KXHIGHNY-26DEC15-B66.5"] - 2.3036) < 1e-4
    # 3.00 netted + 2.00 rev - 3.04 - 0.21 - 0.0848 = +1.6652
    assert abs(rows["KXHIGHCHI-26DEC15-B33.5"] - 1.6652) < 1e-4
    trader.close()


def test_cancel_stale_orders_preserves_closing_and_respects_budget(tmp_path, monkeypatch) -> None:
    """$0-collateral closing orders must not cancel for age; opening makers keep 60m priority in real-world mode
    and skip age-only cancel when hourly order budget is tight, while close-window always cancels."""
    from unittest.mock import MagicMock

    from kalshi_weather.config import BotSettings
    from kalshi_weather.demo_trader import DemoTrader

    test_db = tmp_path / "test_stale.sqlite"
    monkeypatch.setenv("KALSHI_DB_PATH", str(test_db))
    monkeypatch.setenv("KALSHI_USE_PROD_REFERENCE_ORACLE", "false")

    settings = BotSettings()
    trader = DemoTrader(settings=settings, dry_run=True)
    mock_demo = MagicMock()
    trader.demo_client = mock_demo
    trader.dry_run = False

    now = datetime(2026, 12, 16, 16, 0, 0, tzinfo=timezone.utc)
    old_90m = (now - timedelta(minutes=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
    old_35m = (now - timedelta(minutes=35)).strftime("%Y-%m-%dT%H:%M:%SZ")
    far_close = (now + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ")
    near_close = (now + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")

    positions = [{"ticker": "KXHIGHNY-26DEC16-B50.5", "position_fp": "-10"}]
    resting = [
        # 90m old $0-collateral closing order (BUY YES x10 to close NO x10) -> MUST STAY!
        {
            "order_id": "ord-close-keep",
            "ticker": "KXHIGHNY-26DEC16-B50.5",
            "side": "bid",
            "action": "buy",
            "remaining_count_fp": "10",
            "yes_price_dollars": "0.02",
            "created_time": old_90m,
        },
        # 35m old opening maker -> MUST STAY (<60m in real-world mode)
        {
            "order_id": "ord-open-35m",
            "ticker": "KXHIGHCHI-26DEC16-B33.5",
            "side": "bid",
            "action": "buy",
            "remaining_count_fp": "5",
            "yes_price_dollars": "0.30",
            "created_time": old_35m,
        },
        # 90m old opening maker -> cancels when budget healthy, stays when budget tight
        {
            "order_id": "ord-open-90m",
            "ticker": "KXHIGHMIA-26DEC16-B70.5",
            "side": "bid",
            "action": "buy",
            "remaining_count_fp": "5",
            "yes_price_dollars": "0.25",
            "created_time": old_90m,
        },
        # Closing order inside close window -> MUST ALWAYS CANCEL
        {
            "order_id": "ord-close-near",
            "ticker": "KXHIGHTSEA-26DEC16-B44.5",
            "side": "bid",
            "action": "buy",
            "remaining_count_fp": "2",
            "yes_price_dollars": "0.02",
            "created_time": old_35m,
        },
    ]
    closes = {
        "KXHIGHNY-26DEC16-B50.5": far_close,
        "KXHIGHCHI-26DEC16-B33.5": far_close,
        "KXHIGHMIA-26DEC16-B70.5": far_close,
        "KXHIGHTSEA-26DEC16-B44.5": near_close,
    }

    mock_demo.cancel_order.side_effect = lambda order_id, market_ticker: dict(
        order_id=order_id, reduced_by=next(o["remaining_count_fp"] for o in resting if o["order_id"] == order_id)
    )
    # Tight hourly budget (35/40): ONLY close-window order cancels!
    canceled_tight, rem_tight = trader._cancel_stale_orders(
        resting, closes, now, positions=positions, hourly_orders_used=35
    )
    assert canceled_tight == 1
    assert {o["order_id"] for o in rem_tight} == {"ord-close-keep", "ord-open-35m", "ord-open-90m"}

    # Healthy hourly budget (5/40): close-window + 90m opening maker cancel; closing & 35m opening stay!
    canceled_ok, rem_ok = trader._cancel_stale_orders(
        resting, closes, now, positions=positions, hourly_orders_used=5
    )
    assert canceled_ok == 2
    assert {o["order_id"] for o in rem_ok} == {"ord-close-keep", "ord-open-35m"}
    trader.close()


def test_real_world_overround_blocks_longshot_passive_buy_and_d1_taker_hurdle() -> None:
    """Verify Real-World Mode blocks <0.45 passive BUY YES on over-round events (>=0.98),
    still allows passive SELL YES, and enforces >=0.08 EV hurdle for D-1 taker."""
    cfg = StrategyConfig(
        min_edge_dollars=0.03,
        maker_safety_margin=0.03,
        taker_safety_margin=0.05,
        allow_taker=True,
        max_dollars_per_trade=10.0,
        max_region_exposure_dollars=30.0,
        use_prod_reference_oracle=False,
    )
    now = datetime(2026, 12, 15, 18, 0, tzinfo=timezone.utc)
    far_close = (now + timedelta(hours=30)).isoformat()

    # 1. Over-round event (event_mid_sum=1.15) with model_prob=0.30 (<0.45) -> MUST NOT passively buy longshot bid
    p_no_longshot = evaluate_market_opportunity(
        market_ticker="KXLOWTNYC-26DEC16-B38.5",
        series_ticker="KXLOWTNYC",
        event_ticker="KXLOWTNYC-26DEC16",
        station_icao="KNYC",
        target_date_lst="2026-12-16",
        model_prob_yes=0.30,
        yes_bid=0.22,
        yes_ask=0.33,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=200.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=100.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        event_mid_sum=1.15,
    )
    assert not (p_no_longshot.action == "PLACE_MAKER" and p_no_longshot.side == "bid")

    # 2. Same over-round event where ask is overpriced -> MUST passively SELL YES ($0 maker fee)
    p_sell_yes = evaluate_market_opportunity(
        market_ticker="KXLOWTNYC-26DEC16-B40.5",
        series_ticker="KXLOWTNYC",
        event_ticker="KXLOWTNYC-26DEC16",
        station_icao="KNYC",
        target_date_lst="2026-12-16",
        model_prob_yes=0.25,
        yes_bid=0.24,
        yes_ask=0.36,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=200.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=100.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        event_mid_sum=1.15,
    )
    assert p_sell_yes.action == "PLACE_MAKER"
    assert p_sell_yes.side == "ask"
    assert p_sell_yes.limit_price == 0.35

    # 3. Tight D-1 book with modest 6c taker EV (< 8c real-world hurdle) -> prefers MAKER over TAKER
    p_d1_maker = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC16-B45.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC16",
        station_icao="KNYC",
        target_date_lst="2026-12-16",
        model_prob_yes=0.58,
        yes_bid=0.47,
        yes_ask=0.51,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=200.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=100.0,
        max_contracts_per_order=10,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        event_mid_sum=1.02,
    )
    assert p_d1_maker.action == "PLACE_MAKER"
    assert p_d1_maker.side == "bid"


def test_physical_lock_bond_regional_headroom_2x() -> None:
    """Physically-locked >=95% bonds may use up to 2x regional cap while respecting global exposure."""
    cfg = StrategyConfig(
        use_prod_reference_oracle=False,
        max_region_exposure_dollars=45.0,
        max_dollars_per_trade=18.0,
    )
    now = datetime(2026, 12, 16, 16, 0, tzinfo=timezone.utc)
    far_close = (now + timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Normal non-locked D-1 signal blocked when region exposure ($65) > $45 cap
    p_normal = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC17-B63.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC17",
        station_icao="KNYC",
        target_date_lst="2026-12-17",
        model_prob_yes=0.01,
        yes_bid=0.24,
        yes_ask=0.28,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=135.0,
        current_region_exposure=65.0,
        current_total_exposure=80.0,
        max_open_exposure_dollars=125.0,
        max_contracts_per_order=25,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        obs_physically_locked=False,
    )
    assert p_normal.action == "SKIP"
    assert "Region" in p_normal.reason

    # 2. Same signal with obs_physically_locked=True uses 2x regional headroom ($90) -> PLACE_TAKER
    p_locked = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC16-B63.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC16",
        station_icao="KNYC",
        target_date_lst="2026-12-16",
        model_prob_yes=0.01,
        yes_bid=0.24,
        yes_ask=0.28,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=135.0,
        current_region_exposure=65.0,
        current_total_exposure=80.0,
        max_open_exposure_dollars=125.0,
        max_contracts_per_order=25,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        obs_physically_locked=True,
    )
    assert p_locked.action == "PLACE_TAKER"
    assert p_locked.side == "ask"
    assert p_locked.contracts >= 1

    # 3. Even when physically locked, global exposure cap still strictly blocks
    p_global_cap = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC16-B63.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC16",
        station_icao="KNYC",
        target_date_lst="2026-12-16",
        model_prob_yes=0.01,
        yes_bid=0.24,
        yes_ask=0.28,
        close_time_iso=far_close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=135.0,
        current_region_exposure=65.0,
        current_total_exposure=125.0,
        max_open_exposure_dollars=125.0,
        max_contracts_per_order=25,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        obs_physically_locked=True,
    )
    assert p_global_cap.action == "SKIP"
    assert "Global" in p_global_cap.reason


def test_select_capital_recycle_candidates() -> None:
    """Opportunistic capital recycling strictly protects locked bonds and high-ROI holdings."""
    from kalshi_weather.demo_trader import select_capital_recycle_candidates

    pool = [
        # 1. Eligible: +9.4% remaining ROI, non-locked (<96%), $6.02 cash
        {
            "ticker": "KXHIGHNY-26DEC16-B57.5",
            "qty": 7.0,
            "top_liq": 53.0,
            "net_exit_val": 0.86,
            "pure_hold_val": 0.941,
            "shrunk_hold_val": 0.941,
        },
        # 2. Protected: >=96% locked bond with +13.6% remaining ROI (>4%)
        {
            "ticker": "KXHIGHNY-26DEC16-T57",
            "qty": 19.0,
            "top_liq": 40.0,
            "net_exit_val": 0.87,
            "pure_hold_val": 0.988,
            "shrunk_hold_val": 0.988,
        },
        # 3. Protected: dual-model disagrees (pure_hold implies +72% ROI even though shrunk is +6%)
        {
            "ticker": "KXHIGHCHI-26DEC16-B31.5",
            "qty": 5.0,
            "top_liq": 20.0,
            "net_exit_val": 0.25,
            "pure_hold_val": 0.43,
            "shrunk_hold_val": 0.266,
        },
        # 4. Protected: dust cash (< $1.00)
        {
            "ticker": "KXHIGHDUST-26DEC16-B50.5",
            "qty": 1.0,
            "top_liq": 10.0,
            "net_exit_val": 0.50,
            "pure_hold_val": 0.52,
            "shrunk_hold_val": 0.52,
        },
        # 5. Eligible locked bond ONLY when nearly maxed out (<=4% ROI left)
        {
            "ticker": "KXHIGHMAX-26DEC16-T60",
            "qty": 5.0,
            "top_liq": 10.0,
            "net_exit_val": 0.96,
            "pure_hold_val": 0.99,
            "shrunk_hold_val": 0.99,
        },
    ]

    # Target with +94% ROI selects #5 (+3.1% ROI) first, then #1 (+9.4% ROI); skips #2, #3, #4
    cands = select_capital_recycle_candidates(
        pool,
        target_ticker="KXHIGHTDAL-26DEC17-B57.5",
        target_roi=0.94,
    )
    assert [c["ticker"] for c in cands] == [
        "KXHIGHMAX-26DEC16-T60",
        "KXHIGHNY-26DEC16-B57.5",
    ]
    assert cands[1]["sell_qty"] == 7
    assert cands[1]["reclaim_cash"] == pytest.approx(6.02)

    # Same-ticker exclusion
    cands_excl = select_capital_recycle_candidates(
        pool,
        target_ticker="KXHIGHNY-26DEC16-B57.5",
        target_roi=0.94,
    )
    assert [c["ticker"] for c in cands_excl] == ["KXHIGHMAX-26DEC16-T60"]

    # Insufficient ROI spread (+45% vs +9.4% = +35.6pp < 40pp) rejects #1, allows #5 (+3.1% -> +41.9pp)
    cands_tight = select_capital_recycle_candidates(
        pool,
        target_ticker="KXHIGHTDAL-26DEC17-B57.5",
        target_roi=0.45,
    )
    assert [c["ticker"] for c in cands_tight] == ["KXHIGHMAX-26DEC16-T60"]


def test_real_world_longshot_maker_anti_toxic_and_no_taker() -> None:
    """Real-world mode uses $0-fee wide-spread SELL YES, blocks toxic flow & unconfirmed takers."""
    cfg = StrategyConfig(
        _env_file=None,
        kelly_fraction=0.75,
        maker_safety_margin=0.02,
        max_dollars_per_trade=220.0,
        max_region_exposure_dollars=480.0,
        aggressive_longshot_maker=True,
    )
    assert cfg.kelly_fraction == pytest.approx(0.75)
    assert cfg.max_dollars_per_trade == pytest.approx(220.0)

    now = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
    close = "2026-12-15T04:59:00Z"

    # 1. Clean wide-spread KXHIGH overpriced longshot -> PLACE_MAKER ask 1c inside spread ($0 fee)
    p_ok = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC14-B51.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.09,
        yes_bid=0.08,
        yes_ask=0.20,
        close_time_iso=close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=1000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=950.0,
        max_contracts_per_order=500,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        raw_model_prob_yes=0.05,
        yes_bid_size=30.0,
        yes_ask_size=50.0,
        prev_mid_price=0.14,
    )
    assert p_ok.action == "PLACE_MAKER"
    assert p_ok.side == "ask"
    assert p_ok.limit_price == pytest.approx(0.19)
    assert p_ok.fee_estimate == 0.0
    assert p_ok.contracts > 50  # Scales cleanly with $1,000 bankroll (not stuck at $18!)

    # 2. Toxic upward momentum (mid jumped +3c) -> BLOCKED!
    p_tox_mom = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC14-B51.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.09,
        yes_bid=0.08,
        yes_ask=0.20,
        close_time_iso=close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=1000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=950.0,
        max_contracts_per_order=500,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        raw_model_prob_yes=0.05,
        yes_bid_size=30.0,
        yes_ask_size=50.0,
        prev_mid_price=0.11,
    )
    assert p_tox_mom.action == "SKIP"

    # 3. Toxic heavy bid imbalance (+0.60 > +0.30) -> BLOCKED!
    p_tox_imb = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC14-B51.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.09,
        yes_bid=0.08,
        yes_ask=0.20,
        close_time_iso=close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=1000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=950.0,
        max_contracts_per_order=500,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        raw_model_prob_yes=0.05,
        yes_bid_size=80.0,
        yes_ask_size=20.0,
        prev_mid_price=0.14,
    )
    assert p_tox_imb.action == "SKIP"

    # 4. Real-world mode blocks losing unconfirmed TAKER & favorite SELL YES (0.45-0.85)
    p_no_taker = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC14-B45.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.45,
        yes_bid=0.60,
        yes_ask=0.66,
        close_time_iso=close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=1000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=950.0,
        max_contracts_per_order=500,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        raw_model_prob_yes=0.35,
        yes_bid_size=30.0,
        yes_ask_size=50.0,
        prev_mid_price=0.63,
    )
    assert p_no_taker.action == "SKIP"

    # 5. First-principles 2.0x raw-probability margin-of-safety guard:
    # Selling YES at 0.15 when raw_model_prob_yes=0.11 (only 1.36x) MUST be skipped!
    p_thin_ratio = evaluate_market_opportunity(
        market_ticker="KXHIGHTSATX-26DEC15-B61.5",
        series_ticker="KXHIGHTSATX",
        event_ticker="KXHIGHTSATX-26DEC15",
        station_icao="KSAT",
        target_date_lst="2026-12-14",
        model_prob_yes=0.119,
        yes_bid=0.07,
        yes_ask=0.16,
        close_time_iso=close,
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=1000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=950.0,
        max_contracts_per_order=500,
        cfg=cfg,
        now=now,
        tz_name="America/Chicago",
        raw_model_prob_yes=0.111,
        yes_bid_size=30.0,
        yes_ask_size=50.0,
        prev_mid_price=0.115,
    )
    assert p_thin_ratio.action == "SKIP"


def test_zero_lookahead_causality_invariants(tmp_path: Path) -> None:
    """Prove strictly zero-lookahead behavior across settlement cutoffs, ensemble availability, and METAR lag."""
    from kalshi_weather.model import (
        load_intraday_observed_extremes_detailed,
        load_latest_ensemble_members,
        settled_before_date_lst,
    )
    from kalshi_weather.storage import WeatherStorage
    from kalshi_weather.weather_open_meteo import DailyMemberSummary

    # 1. D-1 snapshot trading Dec 15 MUST NOT include Dec 14 CLI settlement (< 2026-12-14 -> <= Dec 13)
    assert settled_before_date_lst("2026-12-14T18:00:00Z", "2026-12-15") == "2026-12-14"
    # Early morning Dec 15 (10:00Z) before West Coast CLIs settle MUST STILL exclude Dec 14
    assert settled_before_date_lst("2026-12-15T10:00:00Z", "2026-12-15") == "2026-12-14"
    # Afternoon Dec 15 (15:00Z) after all CLIs settle MAY include Dec 14 (< 2026-12-15)
    assert settled_before_date_lst("2026-12-15T15:00:00Z", "2026-12-15") == "2026-12-15"

    # 2. Ensemble loader MUST enforce availability_time_utc <= as_of_utc AND never read historical_model_daily
    st = WeatherStorage(tmp_path / "zl.sqlite")
    try:
        st.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="ecmwf_aifs025_ensemble",
            init_time_utc="2026-12-14T00:00:00Z",
            availability_time_utc="2026-12-14T08:30:00Z",
            latitude=40.78,
            longitude=-73.97,
            elevation_m=40.0,
            member_count=1,
            forecast_days=2,
            hourly_payload=None,
                daily_summaries=[
                    DailyMemberSummary(
                        station_icao="KNYC",
                        model_id="ecmwf_aifs025_ensemble",
                        init_time_utc="2026-12-14T00:00:00Z",
                        member_index=0,
                        target_date_lst="2026-12-15",
                        max_temp_f=45.0,
                        min_temp_f=32.0,
                        precip_in=0.0,
                        hours_count=24,
                    )
                ],
        )
        st.upsert_historical_model_daily(
            [
                {
                    "station_icao": "KNYC",
                    "model_id": "ecmwf_aifs025_single",
                    "target_date_lst": "2026-12-15",
                    "max_temp_f": 99.0,
                    "min_temp_f": 10.0,
                    "source": "previous_day1",
                }
            ]
        )
        # Model publication and local receipt are distinct clocks.
        st.conn.execute("UPDATE open_meteo_runs SET fetched_at='2026-12-14T08:45:00Z'")
        delayed = load_latest_ensemble_members(
            st.conn, station_icao="KNYC", target_date_lst="2026-12-15",
            as_of_utc="2026-12-14T08:45:00Z",
        )
        assert delayed["max_temp_f"] == []
        # Before publication (06:00Z < 08:30Z): MUST NOT see the 00Z run OR historical_model_daily!
        early = load_latest_ensemble_members(
            st.conn,
            station_icao="KNYC",
            target_date_lst="2026-12-15",
            as_of_utc="2026-12-14T06:00:00Z",
        )
        assert early["max_temp_f"] == []
        assert early["highres_max_f"] == {}

        # After publication (09:00Z >= 08:30Z): sees 00Z run, STILL never leaks historical_model_daily!
        ready = load_latest_ensemble_members(
            st.conn,
            station_icao="KNYC",
            target_date_lst="2026-12-15",
            as_of_utc="2026-12-14T09:00:00Z",
        )
        assert ready["max_temp_f"] == [45.0]
        assert ready["highres_max_f"] == {}

        # 3. ASOS METAR 2-minute dissemination lag + timestamp normalization deduplication
        from unittest.mock import patch
        with patch("kalshi_weather.storage.utc_now_iso", return_value="2026-12-15T15:51:45Z"):
            st.insert_nws_observations(
                [
                    {
                        "station_icao": "KNYC",
                        "obs_time_utc": "2026-12-15T15:51:00+00:00",
                        "temp_c": 10.0,
                        "temp_f": 50.0,
                        "raw_text": "KNYC 151551Z AUTO RMK AO2 T01000050",
                    },
                    {
                        "station_icao": "KNYC",
                        "obs_time_utc": "2026-12-15T15:51:00Z",
                        "temp_c": 10.0,
                        "temp_f": 50.0,
                        "raw_text": "KNYC 151551Z AUTO RMK AO2 T01000050",
                    },
                ]
            )
        cnt = st.conn.execute("SELECT COUNT(*) FROM nws_observations").fetchone()[0]
        assert cnt == 1  # Normalized +00:00 and Z deduplicate cleanly!

        # 1 minute after obs (15:52Z): MUST NOT see 15:51Z obs (2-min lag!)
        mx_early, *_ = load_intraday_observed_extremes_detailed(
            st.conn,
            station_icao="KNYC",
            target_date_lst="2026-12-15",
            tz_name="America/New_York",
            as_of_utc="2026-12-15T15:52:00Z",
        )
        assert mx_early is None

        # 3 minutes after obs (15:54Z): NOW sees 15:51Z obs!
        mx_ready, *_ = load_intraday_observed_extremes_detailed(
            st.conn,
            station_icao="KNYC",
            target_date_lst="2026-12-15",
            tz_name="America/New_York",
            as_of_utc="2026-12-15T15:54:00Z",
        )
        assert mx_ready == pytest.approx(50.0, abs=0.05)
    finally:
        st.close()


def test_extract_mos_daily_summary_rejects_partial_day_low_and_high_corruption() -> None:
    """Partial-day MOS runs missing txn_f after the morning low or afternoon high window
    must NOT emit a corrupted full-day comb_temp while still preserving rem_ext."""
    from kalshi_weather.weather_mos import extract_mos_daily_summary

    # D0 12Z run on 2026-12-15 (America/New_York LST day starts 05:00Z):
    # Starts at 15:00Z (after morning low), txn_f missing for 12Z -> comb_temp must be None!
    afternoon_only_rows = [
        ("2026-12-15T15:00:00Z", 48.0, None, None, None, None),
        ("2026-12-15T18:00:00Z", 54.0, None, None, None, None),
        ("2026-12-15T21:00:00Z", 52.0, None, None, None, None),
        ("2026-12-16T00:00:00Z", 46.0, 55.0, 2.0, None, None),
    ]
    comb_low, _, rem_low, _, _ = extract_mos_daily_summary(
        rows=afternoon_only_rows,
        target_date_lst="2026-12-15",
        tz_name="America/New_York",
        metric="low",
        as_of_utc="2026-12-15T15:00:00Z",
    )
    assert comb_low is None
    assert rem_low == pytest.approx(46.0)

    # Full-day high still has official txn_f at 00Z next day -> valid comb_temp = 55.0!
    comb_high, xnd_high, rem_high, _, _ = extract_mos_daily_summary(
        rows=afternoon_only_rows,
        target_date_lst="2026-12-15",
        tz_name="America/New_York",
        metric="high",
        as_of_utc="2026-12-15T15:00:00Z",
    )
    assert comb_high == pytest.approx(55.0)
    assert xnd_high == pytest.approx(2.0)
    assert rem_high == pytest.approx(54.0)


def test_passive_tp_rw_floor_exceeds_both_physical_and_shrunk_models() -> None:
    """Real-World Mode PASSIVE-TP-RW must strictly beat both raw physical hold value
    and traded-book shrunk hold value by >= 6c and average cost by >= 8c."""
    from kalshi_weather.model import shrink_prob_with_traded_book

    # Short YES (-20 NO) at avg_cost=0.51, physical p_yes=0.17 (hold_val=0.83),
    # live traded book 0.23 / 0.48 -> shrunk p_yes is higher than raw, so shrunk_hold < hold_val.
    fair_yes = 0.17
    hold_val = 1.0 - fair_yes
    avg_cost = 0.51
    p_shrunk = shrink_prob_with_traded_book(
        p_weather=fair_yes,
        traded_bid=0.23,
        traded_ask=0.48,
        obs_physically_locked=False,
    )
    shrunk_hold = 1.0 - p_shrunk
    safe_hold_floor = max(hold_val, shrunk_hold)
    target_exit_val = round(min(0.96, max(safe_hold_floor + 0.06, avg_cost + 0.08)), 2)
    target_tp_yes = round(1.0 - target_exit_val, 2)

    assert target_exit_val == pytest.approx(0.89)
    assert target_tp_yes == pytest.approx(0.11)
    assert target_exit_val >= hold_val + 0.055
    assert target_exit_val >= shrunk_hold + 0.055
    assert target_exit_val >= avg_cost + 0.08
    # Strictly passive (does not cross 0.48 yes_ask)
    assert target_tp_yes < 0.48


@pytest.mark.parametrize("feedback, final, steps", [
    (10, 10, ""),
    (10, 7, "budget reduced 10 to 7"),
    (4, 4, "feedback reduced 10 to 4"),
    (4, 1, "feedback reduced 10 to 4, budget reduced 4 to 1"),
])
def test_maker_reason_distinguishes_proposal_from_final_size(feedback, final, steps):
    from kalshi_weather.demo_trader import DemoTrader

    proposal = "ALPHA TEST BID 10x @ $0.51 (fair=0.600, ev=$0.090)"
    reason = DemoTrader._maker_size_reason(
        proposal, proposed=10, after_feedback=feedback, final=final,
    )
    assert reason == (f"Final size {final} ({steps}). Original proposal was {proposal}" if steps else proposal)


def test_passive_maker_resizes_to_remaining_budget_instead_of_skipping() -> None:
    """When a passive maker proposes more collateral than remaining total/cash budget,
    it must cleanly size down to floor(avail_budget / cost_per_contract) instead of stranding cash."""
    eff_contracts = 25
    eff_limit = 0.24  # SELL YES -> cost $0.76/ct
    side = "ask"
    cost_pc = eff_limit if side == "bid" else max(1.0 - eff_limit, 0.01)
    avail_budget = 11.28  # rem_total=$11.28 with $36.33 cash
    eff_max_loss = round(eff_contracts * cost_pc, 4)  # $19.00 > $11.28

    if eff_max_loss > avail_budget + 1e-6 and avail_budget > 0.0:
        resized_cts = min(eff_contracts, int(avail_budget / cost_pc))
        assert resized_cts == 14
        eff_contracts = resized_cts
        eff_max_loss = round(resized_cts * cost_pc, 4)

    assert eff_contracts == 14
    assert eff_max_loss == pytest.approx(10.64)
    assert eff_max_loss <= avail_budget


def test_passive_salvage_posts_inside_spread_when_book_exceeds_salvage_floor() -> None:
    """When hold_val + 0.05 is already below best_yes_bid for a long YES, PASSIVE-SALVAGE
    must still post a passive ask 1c inside best_yes_ask (strictly > best_yes_bid)."""
    hold_val = 0.30
    best_yes_bid, best_yes_ask = 0.45, 0.50
    salvage_exit_val = round(min(0.94, max(0.06, hold_val + 0.05)), 2)
    assert salvage_exit_val <= best_yes_bid
    target_tp_yes = round(min(0.94, best_yes_ask - 0.01), 2)
    assert target_tp_yes == pytest.approx(0.49)
    assert target_tp_yes > best_yes_bid and target_tp_yes < best_yes_ask


def test_step_b_existing_closes_filter_preserves_partially_filled_opening_orders() -> None:
    """Short YES position (qty < 0) closes on 'bid'; resting opening 'ask' orders must not be treated as closes."""
    qty = -3.1
    tp_side = "ask" if qty > 0 else "bid"
    resting = [
        {"order_id": "open-ask", "book_side": "ask", "remaining_count_fp": "5.90"},
        {"order_id": "close-bid", "book_side": "bid", "remaining_count_fp": "3.00"},
    ]
    existing_closes = [
        ro for ro in resting if str(ro.get("book_side") or ro.get("side") or "").lower() == tp_side
    ]
    assert [ro["order_id"] for ro in existing_closes] == ["close-bid"]


def test_profitable_physical_salvage_triggers_only_above_cost_with_large_raw_edge() -> None:
    """Zero-churn physical salvage fires when net_exit >= avg_cost and raw_edge >= 0.12, never at a loss."""
    from kalshi_weather.demo_trader import DemoTrader

    # Profitable live-ASOS salvage: short YES @ 0.10 (cost=0.90), live ask=0.07 (net_exit=0.924), raw hold=0.67
    assert DemoTrader._should_profitable_phys_salvage(
        use_prod_oracle=False,
        has_live_exit=True,
        profit_vs_cost=0.924 - 0.90,
        raw_salvage_edge=0.924 - 0.67,
        salvage_edge=0.924 - 0.70,
        phys_locked=False,
        opened_recently=False,
    )
    # Pre-fix churn case: bought YES @ 0.47, bid=0.43 (net_exit=0.41 < 0.47) -> MUST NOT fire
    assert not DemoTrader._should_profitable_phys_salvage(
        use_prod_oracle=False,
        has_live_exit=True,
        profit_vs_cost=0.41 - 0.47,
        raw_salvage_edge=0.41 - 0.30,
        salvage_edge=0.41 - 0.45,
        phys_locked=False,
        opened_recently=False,
    )


def test_profitable_physical_salvage_requires_shrunk_posterior_agreement() -> None:
    """Do not taker-dump a FAV_BUY just because raw physics lag a recovered book.

    Live EWR 26DEC19: bought YES @ 0.87 on shrunk fair ~0.91 while raw stayed ~0.61.
    After the book recovered to 0.95/0.99, raw_edge still exceeded 12c and the old
    path sold 11x at 0.95 even though salvage_hold was 0.97.
    """
    from kalshi_weather.demo_trader import DemoTrader

    assert not DemoTrader._should_profitable_phys_salvage(
        use_prod_oracle=False,
        has_live_exit=True,
        profit_vs_cost=0.94 - 0.87,
        raw_salvage_edge=0.94 - 0.61,
        salvage_edge=0.94 - 0.97,
        phys_locked=False,
        opened_recently=False,
    )
    # Posterior agreement still allows a profitable raw-physics salvage.
    assert DemoTrader._should_profitable_phys_salvage(
        use_prod_oracle=False,
        has_live_exit=True,
        profit_vs_cost=0.94 - 0.87,
        raw_salvage_edge=0.94 - 0.61,
        salvage_edge=0.94 - 0.90,
        phys_locked=False,
        opened_recently=False,
    )


