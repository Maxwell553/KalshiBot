"""Recheck the approved entry limits on the same book used for post-only validation."""
from dataclasses import dataclass
import math

from .alpha_strategy import AlphaStrategyConfig, apply_alpha_liquidity_clip


class EntryBookMoved(Exception):
    """A changed market invalidated an opening proposal before any order was reserved."""


@dataclass(frozen=True)
class EntryBookCheck:
    cfg: AlphaStrategyConfig
    scored_bid: float
    scored_ask: float
    inputs: dict

    def verify(self, yes, no, *, side: str, series: str, contracts: int) -> None:
        if not yes or not no:
            raise EntryBookMoved("Book no longer two-sided")
        bid, bid_size = map(float, yes)
        ask, ask_size = float(1 - no[0]), float(no[1])
        if not math.isfinite(bid_size + ask_size) or min(bid_size, ask_size) <= 0:
            raise ValueError("Invalid displayed depth")
        self.inputs["recheck"] = dict(bid=bid, ask=ask, bid_size=bid_size, ask_size=ask_size)
        if not .01 <= bid < ask <= .99:
            raise EntryBookMoved("Book no longer two-sided in the entry range")
        if self.cfg.max_maker_spread is not None and ask - bid > self.cfg.max_maker_spread + 1e-9:
            raise EntryBookMoved("Entry spread widened")

        # Include the scored book itself. Two small moves can breach the
        # original window limit even when the final step alone would pass.
        buy = side == "bid"
        mid = .5 * (bid + ask)
        refs = [.5 * (self.scored_bid + self.scored_ask)]
        for key in ("prev_mid", "window_max_mid" if buy else "window_min_mid"):
            if self.inputs.get(key) is not None:
                refs.append(self.inputs[key])
        adverse = max(refs) - mid if buy else mid - min(refs)
        if adverse > self.cfg.max_mid_delta:
            raise EntryBookMoved("Adverse midpoint movement")
        imbalance = (bid_size - ask_size) / (bid_size + ask_size)
        if (-imbalance if buy else imbalance) > self.cfg.max_book_imbalance:
            raise EntryBookMoved("Adverse book imbalance")
        if apply_alpha_liquidity_clip(
            contracts, displayed_size=bid_size if buy else ask_size,
            series_ticker=series, alpha_cfg=self.cfg,
        ) < contracts:
            raise EntryBookMoved("Displayed depth no longer supports order size")
