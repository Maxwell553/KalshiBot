"""Outcome-free checks for a complete daily high/low temperature event."""
from math import inf, isfinite

from ..stations import is_celsius_contract
from ..collector import parse_event_target_date
from ..model import BracketSpec, bracket_bounds_f


def complete_temperature(tickers, meta):
    """Require exact contract identities and contiguous integer ranges, including both tails."""
    names = list(tickers)
    if len(names) < 3 or len(set(names)) != len(names):
        return False
    ranges, identities = [], set()
    try:
        for tk in names:
            m = meta[tk]
            event, series = m["event_ticker"], m["series_ticker"]
            day, station, tz = m["target_date_lst"], m["station_icao"], m["timezone"]
            if (is_celsius_contract(series, m) or not series.startswith(("KXHIGH","KXLOWT")) or not event.startswith(series+"-")
                    or not station or not tz or not day or parse_event_target_date(event) != day):
                return False
            identities.add((series,event,station,day,tz))
            kind, lo, hi = m["strike_type"], m["floor_strike"], m["cap_strike"]
            values = tuple(v for v in (lo,hi) if v is not None)
            if any(type(v) not in (float,int) or not isfinite(v) or not float(v).is_integer() for v in values):
                return False
            if kind == "between" and lo is not None and hi is not None and lo <= hi:
                suffix = f"B{(lo+hi)/2:g}"
            elif kind == "less" and lo is None and hi is not None:
                suffix = f"T{hi:g}"
            elif kind == "greater" and hi is None and lo is not None:
                suffix = f"T{lo:g}"
            else:
                return False
            if tk != f"{event}-{suffix}":
                return False
            ranges.append(bracket_bounds_f(BracketSpec(tk,kind,lo,hi)))
    except (KeyError,TypeError,AttributeError,ValueError,OverflowError):
        return False
    ranges.sort()
    return (len(identities)==1 and ranges[0][0] == -inf and ranges[-1][1] == inf
            and all(left[1] == right[0] for left,right in zip(ranges,ranges[1:])))
