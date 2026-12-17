"""Freeze the exact weather features consumed by one prospective pricing sweep.

The archive contains model inputs after the as-of filters, including calibration
and station adjustments. Repricing has no database or network fallback.
"""
from dataclasses import asdict, is_dataclass
from datetime import datetime
import json

from .model import CalibrationParams, RemainingRainGuidance
from .weather_mos import MosGuidance

_BIASES = {"load_station_bias_adjustments", "load_rolling_model_station_biases"}
_RECORDS = {"load_mos_guidance": MosGuidance, "load_remaining_day_rain_guidance": RemainingRainGuidance}
_CAL = "load_empirical_calibrations"
_METHODS = _BIASES | _RECORDS.keys() | {
    _CAL, "load_ensemble_members", "load_nws_point_forecast",
    "load_intraday_observed_extremes_detailed", "load_remaining_day_nowcast_extreme",
}


def _encode(item):
    if isinstance(item, datetime):
        return item.isoformat()
    if is_dataclass(item):
        return asdict(item)
    raise TypeError("Unexpected weather input type")


def _freeze(method, value):
    if method in _BIASES:
        value = [[station, metric, adjustment] for (station, metric), adjustment in value.items()]
    return json.loads(json.dumps(value, default=_encode, allow_nan=False))


def _restore(method, value):
    if method in _BIASES:
        return {(station, metric): adjustment for station, metric, adjustment in value}
    if method in _RECORDS:
        return _RECORDS[method](**value)
    if method == _CAL:
        return {metric: CalibrationParams(**params) for metric, params in value.items()}
    return value


class WeatherSnapshot:
    """Memoize feature requests by their full arguments at exactly one cutoff."""

    def __init__(self, cutoff, *, reader=None, records=None):
        if cutoff.tzinfo is None or (reader is None) == (records is None):
            raise ValueError("Provide a UTC cutoff and either a reader or frozen records")
        self.cutoff = cutoff
        self.reader = reader
        self.records = {} if records is None else records
        self.used = set()

    def __getattr__(self, name):
        if name not in _METHODS:
            raise AttributeError(name)

        def load(*args, **kwargs):
            at = kwargs.get("as_of_dt")
            if at is None:
                at = next((v for v in args if isinstance(v, datetime)), None)
            if at != self.cutoff:
                raise ValueError("Weather request outside frozen cutoff")
            key = json.dumps([name, args, kwargs], sort_keys=True, default=_encode, allow_nan=False)
            if key not in self.records:
                if self.reader is None:
                    raise ValueError(f"Missing frozen input for {name}")
                result = getattr(self.reader, name)(*args, **kwargs)
                self.records[key] = _freeze(name, result)
            self.used.add(key)
            return _restore(name, self.records[key])
        return load
