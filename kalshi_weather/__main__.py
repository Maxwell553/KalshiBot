"""Allow running via `python -m kalshi_weather`."""

from kalshi_weather.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
