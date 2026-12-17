"""Keep local navigation and the command inventory aligned with the checkout."""
from pathlib import Path
import re

from kalshi_weather.cli import build_parser


ROOT = Path(__file__).resolve().parents[1]


def test_documented_paths_resolve():
    pages = [ROOT / name for name in ("README.md", "AGENTS.md", "CLAUDE.md",
                                      "research/README.md", "tests/README.md")]
    pages.extend((ROOT / "docs").rglob("*.md"))
    for page in pages:
        for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "#")):
                continue
            path = (page.parent / target.partition("#")[0]).resolve()
            assert path.is_relative_to(ROOT) and path.exists(), (page, target)


def test_top_level_commands_have_an_entry_in_the_reference():
    reference = (ROOT / "docs/commands.md").read_text(encoding="utf-8")
    parser = build_parser()
    for action in parser._actions:
        if action.dest == "command":
            missing = [name for name in action.choices if f"`{name}`" not in reference]
            assert not missing
            return
    raise AssertionError("CLI command list could not be located")
