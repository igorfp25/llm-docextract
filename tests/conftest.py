"""Fixtures applied to every test."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from llm_docextract.config import ENV_PREFIX, get_settings

# The Anthropic SDK reads these variables when an argument is not passed.
_ISOLATED_PREFIXES = (ENV_PREFIX, "ANTHROPIC_")


@pytest.fixture(autouse=True)
def isolated_environment(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[None]:
    """Make every test independent of the machine it runs on.

    Package and SDK variables are removed from the environment, and the working
    directory becomes an empty folder, so no ``.env`` file is found. Tests marked
    ``live`` are exempt: they use the real configuration on purpose.
    """
    if request.node.get_closest_marker("live") is None:
        for name in list(os.environ):
            if name.upper().startswith(_ISOLATED_PREFIXES):
                monkeypatch.delenv(name)
        monkeypatch.chdir(tmp_path)

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
