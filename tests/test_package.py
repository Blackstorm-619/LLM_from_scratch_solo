"""Smoke test: the package installs and imports."""

import llm


def test_package_exposes_version() -> None:
    assert isinstance(llm.__version__, str)
    assert llm.__version__ != ""
