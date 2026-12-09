"""Shared test setup."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _run_in_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep MuJoCo's MUJOCO_LOG.TXT out of the project. (ARIEL's ``__data__``
    is created at import time, before any fixture runs.)"""
    monkeypatch.chdir(tmp_path)
