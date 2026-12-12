from __future__ import annotations

import re
from functools import cache

import pytest

from dropout_sensitivity.evaluate import replicate_study
from dropout_sensitivity.simulate import simulate_trial

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    """Strip ANSI codes and collapse whitespace before asserting on CLI output."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


@cache
def cached_study(n_rep: int, m: int, mechanism: str, seed0: int, with_j2r: bool):
    return replicate_study(n_rep, m, mechanism, seed0=seed0, with_j2r=with_j2r)


@pytest.fixture(scope="session")
def mnar_trial():
    return simulate_trial(4, "mnar")


@pytest.fixture(scope="session")
def mar_trial():
    return simulate_trial(4, "mar")
