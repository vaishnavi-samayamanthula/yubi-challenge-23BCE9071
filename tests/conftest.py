import datetime as dt

import numpy as np
import pytest
from hypothesis import HealthCheck, settings

from bondengine import TermSheet, build_flows, pack

# Derandomised so CI runs are reproducible; still explores hundreds of cases.
settings.register_profile(
    "default", derandomize=True, max_examples=300, deadline=None, database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
settings.load_profile("default")


def packed(term: TermSheet, settle: dt.date):
    return pack([build_flows(term, settle)])


def bond(**overrides) -> TermSheet:
    base = dict(
        bond_id="T", issue_date=dt.date(2020, 1, 15), maturity_date=dt.date(2030, 1, 15),
        coupon_rate=0.08, frequency=2, day_count="ACT/ACT-ICMA",
    )
    base.update(overrides)
    return TermSheet(**base)


@pytest.fixture
def plain_bond() -> TermSheet:
    return bond()


def approx_ulp_equal(a: np.ndarray, b: np.ndarray, maxulp: int = 4) -> None:
    np.testing.assert_array_max_ulp(np.asarray(a), np.asarray(b), maxulp=maxulp)
