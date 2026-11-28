"""Unit tests for the scale of reliability of the road allocation (MULTIYEAR_PLAN.md §6.10, H8d)."""

import numpy as np
import pandas as pd
import pytest
from validate_heavy_duty_scales import census_scale, null_errors, scale_errors


def labels(n: int) -> dict[str, np.ndarray]:
    """Counts in 4 corridors, 2 NUTS-3 and 1 NUTS-2 region."""
    i = np.arange(n)
    return {
        "count": i.astype(str),
        "corridor": (i % 4).astype(str),
        "NUTS-3": (i % 2).astype(str),
        "NUTS-2": np.zeros(n).astype(str),
    }


def test_perfect_model_up_to_a_national_factor_has_no_error():
    """The national ratio is divided out: a model at half the counts everywhere has error factor 1."""
    count = np.arange(1.0, 13.0)
    out = scale_errors(count, 0.5 * count, np.ones(12), labels(12))
    assert out["count"][0] == pytest.approx(1.0)
    assert out["corridor"][1] == pytest.approx(1.0)


def test_summing_reduces_independent_errors():
    """Random errors at single counts shrink in corridor sums."""
    rng = np.random.default_rng(1)
    count = 10 ** rng.uniform(1, 3, 400)
    model = count * 2 ** rng.normal(0, 1, 400)
    out = scale_errors(count, model, np.ones(400), labels(400))
    assert out["corridor"][0] < out["count"][0]


def test_null_keeps_the_values_within_groups():
    """Shuffling within groups of one count each changes nothing."""
    count = np.arange(1.0, 13.0)
    model = count[::-1].copy()
    null = null_errors(count, model, np.ones(12), np.arange(12), labels(12), draws=3)
    assert null.groupby("level")["factor"].nunique().max() == 1


def test_census_scale_compares_shares():
    """Model and length baseline are compared as shares of the census total."""
    table = pd.DataFrame(
        {"census": [10.0, 30.0], "model": [1.0, 3.0], "length": [3.0, 1.0]},
        index=["UKC11", "UKD11"],
    )
    out = census_scale(table).set_index(["level", "series"])
    assert out.loc[("NUTS-3", "model"), "factor"] == pytest.approx(1.0)
    assert out.loc[("NUTS-3", "length"), "factor"] == pytest.approx(3.0)
