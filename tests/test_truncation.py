"""The truncation test: automatic detection of look-ahead bias in features (plan test 10.2).

Role in the project
-------------------
This is the most important test in the project. A feature that accidentally
uses future data (a centred window, a mean over the whole series, a wrong
shift) makes results look unrealistically good, and such bugs are almost
invisible when reading code. CLAUDE.md rule 2: every new feature is added to
the FEATURES registry below in the same commit as the feature itself.

The idea
--------
A feature f turns the data x[1..T] into one value f[t] per day. It is free of
look-ahead ("causal") if the value at t depends only on data up to and
including day t:   f[t] = g(x[1], ..., x[t]).

That can be tested directly. Compute the feature on data CUT OFF after day t,
and compare its last value with the value at t computed on the FULL series:

    f(x[1..t])[t]  ==  f(x[1..T])[t]      for every tested t.

If the feature looks at x[t+1] or later, the two differ: the truncated data
simply has no future to look at.

How it is done here
-------------------
- Synthetic data (a seeded random walk with the same column names as
  daily.parquet), so the test runs in CI without downloaded data.
- About 30 random positions t (seed from the config) plus edge cases: the first
  rows, the rows where 22-day windows are just becoming full, the EWMA start
  (rows 62-64, around the 63-day burn-in), and the last row.
- Values are compared with relative tolerance 1e-10, and NaN equals NaN.
  The tolerance is needed because pandas updates rolling sums incrementally
  (add the new value, subtract the old one), so the last decimal can depend on
  where the series starts. That is rounding, not leakage; real leaks change
  values by many orders of magnitude more.

The test tests itself
---------------------
A test that never fails proves nothing. So the file also contains controls with
known answers: one trailing feature that must PASS, and three leaking features
that must be CAUGHT (the forward-looking target, a centred window, and a
standardization with full-sample mean and standard deviation).

Limitations (necessary, not sufficient)
---------------------------------------
- Parameters estimated OUTSIDE the feature function (e.g. epsilon or the Kalman
  q fitted on the whole series and passed in as a number) are not caught: the
  function itself is then causal. Such parameters are fitted on training data
  only, by the walk-forward engine (plan 4.1, CLAUDE.md rule 5).
- A feature that leaks only on a few specific dates could slip through if none
  of them is tested. Ordinary coding errors leak on every day and are caught.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volforecast.data.preprocessing import log_returns
from volforecast.features.ewma import ewma_variance
from volforecast.features.market import vix_variance
from volforecast.features.realized import rolling_realized_variance
from volforecast.features.targets import realized_variance
from volforecast.utils.config import load_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
SEED = load_config(CONFIG)["seed"]  # random seeds come from the config
N_DAYS = 300  # length of the synthetic series
N_RANDOM_POSITIONS = 30
RTOL = 1e-10  # relative tolerance for "equal" (see module docstring)


# ---------------------------------------------------------------------------
# Test machinery
# ---------------------------------------------------------------------------


def make_daily(n: int = N_DAYS) -> pd.DataFrame:
    """Synthetic daily table with the same column names as daily.parquet.

    SPY's price is a random walk: daily log returns are drawn from N(0, 0.01^2)
    and C[t] = 100 * exp(r[1] + ... + r[t]). VIX is a random walk on the log
    scale around 20 (always positive). Columns are added here when new
    features need them.
    """
    rng = np.random.default_rng(SEED)
    r = rng.normal(0.0, 0.01, size=n)
    index = pd.bdate_range("2010-01-04", periods=n, name="Date")
    df = pd.DataFrame({"SPY_Close": 100 * np.exp(np.cumsum(r))}, index=index)
    df["SPY_ret"] = log_returns(df["SPY_Close"])
    df["VIX_Close"] = 20 * np.exp(np.cumsum(rng.normal(0.0, 0.05, size=n)))
    return df


def positions_to_test(n: int) -> list[int]:
    """The row positions t to test: fixed edge cases plus random positions."""
    edge_cases = [0, 1, 2, 5, 21, 22, 23, 62, 63, 64, n - 1]
    rng = np.random.default_rng(SEED + 1)  # a different stream than the data
    random = rng.choice(n, size=N_RANDOM_POSITIONS, replace=False).tolist()
    return sorted(set(edge_cases + random))


def values_equal(a: float, b: float) -> bool:
    """True if both are NaN, or both are numbers equal up to the relative tolerance."""
    if np.isnan(a) or np.isnan(b):
        return bool(np.isnan(a) and np.isnan(b))  # NaN only "equals" NaN
    return bool(np.isclose(a, b, rtol=RTOL, atol=0.0))


def truncation_mismatches(feature, df: pd.DataFrame, positions: list[int]) -> list[int]:
    """Return every position t where the feature's value depends on data after t.

    For each t:
    - full value:      feature computed on ALL rows, read at row t
    - truncated value: feature computed on rows 0..t only (df.iloc[: t + 1]),
                       read at its last row (which is row t)
    A causal feature gives the same value both ways. An empty list = passed.
    """
    full = feature(df)
    mismatches = []
    for t in positions:
        truncated_value = feature(df.iloc[: t + 1]).iloc[-1]
        if not values_equal(truncated_value, full.iloc[t]):
            mismatches.append(t)
    return mismatches


# ---------------------------------------------------------------------------
# The registry: every feature of the project goes here (CLAUDE.md rule 2).
# Each entry maps a name to a function: daily table -> one value per day.
# ---------------------------------------------------------------------------

FEATURES = {
    "SPY log return": lambda df: log_returns(df["SPY_Close"]),
    # HAR components (features/realized.py): mean of r^2 over the last 1, 5, 22 days.
    "rv_1d": lambda df: rolling_realized_variance(df["SPY_ret"], 1),
    "rv_5d": lambda df: rolling_realized_variance(df["SPY_ret"], 5),
    "rv_22d": lambda df: rolling_realized_variance(df["SPY_ret"], 22),
    # EWMA variance (features/ewma.py), starting after the 63-day burn-in.
    "ewma_var": lambda df: ewma_variance(df["SPY_ret"], lam=0.94, start=63),
    # VIX as a 5-day variance (features/market.py).
    "vix_var": lambda df: vix_variance(df["VIX_Close"], horizon=5),
}


@pytest.mark.parametrize("name", list(FEATURES))
def test_feature_has_no_lookahead(name: str) -> None:
    df = make_daily()
    assert truncation_mismatches(FEATURES[name], df, positions_to_test(len(df))) == []


# ---------------------------------------------------------------------------
# Controls: prove that the machinery passes what is clean and catches leaks.
# ---------------------------------------------------------------------------


def test_positive_control_trailing_window_passes() -> None:
    # Mean of r^2 over the last 22 days (t-21..t): uses only the past.
    # Also shows that rounding in pandas' rolling sums stays within RTOL.
    def trailing_mean(df):
        return (df["SPY_ret"] ** 2).rolling(22).mean()

    df = make_daily()
    assert truncation_mismatches(trailing_mean, df, positions_to_test(len(df))) == []


def test_negative_control_target_is_caught() -> None:
    # RV[t] = r[t+1]^2 + ... + r[t+5]^2 looks five days ahead by definition.
    # On the full series RV[t] is a number for every t <= n-6; on data cut at t
    # it is NaN (no future). So EXACTLY those positions must be flagged.
    def target(df):
        return realized_variance(df["SPY_ret"], horizon=5)

    df = make_daily()
    positions = positions_to_test(len(df))
    expected = [t for t in positions if t <= len(df) - 6]
    assert truncation_mismatches(target, df, positions) == expected


def test_negative_control_centred_window_is_caught() -> None:
    # A common coding mistake: center=True makes the window t-2..t+2,
    # i.e. it uses two future days.
    def centred_mean(df):
        return (df["SPY_ret"] ** 2).rolling(5, center=True).mean()

    df = make_daily()
    assert truncation_mismatches(centred_mean, df, positions_to_test(len(df)))


def test_negative_control_full_sample_standardization_is_caught() -> None:
    # No future ROW is used directly, but the mean and standard deviation of the
    # WHOLE series contain the future. This is the leak CLAUDE.md rule 5 forbids
    # (scaling must be fitted on training data only).
    def standardized(df):
        r = df["SPY_ret"]
        return (r - r.mean()) / r.std()

    df = make_daily()
    assert truncation_mismatches(standardized, df, positions_to_test(len(df)))
