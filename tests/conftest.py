"""Shared synthetic transaction data for pipeline and CLI tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def synthetic_frame() -> pd.DataFrame:
    """Small IEEE-CIS-shaped frame with a learnable fraud signal."""
    rng = np.random.default_rng(7)
    n_rows = 800
    fraud = (rng.random(n_rows) < 0.12).astype(int)
    amount = rng.gamma(2.0, 40.0, n_rows) + fraud * 120.0
    frame = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n_rows + 1),
            "isFraud": fraud,
            "TransactionDT": np.sort(rng.integers(86_400, 15_811_131, n_rows)),
            "TransactionAmt": amount,
            "ProductCD": rng.choice(["W", "C", "H", "S", "R"], n_rows),
            "card1": rng.integers(1_000, 9_000, n_rows),
            "card4": rng.choice(["visa", "mastercard", "discover"], n_rows),
            "P_emaildomain": rng.choice(["gmail.com", "aol.com", None], n_rows),
            "C13": rng.integers(0, 500, n_rows),
            "V12": rng.normal(size=n_rows),
            "id_31": rng.choice(["chrome 70", "safari 10", None], n_rows),
        }
    )
    frame.loc[rng.random(n_rows) < 0.30, "C13"] = np.nan
    frame["constant_col"] = 1.0
    frame["mostly_missing"] = np.nan
    frame.loc[:9, "mostly_missing"] = 1.0
    return frame
