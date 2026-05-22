"""Benchmark models for DFM evaluation.

Random Walk: one-liner baseline — hardest to beat.
Used as the absolute lower bound; if DFM can't beat RW, nothing can.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def random_walk_nowcast(y: pd.Series) -> pd.Series:
    """Random walk: next period = last observed value."""
    return y.shift(1)


def compute_rw_errors(y: pd.Series) -> pd.Series:
    """RW forecast errors (actual - predicted)."""
    return y - random_walk_nowcast(y)
