import numpy as np
import pandas as pd
import pytest
from tdf_pipeline.analytics.correlations import compute_lagged_correlations, get_family


def test_get_family():
    assert get_family("supermerc_ventas_total") == "supermerc"
    assert get_family("supermerc_almacen") == "supermerc"
    assert get_family("empleo_comercio") == "empleo"
    assert get_family("salario_sector_comercio") == "salario"
    assert get_family("aereo_ushuaia_desembarcados") == "aereo"
    assert get_family("tasa_desocupacion") == "tasa"
    assert get_family("recaudacion_total") == "recaudacion_total"  # no prefix list match, splits but not in list
    assert get_family("random_var") == "random_var"


def test_compute_lagged_correlations_basic():
    # Create synthetic stationary dataset
    np.random.seed(42)
    dates = pd.date_range(start="2020-01-01", periods=48, freq="MS")
    
    # x is a random normal series
    x = np.random.normal(0, 1, 48)
    # y is x shifted by 2 months (lag = 2) plus some noise
    y = np.zeros(48)
    y[2:] = x[:-2] * 0.8 + np.random.normal(0, 0.2, 46)
    
    df = pd.DataFrame(
        {
            "supermerc_ventas_total": y,
            "turismo_aereo_pasajeros": x,
        },
        index=dates
    )
    
    # Mock transforms metadata
    meta = pd.DataFrame([
        {"label": "supermerc_ventas_total", "block": "demanda_interna"},
        {"label": "turismo_aereo_pasajeros", "block": "turismo"}
    ])
    
    corr_df = compute_lagged_correlations(
        df,
        max_lag=4,
        transforms_df=meta
    )
    
    assert not corr_df.empty
    
    # Check schema
    expected_cols = [
        "target_series_uid", "predictor_series_uid", "lag_periods",
        "corr", "p_value", "n_obs", "relation_type", "target_block",
        "predictor_block", "corr_abs"
    ]
    for col in expected_cols:
        assert col in corr_df.columns
        
    # Check that the highest correlation is for target=supermerc_ventas_total, predictor=turismo_aereo_pasajeros, lag=2
    sub = corr_df[
        (corr_df["target_series_uid"] == "supermerc_ventas_total") &
        (corr_df["predictor_series_uid"] == "turismo_aereo_pasajeros")
    ]
    
    assert len(sub) > 0
    # Lag 2 should have the highest correlation coefficient
    best_row = sub.sort_values("corr_abs", ascending=False).iloc[0]
    assert best_row["lag_periods"] == 2
    assert best_row["corr"] > 0.6
    # p-value for a true correlation of 0.8 with N=46 should be highly significant (< 0.001)
    assert best_row["p_value"] < 0.01
    assert best_row["relation_type"] == "inter_sector"
    assert best_row["target_block"] == "demanda_interna"
    assert best_row["predictor_block"] == "turismo"


def test_compute_lagged_correlations_trivial_filtering():
    dates = pd.date_range(start="2020-01-01", periods=40, freq="MS")
    x = np.random.normal(0, 1, 40)
    
    # Two supermarket series (trivial/same family)
    df = pd.DataFrame(
        {
            "supermerc_ventas_total": x,
            "supermerc_carnes": x * 0.9 + np.random.normal(0, 0.1, 40),
            "turismo_aereo": x * 0.5 + np.random.normal(0, 0.5, 40),
        },
        index=dates
    )
    
    meta = pd.DataFrame([
        {"label": "supermerc_ventas_total", "block": "demanda_interna"},
        {"label": "supermerc_carnes", "block": "demanda_interna"},
        {"label": "turismo_aereo", "block": "turismo"}
    ])
    
    corr_df = compute_lagged_correlations(df, max_lag=2, transforms_df=meta)
    
    # Check that supermerc_ventas_total vs supermerc_carnes is tagged as "trivial"
    row_trivial = corr_df[
        (corr_df["target_series_uid"] == "supermerc_ventas_total") &
        (corr_df["predictor_series_uid"] == "supermerc_carnes")
    ].iloc[0]
    
    assert row_trivial["relation_type"] == "trivial"
    
    # Check that supermerc_ventas_total vs turismo_aereo is tagged as "inter_sector"
    row_inter = corr_df[
        (corr_df["target_series_uid"] == "supermerc_ventas_total") &
        (corr_df["predictor_series_uid"] == "turismo_aereo")
    ].iloc[0]
    
    assert row_inter["relation_type"] == "inter_sector"
