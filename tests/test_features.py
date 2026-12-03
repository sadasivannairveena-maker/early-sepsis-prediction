
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from features import (
    extract_features,
    MEASUREMENT_COLUMNS,
    STATIC_COLUMNS
)


@pytest.fixture
def synthetic_patient():

    rng = np.random.default_rng(42)

    df = pd.DataFrame(
        rng.normal(
            size=(30, len(MEASUREMENT_COLUMNS))
        ),
        columns=MEASUREMENT_COLUMNS
    )

    for col in STATIC_COLUMNS:
        df[col] = 1.0

    df["ICULOS"] = np.arange(2, 32)

    df["SepsisLabel"] = (
        df["ICULOS"] >= 18
    ).astype(int)

    df.loc[3:6, "HR"] = np.nan

    return df


def assert_same_features(a, b):

    pd.testing.assert_series_equal(
        pd.Series(a).sort_index(),
        pd.Series(b).sort_index(),
        check_exact=True
    )


def test_future_measurements_do_not_affect_features(
    synthetic_patient
):

    original = extract_features(synthetic_patient)

    modified = synthetic_patient.copy()

    future_mask = modified["ICULOS"] > 12

    modified.loc[
        future_mask,
        MEASUREMENT_COLUMNS + STATIC_COLUMNS
    ] = 999999.0

    modified.loc[
        future_mask,
        "SepsisLabel"
    ] = 1 - modified.loc[
        future_mask,
        "SepsisLabel"
    ]

    assert_same_features(
        original,
        extract_features(modified)
    )


def test_future_rows_can_be_deleted(
    synthetic_patient
):

    original = extract_features(synthetic_patient)

    truncated = synthetic_patient.loc[
        synthetic_patient["ICULOS"] <= 12
    ].copy()

    assert_same_features(
        original,
        extract_features(truncated)
    )


def test_label_is_not_used(synthetic_patient):

    original = extract_features(synthetic_patient)

    without_label = synthetic_patient.drop(
        columns=["SepsisLabel"]
    )

    assert_same_features(
        original,
        extract_features(without_label)
    )


def test_actual_iculos_is_used(synthetic_patient):

    result = extract_features(synthetic_patient)

    assert result["n_observation_rows"] == 11

    assert result["first_observed_hour"] == 2

    expected_hr = synthetic_patient.loc[
        synthetic_patient["ICULOS"].between(1, 12),
        "HR"
    ].dropna().iloc[-1]

    assert result["HR_last"] == expected_hr


def test_missing_measurement_handling(
    synthetic_patient
):

    patient = synthetic_patient.copy()

    patient["Lactate"] = np.nan

    result = extract_features(patient)

    assert result["Lactate_count"] == 0

    assert result["Lactate_missing_fraction"] == 1

    assert np.isnan(result["Lactate_last"])

    assert np.isnan(result["Lactate_slope"])

    assert np.isnan(result["Lactate_recency"])
