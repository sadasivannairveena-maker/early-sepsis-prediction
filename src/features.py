
import numpy as np
import pandas as pd

OBS_START = 1
OBS_END = 12

MEASUREMENT_COLUMNS = [
    "HR", "O2Sat", "Temp", "SBP",
    "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH",
    "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride",
    "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium",
    "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI",
    "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets"
]

STATIC_COLUMNS = [
    "Age", "Gender", "Unit1",
    "Unit2", "HospAdmTime"
]


def extract_features(patient_df):

    observation = patient_df.loc[
        patient_df["ICULOS"].between(
            OBS_START, OBS_END
        )
    ].sort_values("ICULOS").copy()

    if observation.empty:
        raise ValueError("Empty observation window")

    if observation["ICULOS"].duplicated().any():
        raise ValueError("Duplicate observation hours")

    features = {}

    features["n_observation_rows"] = len(observation)

    features["first_observed_hour"] = (
        observation["ICULOS"].min()
    )

    for col in STATIC_COLUMNS:

        values = observation[col].dropna()

        features[col] = (
            values.iloc[-1]
            if len(values) > 0
            else np.nan
        )

    for col in MEASUREMENT_COLUMNS:

        valid = observation.loc[
            observation[col].notna(),
            ["ICULOS", col]
        ]

        values = valid[col].to_numpy(dtype=float)
        hours = valid["ICULOS"].to_numpy(dtype=float)

        count = len(values)

        features[f"{col}_count"] = count

        features[f"{col}_missing_fraction"] = (
            1 - count / 12
        )

        features[f"{col}_last"] = (
            values[-1] if count else np.nan
        )

        features[f"{col}_mean"] = (
            values.mean() if count else np.nan
        )

        features[f"{col}_min"] = (
            values.min() if count else np.nan
        )

        features[f"{col}_max"] = (
            values.max() if count else np.nan
        )

        features[f"{col}_std"] = (
            values.std(ddof=1)
            if count >= 2
            else np.nan
        )

        features[f"{col}_recency"] = (
            OBS_END - hours[-1]
            if count
            else np.nan
        )

        features[f"{col}_slope"] = (
            np.polyfit(hours, values, 1)[0]
            if count >= 2
            else np.nan
        )

    return features
