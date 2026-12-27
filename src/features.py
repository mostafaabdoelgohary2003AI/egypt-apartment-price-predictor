"""
Feature engineering for the Egypt apartment price model.

One class, `FeatureBuilder`, turns the cleaned listings table into the numeric
matrix the models see. It is fitted on the training split only and pickled for
the Streamlit app, so training and serving share exactly one code path.

Leakage control: `district` and `compoundName` are encoded with the median
price per m^2 of that district/compound, smoothed towards the global median.
During training those encodings are computed out-of-fold (each row gets a value
built from the other folds), so a row never sees its own price. At serving time
the fitted mapping is used directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

# Geographic anchors used to build distance features (lat, lon).
ANCHORS = {
    "downtown_cairo": (30.0444, 31.2357),
    "new_cairo": (30.0300, 31.4700),
    "6th_of_october": (29.9285, 30.9188),
    "alexandria": (31.2001, 29.9187),
    "north_coast": (31.0000, 28.5000),
    "hurghada": (27.2579, 33.8116),
    "new_capital": (30.0131, 31.7446),
}
COASTAL_CITIES = {"North Coast", "Ain Sokhna", "Red Sea"}

FINISHING_SCORE = {"Core & Shell": 0, "Semi-Finished": 1, "Fully Finished": 2, "Super Lux": 3}

NUMERIC_FEATURES = [
    "areaSqm", "logArea", "bedrooms", "bathrooms", "areaPerBedroom", "bathroomsPerBedroom",
    "amenityCount", "finishingScore", "monthsToDelivery", "downPaymentPercent",
    "installmentYears", "daysListed", "latitude", "longitude",
    "distDowntownKm", "distNearestAnchorKm", "districtFreq", "cityFreq",
    "districtPpm", "compoundPpm",
]
BINARY_FEATURES = [
    "isOffPlan", "isInstallments", "hasCompound", "hasDeveloper", "isVerified",
    "isFurnished", "isCoastal",
]
CATEGORICAL_FEATURES = ["city", "sellerType", "districtBucket"]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def _base_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level derivations that need no fitting."""
    out = pd.DataFrame(index=df.index)
    out["areaSqm"] = df["areaSqm"].astype(float)
    out["logArea"] = np.log(df["areaSqm"].astype(float))
    out["bedrooms"] = df["bedrooms"].astype(float)
    out["bathrooms"] = df["bathrooms"].astype(float)
    out["areaPerBedroom"] = out["areaSqm"] / out["bedrooms"].clip(lower=1)
    out["bathroomsPerBedroom"] = out["bathrooms"] / out["bedrooms"].clip(lower=1)
    out["amenityCount"] = pd.to_numeric(df.get("amenityCount"), errors="coerce").fillna(
        df["amenities"].fillna("").str.count(r"\|") + df["amenities"].fillna("").ne("").astype(int)
    )
    out["finishingScore"] = df["finishingStatus"].map(FINISHING_SCORE)
    out["monthsToDelivery"] = pd.to_numeric(df.get("monthsToDelivery"), errors="coerce")
    out["downPaymentPercent"] = pd.to_numeric(df.get("downPaymentPercent"), errors="coerce")
    out["installmentYears"] = pd.to_numeric(df.get("installmentYears"), errors="coerce")
    out["daysListed"] = pd.to_numeric(df.get("daysListed"), errors="coerce")
    out["latitude"] = pd.to_numeric(df.get("latitude"), errors="coerce")
    out["longitude"] = pd.to_numeric(df.get("longitude"), errors="coerce")

    d_downtown = haversine_km(out["latitude"], out["longitude"], *ANCHORS["downtown_cairo"])
    out["distDowntownKm"] = d_downtown
    dists = np.vstack([
        haversine_km(out["latitude"], out["longitude"], lat, lon).values for lat, lon in ANCHORS.values()
    ])
    dists = np.where(np.isnan(dists), np.inf, dists)
    nearest = dists.min(axis=0)
    out["distNearestAnchorKm"] = np.where(np.isinf(nearest), np.nan, nearest)

    out["isOffPlan"] = (df["completionStatus"].eq("Off-Plan")).astype(float)
    out["isInstallments"] = (df["paymentMethod"].eq("Installments")).astype(float)
    out["hasCompound"] = df["compoundName"].notna().astype(float)
    out["hasDeveloper"] = df["developerName"].notna().astype(float)
    out["isVerified"] = df["isVerified"].map({True: 1.0, False: 0.0})
    out["isFurnished"] = df["furnished"].map({True: 1.0, False: 0.0})
    out["isCoastal"] = df["city"].isin(COASTAL_CITIES).astype(float)
    return out


class FeatureBuilder:
    """Fit on train, transform anywhere. Picklable for the app."""

    def __init__(self, top_districts: int = 40, smooth: float = 20.0, n_splits: int = 5, seed: int = 42):
        self.top_districts = top_districts
        self.smooth = smooth
        self.n_splits = n_splits
        self.seed = seed

    # ---------- fitting ----------
    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> "FeatureBuilder":
        self.global_ppm_ = float((df["priceEgp"] / df["areaSqm"]).median())
        self.city_levels_ = sorted(df["city"].fillna("Unknown").unique().tolist())
        self.seller_levels_ = sorted(df["sellerType"].fillna("Unknown").unique().tolist())
        counts = df["district"].fillna("Unknown").value_counts()
        self.top_district_levels_ = sorted(counts.head(self.top_districts).index.tolist())
        self.district_freq_ = counts.to_dict()
        self.city_freq_ = df["city"].fillna("Unknown").value_counts().to_dict()
        self.district_map_ = self._build_mapping(df, "district")
        self.compound_map_ = self._build_mapping(df, "compoundName")
        return self

    def _build_mapping(self, df: pd.DataFrame, col: str) -> dict:
        ppm = df["priceEgp"] / df["areaSqm"]
        tmp = pd.DataFrame({"k": df[col].fillna("__missing__"), "ppm": ppm})
        g = tmp.groupby("k")["ppm"].agg(["median", "count"])
        enc = (g["median"] * g["count"] + self.global_ppm_ * self.smooth) / (g["count"] + self.smooth)
        return enc.to_dict()

    # ---------- transforming ----------
    def _encode_oof(self, df: pd.DataFrame, col: str) -> pd.Series:
        """Out-of-fold target encoding for the training rows."""
        out = pd.Series(np.nan, index=df.index, dtype=float)
        ppm = df["priceEgp"] / df["areaSqm"]
        kf = KFold(self.n_splits, shuffle=True, random_state=self.seed)
        for fit_idx, app_idx in kf.split(df):
            sub = df.iloc[fit_idx]
            mapping = self._build_mapping(sub, col)
            out.iloc[app_idx] = df.iloc[app_idx][col].fillna("__missing__").map(mapping).values
        return out.fillna(self.global_ppm_)

    def transform(self, df: pd.DataFrame, oof: bool = False) -> pd.DataFrame:
        out = _base_columns(df)

        if oof:
            out["districtPpm"] = self._encode_oof(df, "district")
            out["compoundPpm"] = self._encode_oof(df, "compoundName")
        else:
            out["districtPpm"] = df["district"].fillna("__missing__").map(self.district_map_).fillna(self.global_ppm_)
            out["compoundPpm"] = df["compoundName"].fillna("__missing__").map(self.compound_map_).fillna(self.global_ppm_)

        out["districtFreq"] = df["district"].fillna("Unknown").map(self.district_freq_).fillna(0)
        out["cityFreq"] = df["city"].fillna("Unknown").map(self.city_freq_).fillna(0)

        for col in CATEGORICAL_FEATURES:
            if col == "city":
                vals = df["city"].fillna("Unknown")
                levels = self.city_levels_
            elif col == "sellerType":
                vals = df["sellerType"].fillna("Unknown")
                levels = self.seller_levels_
            else:
                vals = df["district"].fillna("Unknown").where(
                    df["district"].fillna("Unknown").isin(self.top_district_levels_), "Other"
                )
                levels = self.top_district_levels_ + ["Other"]
            for lvl in levels:
                out[f"{col}__{lvl}"] = (vals == lvl).astype(float)
        return out

    @property
    def feature_names(self) -> list[str]:
        names = NUMERIC_FEATURES + BINARY_FEATURES
        names += [f"city__{c}" for c in self.city_levels_]
        names += [f"sellerType__{s}" for s in self.seller_levels_]
        names += [f"districtBucket__{d}" for d in self.top_district_levels_ + ["Other"]]
        return names
