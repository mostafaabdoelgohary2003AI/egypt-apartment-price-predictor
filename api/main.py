"""
FastAPI service for the Egypt apartment price model.

Endpoints
  GET  /               simple front page that calls the API
  GET  /health         liveness + model info
  GET  /model-info     metrics, interval calibration, feature list
  GET  /districts      districts of a city with their median price per m2
  POST /predict        price estimate + 80% interval + top SHAP contributions

Run locally:  uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import json
import pathlib
import sys
from functools import lru_cache
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

app = FastAPI(
    title="Egypt Apartment Price API",
    description="XGBoost price estimates for apartments in Egypt, with SHAP explanations.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def load():
    art = joblib.load(ROOT / "models" / "price_model.joblib")
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    df = pd.read_csv(ROOT / "data" / "processed" / "apartments_clean.csv")
    order = list(art["model"].get_booster().feature_names)
    return art, metrics, df, order


class PredictRequest(BaseModel):
    city: str = Field(..., examples=["New Cairo"])
    district: Optional[str] = Field(None, examples=["The 5th Settlement"])
    area_sqm: float = Field(..., gt=0, le=1000, examples=[145])
    bedrooms: int = Field(3, ge=0, le=10)
    bathrooms: int = Field(2, ge=0, le=10)
    finishing: Literal["Fully Finished", "Super Lux", "Semi-Finished", "Core & Shell", "Not specified"] = "Fully Finished"
    completion: Literal["Ready", "Off-Plan", "Not specified"] = "Ready"
    delivery_year: Optional[int] = Field(None, ge=2026, le=2035, examples=[2028])
    payment: Literal["Cash", "Installments", "Not specified"] = "Cash"
    down_payment_pct: Optional[float] = Field(None, ge=0, le=100, examples=[10])
    installment_years: Optional[float] = Field(None, ge=0, le=20, examples=[7])
    amenities: int = Field(10, ge=0, le=60)
    in_compound: bool = True
    from_developer: bool = True
    furnished: bool = False
    verified: bool = False
    seller_type: Literal["Agent/Broker", "Developer", "Resale (via Nawy)", "Unknown"] = "Agent/Broker"
    latitude: Optional[float] = Field(None, ge=22, le=32)
    longitude: Optional[float] = Field(None, ge=24, le=36)


class Prediction(BaseModel):
    price_egp: float
    price_millions: float
    interval_low_egp: float
    interval_high_egp: float
    price_per_sqm_egp: float
    district_median_ppm_egp: Optional[float]
    vs_district_median_pct: Optional[float]
    top_factors: list[dict]
    model: str


def _typical_compound(sub: pd.DataFrame):
    """The compound whose price level sits closest to the district median.

    Taking the most common compound name instead would pick whatever mid-market
    compound dominates the listing count and under-price a district like the
    5th Settlement, where most listings sit in high-end compounds.
    """
    groups = sub.dropna(subset=["compoundName"]).groupby("compoundName")
    if groups.ngroups == 0:
        return None
    stats = groups.agg(ppm=("pricePerSqm", "median"), n=("pricePerSqm", "size"))
    stats = stats[stats.n >= 3]
    if stats.empty:
        return groups.size().idxmax()
    target = float(sub.pricePerSqm.median())
    return (stats.ppm - target).abs().idxmin()


def _row(req: PredictRequest, df: pd.DataFrame) -> dict:
    """Build one model row.

    Unset fields are taken from the district's typical listing rather than
    invented placeholders: the compound, developer, listing age and amenity
    count of the median listing in that district. Without this the model sees
    an out-of-distribution row (an unknown compound name falls back to the
    national price level) and under-predicts by ~30%.
    """
    sub = df[df.district == req.district] if req.district else df.iloc[0:0]
    if len(sub) < 3:
        sub = df[df.city == req.city]
    if len(sub) < 3:
        sub = df

    def mode(series):
        m = series.dropna()
        if len(m) == 0:
            return None
        return m.mode().iloc[0]

    months = 0.0
    if req.completion == "Off-Plan" and req.delivery_year:
        months = max(0.0, (req.delivery_year - 2026) * 12.0)
    return {
        "city": req.city,
        "district": req.district or req.city,
        "areaSqm": float(req.area_sqm),
        "bedrooms": float(req.bedrooms),
        "bathrooms": float(req.bathrooms),
        "finishingStatus": (mode(sub.finishingStatus) if req.finishing == "Not specified" else req.finishing),
        "furnished": bool(req.furnished) if req.furnished else sub.furnished.dropna().mode().iloc[0] if sub.furnished.notna().any() else False,
        "completionStatus": (mode(sub.completionStatus) if req.completion == "Not specified" else req.completion),
        "monthsToDelivery": months,
        "paymentMethod": None if req.payment == "Not specified" else req.payment,
        "downPaymentPercent": req.down_payment_pct if req.payment == "Installments" else np.nan,
        "installmentYears": req.installment_years if req.payment == "Installments" else np.nan,
        "amenityCount": float(req.amenities) if req.amenities else float(sub.amenityCount.median()),
        "amenities": "|" * int(req.amenities or 0),
        "sellerType": req.seller_type if req.seller_type != "Unknown" else mode(sub.sellerType),
        "isVerified": bool(req.verified),
        "daysListed": float(sub.daysListed.median()),
        "latitude": float(sub.latitude.median()),
        "longitude": float(sub.longitude.median()),
        "compoundName": (_typical_compound(sub) if req.in_compound else None),
        "developerName": (mode(sub.developerName) if req.from_developer else None),
    }


@app.get("/health")
def health():
    art, metrics, df, order = load()
    return {
        "status": "ok",
        "model": art["model_name"],
        "trained_at": art["trained_at"],
        "trained_on_rows": art["trained_on_rows"],
        "features": len(order),
        "listings_available": int(len(df)),
        "test_mae_egp": round(art["metrics"]["MAE_EGP"], 0),
        "test_median_ape_pct": round(art["metrics"]["MedAPE_pct"], 1),
    }


@app.get("/model-info")
def model_info():
    art, metrics, df, order = load()
    return {
        "chosen_model": metrics["chosen_model"],
        "chosen_by": metrics["chosen_by"],
        "split": metrics["split"],
        "train_rows": metrics["train_rows"],
        "test_rows": metrics["test_rows"],
        "test_metrics": metrics["test_metrics"],
        "interval_80pct": metrics["interval_80pct"],
        "n_features": len(order),
        "cities": sorted(df.city.unique().tolist()),
    }


@app.get("/districts")
def districts(city: str):
    _, _, df, _ = load()
    sub = df[df.city == city]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"unknown city: {city}")
    g = (sub.groupby("district")
         .agg(listings=("priceEgp", "size"), median_price_egp=("priceEgp", "median"),
              median_ppm_egp=("pricePerSqm", "median"), median_area_sqm=("areaSqm", "median"))
         .reset_index().sort_values("listings", ascending=False))
    return {"city": city, "count": int(len(g)), "districts": g.round(0).to_dict(orient="records")}


@app.post("/predict", response_model=Prediction)
def predict(req: PredictRequest):
    art, _, df, order = load()
    fb = art["feature_builder"]
    row = _row(req, df)
    X = fb.transform(pd.DataFrame([row]), oof=False)[order]
    log_pred = float(art["model"].predict(X)[0])
    q = art["interval"]
    price = float(np.expm1(log_pred))
    lo = float(np.expm1(log_pred + q["q_low"]))
    hi = float(np.expm1(log_pred + q["q_high"]))
    contribs = art["model"].get_booster().predict(
        xgb.DMatrix(X, feature_names=order), pred_contribs=True)
    sv = pd.Series(contribs[0, :-1], index=order)
    top = sv.reindex(sv.abs().sort_values(ascending=False).index).head(8)

    sub = df[df.district == row["district"]]
    district_ppm = float(sub.pricePerSqm.median()) if len(sub) >= 3 else None
    ppm = price / req.area_sqm
    return Prediction(
        price_egp=round(price, 0),
        price_millions=round(price / 1e6, 2),
        interval_low_egp=round(lo, 0),
        interval_high_egp=round(hi, 0),
        price_per_sqm_egp=round(ppm, 0),
        district_median_ppm_egp=round(district_ppm, 0) if district_ppm else None,
        vs_district_median_pct=round((ppm / district_ppm - 1) * 100, 1) if district_ppm else None,
        top_factors=[{"feature": k, "impact_log_price": round(float(v), 4),
                      "value": (None if pd.isna(X.iloc[0][k]) else round(float(X.iloc[0][k]), 3))}
                     for k, v in top.items()],
        model=art["model_name"],
    )


app.mount("/static", StaticFiles(directory=ROOT / "api" / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "api" / "static" / "index.html")
