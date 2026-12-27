"""
Cleaning pipeline: raw portal listings -> analysis-ready apartments table.

Every rule is logged with the number of rows it removes so the report can
quote exactly what happened.

Run:  python src/clean.py
"""
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "egypt_real_estate_listings_sale.csv"
OUT = ROOT / "data" / "processed" / "apartments_clean.csv"
LOG = ROOT / "data" / "processed" / "cleaning_log.json"

SNAPSHOT_DATE = pd.Timestamp("2026-12-25")

# Plausibility bounds (EGP and m^2). Chosen from the market, not from the model:
# below 8k EGP/m^2 almost always means a wrong unit or a down payment typed as
# a price; above 350k EGP/m^2 in Egypt in 2026 is a data error, not a home.
AREA_BOUNDS = (30, 600)
PRICE_BOUNDS = (300_000, 150_000_000)
PPM_BOUNDS = (8_000, 350_000)


def main() -> None:
    df = pd.read_csv(RAW)
    log = {"raw_rows": int(len(df))}

    def step(name, mask_or_df, before):
        after = len(mask_or_df)
        log[name] = {"removed": int(before - after), "remaining": int(after)}
        return mask_or_df

    df = step("apartments_only", df[df.propertyType == "Apartment"], len(df))

    df = df.dropna(subset=["priceEgp", "areaSqm"])
    log["missing_price_or_area"] = {"remaining": int(len(df))}

    df = step("area_bounds", df[df.areaSqm.between(*AREA_BOUNDS)], len(df))
    df = step("price_bounds", df[df.priceEgp.between(*PRICE_BOUNDS)], len(df))
    df["pricePerSqm"] = df.priceEgp / df.areaSqm
    df = step("price_per_sqm_bounds", df[df.pricePerSqm.between(*PPM_BOUNDS)], len(df))
    df = step("rooms_bounds", df[df.bedrooms.fillna(3).between(1, 8) & df.bathrooms.fillna(2).between(1, 8)], len(df))

    # Duplicate listings: same district, area, bedrooms and price to the nearest
    # 100k EGP are the same flat posted twice (cross-portal or re-listed).
    key = ["district", "areaSqm", "bedrooms", "bathrooms", df.priceEgp.round(-5)]
    dup = df.assign(_k=pd.Series(list(zip(*[df[c] if c in df else key[4] for c in key])))) if False else df
    dedup = df.assign(
        _k=list(zip(df.district, df.areaSqm.round(0), df.bedrooms.fillna(-1), df.bathrooms.fillna(-1), df.priceEgp.round(-5)))
    ).drop_duplicates("_k").drop(columns="_k")
    df = step("duplicates_removed", dedup, len(df))

    df = df.copy()
    df["bedrooms"] = df.bedrooms.fillna(df.bedrooms.median())
    df["bathrooms"] = df.bathrooms.fillna(df.bathrooms.median())
    df["district"] = df.district.fillna("Unknown").astype(str)
    df["city"] = df.city.fillna("Unknown").astype(str)
    df["amenities"] = df.amenities.fillna("")

    # Delivery: portal gives a year ("2027") for off-plan units.
    year = pd.to_numeric(df.deliveryDate.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    df["deliveryYear"] = year
    df["monthsToDelivery"] = np.where(year.notna(), (year - SNAPSHOT_DATE.year) * 12, np.nan)
    df.loc[df.completionStatus == "Ready", "monthsToDelivery"] = 0.0
    df["monthsToDelivery"] = df.monthsToDelivery.clip(lower=0, upper=120)

    listed = pd.to_datetime(df.listedAt, errors="coerce", utc=True).dt.tz_localize(None)
    df["daysListed"] = (SNAPSHOT_DATE - listed).dt.days.clip(lower=0, upper=400)

    keep = [
        "listingId", "portal", "propertyType", "title", "city", "district", "subZone",
        "compoundName", "developerName", "latitude", "longitude", "priceEgp", "pricePerSqm",
        "areaSqm", "bedrooms", "bathrooms", "finishingStatus", "furnished", "completionStatus",
        "monthsToDelivery", "paymentMethod", "downPaymentPercent", "installmentYears",
        "amenityCount", "amenities", "sellerType", "isVerified", "daysListed", "listedAt",
        "deliveryYear", "snapshotDate", "url",
    ]
    df = df[[c for c in keep if c in df.columns]]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    log["final_rows"] = int(len(df))
    log["final_columns"] = int(df.shape[1])
    LOG.write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    print(f"\nwrote {OUT} ({len(df):,} rows)")
    print(df[["city", "district", "areaSqm", "bedrooms", "priceEgp", "pricePerSqm"]].describe().round(0).to_string())


if __name__ == "__main__":
    main()
