"""
Streamlit app: Egypt apartment price estimator + market explorer.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="Egypt Apartment Price Estimator", page_icon="🏙️", layout="wide")


@st.cache_resource
def load_artifacts():
    art = joblib.load(ROOT / "models" / "price_model.joblib")
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    return art, metrics


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "data" / "processed" / "apartments_clean.csv")
    return df


def predict_one(art, row: dict):
    fb = art["feature_builder"]
    df = pd.DataFrame([row])
    order = list(art["model"].get_booster().feature_names)
    X = fb.transform(df, oof=False)[order]
    log_pred = float(art["model"].predict(X)[0])
    q = art["interval"]
    price = float(np.expm1(log_pred))
    lo = float(np.expm1(log_pred + q["q_low"]))
    hi = float(np.expm1(log_pred + q["q_high"]))
    contribs = art["model"].get_booster().predict(
        xgb.DMatrix(X, feature_names=order), pred_contribs=True
    )
    return price, lo, hi, X.iloc[0], contribs[0, :-1], float(contribs[0, -1])


def main():
    art, metrics = load_artifacts()
    df = load_data()
    m = metrics["test_metrics"][metrics["chosen_model"]]

    st.title("🏙️ Egypt apartment price estimator")
    st.caption(
        f"XGBoost trained on {metrics['train_rows']:,} real sale listings scraped from PropertyFinder Egypt "
        f"and Nawy (snapshot 25 Dec 2026). Hold-out test: MAE {m['MAE_EGP']/1e6:.2f}M EGP, "
        f"median error {m['MedAPE_pct']:.1f}%."
    )

    tab1, tab2, tab3 = st.tabs(["Estimate a price", "Market explorer", "Model card"])

    # ------------------------------------------------------------------ predict
    with tab1:
        cities = df.city.value_counts()
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            city = st.selectbox("City", cities.index.tolist())
            districts = df[df.city == city].district.value_counts()
            district = st.selectbox("District", districts.index.tolist())
            area = st.number_input("Area (m²)", min_value=30, max_value=600, value=145, step=5)
            bedrooms = st.number_input("Bedrooms", 1, 8, 3)
            bathrooms = st.number_input("Bathrooms", 1, 8, 2)
        with c2:
            finishing = st.selectbox("Finishing", ["Fully Finished", "Super Lux", "Semi-Finished", "Core & Shell", "Not specified"])
            completion = st.selectbox("Completion", ["Ready", "Off-Plan", "Not specified"])
            delivery_year = st.slider("Delivery year (off-plan only)", 2026, 2032, 2028)
            payment = st.selectbox("Payment", ["Cash", "Installments", "Not specified"])
            down_pct = st.slider("Down payment % (if installments)", 0, 40, 10)
            inst_years = st.slider("Installment years", 0, 15, 7)
        with c3:
            amenities = st.slider("Number of amenities", 0, 40, 10)
            has_compound = st.checkbox("Inside a compound", value=True)
            has_developer = st.checkbox("Sold by a developer", value=True)
            furnished = st.checkbox("Furnished", value=False)
            verified = st.checkbox("Verified listing", value=False)
            seller = st.selectbox("Seller type", ["Agent/Broker", "Developer", "Resale (via Nawy)", "Unknown"])

        sub = df[df.district == district]
        if len(sub) < 5:
            sub = df[df.city == city]
        lat, lon = float(sub.latitude.median()), float(sub.longitude.median())

        row = {
            "city": city, "district": district,
            "areaSqm": float(area), "bedrooms": float(bedrooms), "bathrooms": float(bathrooms),
            "finishingStatus": None if finishing == "Not specified" else finishing,
            "furnished": furnished, "completionStatus": None if completion == "Not specified" else completion,
            "monthsToDelivery": 0.0 if completion == "Ready" else max(0.0, (delivery_year - 2026) * 12.0),
            "paymentMethod": None if payment == "Not specified" else payment,
            "downPaymentPercent": float(down_pct) if payment == "Installments" else np.nan,
            "installmentYears": float(inst_years) if payment == "Installments" else np.nan,
            "amenityCount": float(amenities), "amenities": "|" * int(amenities),
            "sellerType": seller, "isVerified": verified,
            "daysListed": 30.0, "latitude": lat, "longitude": lon,
            "compoundName": "compound" if has_compound else None,
            "developerName": "developer" if has_developer else None,
        }
        price, lo, hi, X_row, sv, base = predict_one(art, row)

        st.divider()
        k1, k2, k3 = st.columns(3)
        k1.metric("Estimated price", f"{price/1e6:.2f}M EGP", help="Model point estimate")
        k2.metric("80% interval", f"{lo/1e6:.2f}M – {hi/1e6:.2f}M EGP",
                  help="Calibrated on out-of-fold residuals; covers ~80% of held-out listings")
        district_ppm = float(sub.pricePerSqm.median())
        k3.metric("District median price/m²", f"{district_ppm/1e3:.0f}k EGP",
                  delta=f"{price/area/1e3 - district_ppm/1e3:+.0f}k vs your estimate")

        st.subheader("Why this number")
        feat_names = list(art["model"].get_booster().feature_names)
        imp = pd.Series(sv, index=feat_names).sort_values(key=np.abs, ascending=False).head(10)
        imp = imp.iloc[::-1]
        st.bar_chart(pd.DataFrame({"impact on log price": imp}), horizontal=True)
        st.caption(
            "SHAP contributions in log-price space (TreeSHAP from the booster itself). "
            f"Base value (average listing) = {np.expm1(base)/1e6:.2f}M EGP."
        )
        with st.expander("Full explanation table"):
            tbl = pd.Series(sv, index=feat_names).sort_values(key=np.abs, ascending=False)
            st.dataframe(pd.DataFrame({"feature": tbl.index, "impact_log": tbl.values.round(4),
                                       "value": [X_row[f] for f in tbl.index]}).head(25))

    # -------------------------------------------------------------- explorer
    with tab2:
        st.subheader("Asking prices in the snapshot")
        f1, f2 = st.columns(2)
        pick_cities = f1.multiselect("Filter cities", df.city.value_counts().index.tolist(), default=[])
        view = df[df.city.isin(pick_cities)] if pick_cities else df
        max_area = f2.slider("Max area (m²)", 30, 600, 400)
        view = view[view.areaSqm <= max_area]

        st.scatter_chart(view, x="areaSqm", y="priceEgp", color="city", height=380)
        st.caption(f"{len(view):,} listings shown.")

        st.subheader("Price per m² by district")
        stats = (view.groupby(["city", "district"])
                 .agg(listings=("priceEgp", "size"), median_price=("priceEgp", "median"),
                      median_ppm=("pricePerSqm", "median"), median_area=("areaSqm", "median"))
                 .reset_index())
        stats = stats[stats.listings >= 5].sort_values("median_ppm", ascending=False)
        stats["median_price"] = stats.median_price.round(0)
        stats["median_ppm"] = stats.median_ppm.round(0)
        st.dataframe(stats, height=420, width="stretch")
        st.download_button("Download this table (CSV)", stats.to_csv(index=False).encode("utf-8"),
                           "district_price_stats.csv", "text/csv")

    # ------------------------------------------------------------- model card
    with tab3:
        st.subheader("How the model was built")
        st.markdown(
            f"""
- **Data:** {metrics['train_rows'] + metrics['test_rows']:,} cleaned apartment sale listings from PropertyFinder Egypt
  and Nawy (snapshot 25 Dec 2026), scraped publicly with no login.
- **Target:** `log1p(price)`; metrics reported back in EGP.
- **Features ({metrics['features']}):** area, rooms, finishing, off-plan delivery months, payment plan,
  amenities, geo distance to city anchors, district/compound price level (out-of-fold target encoding).
- **Split:** {metrics['split']}.
- **Model choice:** {metrics['chosen_by']} — `{metrics['chosen_model']}`.
- **Interval:** 80% band from residual quantiles on out-of-fold predictions, test coverage
  {metrics['interval_80pct']['coverage']*100:.1f}%.
            """
        )
        st.subheader("Hold-out test metrics")
        st.dataframe(pd.DataFrame(metrics["test_metrics"]).T.round(3), width="stretch")
        st.subheader("Figures")
        for name, cap in [
            ("fig4_predicted_vs_actual.png", "Predicted vs actual"),
            ("fig6_shap_beeswarm.png", "SHAP summary"),
            ("fig2_price_per_sqm_by_city.png", "Price per m² by city"),
            ("fig10_error_by_city.png", "Error by city"),
        ]:
            p = ROOT / "reports" / "figures" / name
            if p.exists():
                st.image(str(p), caption=cap, width="stretch")
        st.subheader("Limits")
        st.markdown(
            """
- These are **asking prices** from listings, not closed transaction prices.
- Off-plan units with long payment plans are the hardest: the headline price mixes cash value with financing.
- Districts with few listings (under ~20) get a smoothed price level, so their estimates are less reliable.
- The snapshot is a single point in time (25 Dec 2026); the model does not know about future market moves.
            """
        )


if __name__ == "__main__":
    main()
