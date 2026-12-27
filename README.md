# Egypt Apartment Price Predictor

An end-to-end data science project on real Egyptian apartment listings: data acquisition,
cleaning, feature engineering, model selection, SHAP explanations, and a Streamlit app.

**Headline result:** XGBoost predicts the asking price of an apartment in Egypt with a
**median error of 15.3%** and **MAE of 2.04M EGP** on a
held-out test set of 1,103 listings, versus 37.6% median error for a
"guess the median price" baseline.

![Predicted vs actual](reports/figures/fig4_predicted_vs_actual.png)

---

## 1. Data

- **Source:** Hugging Face dataset [`elsiddik/egypt-real-estate-prices-compounds-2026`](https://huggingface.co/datasets/elsiddik/egypt-real-estate-prices-compounds-2026)
  (snapshot **2026-12-25**), built from sale listings on the public pages of
  **PropertyFinder Egypt** and **Nawy** — no login, no private data.
- **Raw rows:** 11,214 sale listings across all property types.
- **Kept:** apartments only (6,271 rows), then cleaned to
  **5,515** rows.

Cleaning rules, all logged in `data/processed/cleaning_log.json`:

| step | rows removed | rows left |
|---|---|---|
| apartments only | 4,943 | 6,271 |
| missing price or area | - | 6,270 |
| area outside 30-600 m2 | 6 | 6,264 |
| price outside 0.3M-150M EGP | 2 | 6,262 |
| price per m2 outside 8k-350k EGP | 17 | 6,245 |
| impossible room counts | 1 | 6,244 |
| duplicate listings | 729 | **5,515** |

Snapshot medians: price **7.73M EGP**, area **145 m2**,
price per m2 **57k EGP**. Cities covered: 13,
districts: 317.

**Authenticity check:** two listings from the snapshot were opened on the live portal on 26 Dec 2026
and matched the row exactly (5,200,000 EGP / 160 m2 in Mostakbal City, and 4,946,396 EGP / 127 m2 in
Alexandria, down payment 707,000 EGP). Details in `reports/spotcheck.md`.

## 2. Feature engineering (`src/features.py`)

84 features, built by one class that both training and the app use:

- **Size and layout:** area, log area, bedrooms, bathrooms, area per bedroom, bathrooms per bedroom.
- **Quality:** finishing level (ordinal), furnished, amenities count.
- **Deal structure:** cash vs installments, down-payment %, installment years, off-plan vs ready,
  months to delivery.
- **Location:** city and district one-hot, listing frequency per district, coordinates,
  distance to downtown Cairo and to the nearest of 7 city anchors, coastal flag.
- **Market level:** median price per m2 of the district and of the compound, smoothed and computed
  **out-of-fold** so a row never sees its own price.

## 3. Modelling (`src/train.py`)

- Target: `log1p(price)`; every metric is converted back to EGP.
- Split: 80/20 stratified by city, seed 42. The test set stayed untouched until final scoring.
- Model choice on the **training split only** with 5-fold CV, rebuilding the encoder inside every
  fold: XGBoost 2.15M vs tuned XGBoost 2.19M CV MAE
  (24-candidate randomized search, `data/processed/cache/best_params.json`). The simpler model won.
- Prediction interval: 80% band from the q10/q90 of out-of-fold residuals; on the test set it covers
  **81.4%** of listings (median width 5.07M EGP).

### Hold-out test results (n = 1,103)

| model | MAE (EGP) | RMSE (EGP) | R2 | MAPE | median APE |
|---|---|---|---|---|---|
| Median baseline | 4,399,228 | 8,616,182 | -0.056 | 47.9% | 37.6% |
| Ridge regression | 2,764,333 | 5,743,031 | 0.531 | 28.9% | 20.4% |
| Random forest | 2,231,156 | 5,293,911 | 0.601 | 22.7% | 15.7% |
| XGBoost | 2,040,389 | 4,209,510 | 0.748 | 21.1% | 15.3% |
| XGBoost (tuned) | 2,065,873 | 4,788,842 | 0.674 | 21.1% | 15.3% |

![Model comparison](reports/figures/fig3_model_comparison.png)

## 4. What drives the price (SHAP)

TreeSHAP values come from the booster itself (`pred_contribs`), so the app's explanation and the
report figures are the same computation.

![SHAP summary](reports/figures/fig6_shap_beeswarm.png)
![SHAP bar](reports/figures/fig7_shap_bar.png)

Top drivers by mean |SHAP|: areaSqm, compoundPpm, districtPpm, finishingScore, downPaymentPercent, installmentYears.

Single-listing explanation (waterfall):

![SHAP waterfall](reports/figures/fig9_shap_waterfall_example.png)

## 5. App (`app.py`)

Three tabs: **Estimate a price** (inputs, point estimate, 80% interval, SHAP breakdown),
**Market explorer** (price per m2 by district, filters, CSV export), **Model card** (metrics and limits).

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 6. Reproduce

```bash
python src/acquire_data.py      # download the raw snapshot (+ sha256 manifest); data/raw is not committed
python src/clean.py             # cleaning, logged
python src/train.py --stage cv  # 5-fold CV for the reference models
python src/train.py --stage tune
python src/train.py --stage final
python src/explain.py           # figures + SHAP
```

## 7. Limits

- Asking prices, not closed sale prices: the model learns the listing market.
- One snapshot in time (25 Dec 2026); it does not model future market movement.
- Districts with fewer than ~20 listings rely on a smoothed price level.
- Off-plan units with long payment plans are the largest error source, because the advertised price
  mixes cash value with financing terms.
- Error by city on the test set:

```
          city   n   MAE_EGP  MedAPE_pct
     New Cairo 171 2330690.0        14.0
         Cairo 149 2031991.0        15.0
6th of October 113 3441519.0        17.0
  Sheikh Zayed 113 2170072.0        17.0
Mostakbal City 108 1162090.0        14.0
   New Capital  91 1440298.0        14.0
      Madinaty  83 1113609.0        12.0
    Alexandria  67 1732565.0        19.0
          Giza  67 2448084.0        18.0
       Red Sea  48  909632.0        10.0
   North Coast  47 3403848.0        16.0
    El Shorouk  36 1422457.0        20.0
    Ain Sokhna  10 3116738.0        16.0
```

## 8. Project files

```
src/acquire_data.py   download + checksum of the raw snapshot
src/clean.py          cleaning rules, all logged
src/features.py       FeatureBuilder: all feature engineering, out-of-fold encodings
src/train.py          CV, hyper-parameter search, final fit, metrics, interval
src/explain.py        report figures + SHAP
app.py                Streamlit app
models/               trained model, metrics, feature importance, test predictions
reports/figures/      every figure used in this README
```

## Credits

Built by **Moustafa Elgouhari** with **Instinct** (AI assistant): the pipeline code, model training,
SHAP analysis, app and documentation were produced together in a pair-programming session. Every
number in this README comes from an actual run of the scripts above; the raw outputs are stored in
`models/metrics.json`, `models/test_metrics.csv` and `data/processed/cleaning_log.json`.

Data credit: PropertyFinder Egypt and Nawy public listing pages, compiled in the Hugging Face
dataset linked above (CC BY 4.0). Code: MIT.
