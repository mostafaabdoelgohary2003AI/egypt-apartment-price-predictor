# Egypt Apartment Price Predictor

An end-to-end data science project on real Egyptian apartment listings: data acquisition,
cleaning, feature engineering, model selection, SHAP explanations, a FastAPI service and a
hand-written front end.

**Headline result:** XGBoost predicts the asking price of an apartment in Egypt with a **median
error of 15.9%** and **MAE of 2.18M EGP** on a held-out test set of
1,103 listings, against 37.6% median error for a "guess the
median price" baseline.

![Predicted vs actual](reports/figures/fig4_predicted_vs_actual.png)

---

**Live demo (runs in the browser, no server):** <https://mostafaabdo2003ai-egypt-apartment-price.static.hf.space/>
— a static Hugging Face Space where the same model is served as ONNX and executed with onnxruntime-web.
The FastAPI service in `api/` is the server-side deployment of the same model.

## 1. Data

- **Source:** Hugging Face dataset [`elsiddik/egypt-real-estate-prices-compounds-2026`](https://huggingface.co/datasets/elsiddik/egypt-real-estate-prices-compounds-2026)
  (snapshot **2026-12-25**), built from sale listings on the public pages of **PropertyFinder Egypt**
  and **Nawy** — no login, no private data.
- **Raw rows:** 11,214 sale listings across all property types.
- **Kept:** apartments only (6,271 rows), cleaned to **5,515**.

| step | rows removed | rows left |
|---|---|---|
| apartments only | 4,943 | 6,271 |
| missing price or area | - | 6,270 |
| area outside 30-600 m2 | 6 | 6,264 |
| price outside 0.3M-150M EGP | 2 | 6,262 |
| price per m2 outside 8k-350k EGP | 17 | 6,245 |
| impossible room counts | 1 | 6,244 |
| duplicate listings | 729 | **5,515** |

Snapshot medians: price **7.73M EGP**, area **145 m2**, price per m2
**57k EGP**. 13 cities, 317 districts.

**Authenticity check:** two listings from the snapshot were opened on the live portal on 26 Dec 2026 and
matched the row exactly (5,200,000 EGP / 160 m2 in Mostakbal City, and 4,946,396 EGP / 127 m2 in
Alexandria with a 707,000 EGP down payment). Details in `reports/spotcheck.md`.

## 2. Feature engineering (`src/features.py`)

78 features, built by one class that both training and the API use:

- **Size and layout:** area, log area, bedrooms, bathrooms, area per bedroom, bathrooms per bedroom.
- **Quality:** finishing level (ordinal), furnished, amenities count.
- **Delivery:** off-plan vs ready, months to delivery.
- **Location:** city and district one-hot, listing frequency per district, coordinates, distance to
  downtown Cairo and to the nearest of 7 city anchors, coastal flag.
- **Market level:** median price per m2 of the district and of the compound, smoothed and computed
  **out-of-fold** so a row never sees its own price.

Payment plan (cash vs installments, down payment, installment years) is deliberately **not** a
feature: it describes the listing's financing, not the flat, and it correlates with the source portal
so strongly that switching it moved a single estimate by 45%.

## 3. Modelling (`src/train.py`)

- Target `log1p(price)`; every metric converted back to EGP.
- Split: 80/20 stratified by city, seed 42; the test set stayed untouched until final scoring.
- Model choice on the **training split only** with 5-fold CV, rebuilding the encoder inside every fold:
  XGBoost 2.27M vs tuned XGBoost 2.29M CV MAE (24-candidate randomized
  search). The simpler model won.
- Prediction interval: 80% band from the q10/q90 of out-of-fold residuals; on the test set it covers
  **81.2%** of listings (median width 5.25M EGP).

### Hold-out test results (n = 1,103)

| model | MAE (EGP) | RMSE (EGP) | R2 | MAPE | median APE |
|---|---|---|---|---|---|
| Median baseline | 4,399,228 | 8,616,182 | -0.056 | 47.9% | 37.6% |
| Ridge regression | 2,868,099 | 6,121,556 | 0.467 | 29.8% | 21.3% |
| Random forest | 2,301,273 | 5,455,223 | 0.577 | 23.3% | 15.9% |
| XGBoost | 2,175,737 | 4,861,262 | 0.664 | 21.9% | 15.9% |
| XGBoost (tuned) | 2,186,958 | 5,052,840 | 0.637 | 22.0% | 15.8% |

![Model comparison](reports/figures/fig3_model_comparison.png)

## 4. What drives the price (SHAP)

TreeSHAP values come from the booster itself (`pred_contribs`), so the API's explanation and the
figures below are the same computation.

![SHAP summary](reports/figures/fig6_shap_beeswarm.png)
![SHAP bar](reports/figures/fig7_shap_bar.png)

Top drivers by mean |SHAP|: areaSqm, compoundPpm, districtPpm, finishingScore, sellerType__Developer, distNearestAnchorKm.

![SHAP waterfall](reports/figures/fig9_shap_waterfall_example.png)

## 5. API and front end

FastAPI serves the model and a single hand-written HTML page (no framework, no build step):

| endpoint | what it does |
|---|---|
| `GET /` | the estimator page |
| `GET /health` | liveness + model version |
| `GET /model-info` | metrics, interval calibration, city list |
| `GET /districts?city=` | districts of a city with median price per m2 |
| `POST /predict` | price, 80% interval, top 8 SHAP contributions |

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --reload --port 8000     # open http://127.0.0.1:8000
```

Unset fields are filled from the district's typical listing (the compound whose price level sits at
the district median, the district's median listing age and coordinates) instead of invented
placeholders, so a request stays inside the distribution the model was trained on.

Docker: `docker build -t apartment-price . && docker run -p 8000:8000 apartment-price`.

## 6. Reproduce

```bash
python src/acquire_data.py      # download the raw snapshot (+ sha256 manifest); data/raw is not committed
python src/clean.py             # cleaning, logged
python src/train.py --stage cv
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
     New Cairo 171 2314086.0        14.0
         Cairo 149 2142728.0        14.0
6th of October 113 3454114.0        19.0
  Sheikh Zayed 113 2140404.0        16.0
Mostakbal City 108 1213731.0        15.0
   New Capital  91 1552089.0        17.0
      Madinaty  83 1194737.0        12.0
    Alexandria  67 1779913.0        19.0
          Giza  67 2354112.0        17.0
       Red Sea  48  910348.0         8.0
   North Coast  47 2994922.0        17.0
    El Shorouk  36 1395246.0        18.0
    Ain Sokhna  10 2966188.0        19.0
```

## 8. Project files

```
src/acquire_data.py   download + checksum of the raw snapshot
src/clean.py          cleaning rules, all logged
src/features.py       FeatureBuilder: all feature engineering, out-of-fold encodings
src/train.py          CV, hyper-parameter search, final fit, metrics, interval
src/explain.py        report figures + SHAP
api/main.py           FastAPI service (predict, districts, model-info)
api/static/index.html the front page
Dockerfile, Procfile  container and process definitions
models/               trained model, metrics, feature importance, test predictions
reports/figures/      every figure used in this README
```

## Credits

Built by **Moustafa Elgouhari** with **Instinct** (AI assistant). Every number here comes from an
actual run of the scripts above; the raw outputs are in `models/metrics.json`,
`models/test_metrics.csv` and `data/processed/cleaning_log.json`.

Data credit: PropertyFinder Egypt and Nawy public listing pages, compiled in the Hugging Face dataset
linked above (CC BY 4.0). Code: MIT.
