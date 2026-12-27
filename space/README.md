---
title: Egypt Apartment Price Estimator
emoji: 🏙️
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: mit
---

# Egypt apartment price estimator

A gradient-boosted model trained on 5,515 real apartment sale listings scraped from PropertyFinder
Egypt and Nawy (snapshot 25 Dec 2026). Held-out test: **MAE 2.18M EGP, median error 15.9%, R² 0.66**,
with an 80% interval calibrated on out-of-fold residuals (81.2% coverage on the test set).

The page runs the model **in your browser** with onnxruntime-web on an ONNX export of the trained
XGBoost booster — no server involved. Feature engineering (district price level, distances to city
anchors, one-hot city/district buckets) is replicated in JavaScript and was checked against the
Python pipeline: identical feature vectors, predictions within 0.001%.

- Source, training scripts, SHAP analysis and the FastAPI service:
  https://github.com/mostafaabdoelgohary2003AI/egypt-apartment-price-predictor
- Data: PropertyFinder Egypt and Nawy public listing pages, compiled in
  https://huggingface.co/datasets/elsiddik/egypt-real-estate-prices-compounds-2026 (CC BY 4.0)

Built by Moustafa Elgouhari with Instinct.
