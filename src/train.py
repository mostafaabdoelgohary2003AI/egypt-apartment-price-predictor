"""
Train and evaluate the price model.

Stages (each is one run, artifacts are cached between them):
  python src/train.py --stage cv      # 5-fold CV for 4 reference models
  python src/train.py --stage tune    # randomized hyper-parameter search for XGBoost
  python src/train.py --stage final   # fit final models, test metrics, figures

Everything is measured on price in EGP after exponentiating back from log space.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import FeatureBuilder  # noqa: E402

CLEAN = ROOT / "data" / "processed" / "apartments_clean.csv"
CACHE = ROOT / "data" / "processed" / "cache"
MODELS = ROOT / "models"
FIGS = ROOT / "reports" / "figures"
SEED = 42


def load_split():
    df = pd.read_csv(CLEAN)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["city"])
    return df, train.reset_index(drop=True), test.reset_index(drop=True)


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "MAE_EGP": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_EGP": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_pct": float(ape.mean() * 100),
        "MedAPE_pct": float(np.median(ape) * 100),
    }


def xgb(**kw):
    params = dict(
        n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.85,
        colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
        tree_method="hist", n_jobs=1, random_state=SEED,
    )
    params.update(kw)
    return XGBRegressor(**params)


def reference_models():
    return {
        "median_baseline": DummyRegressor(strategy="median"),
        "ridge_regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=1, random_state=SEED)),
        ]),
        "xgboost": xgb(),
    }


def stage_cv():
    _, train, _ = load_split()
    kf = KFold(5, shuffle=True, random_state=SEED)
    rows = []
    models = reference_models()
    for name, model in models.items():
        fold_metrics = []
        for tr_idx, va_idx in kf.split(train):
            tr, va = train.iloc[tr_idx], train.iloc[va_idx]
            fb = FeatureBuilder().fit(tr)
            Xtr = fb.transform(tr, oof=True)
            Xva = fb.transform(va, oof=False)
            model.fit(Xtr, np.log1p(tr["priceEgp"].values))
            pred = np.expm1(model.predict(Xva))
            fold_metrics.append(metrics(va["priceEgp"].values, pred))
        agg = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0]}
        std = {k: float(np.std([m[k] for m in fold_metrics])) for k in fold_metrics[0]}
        rows.append({"model": name, **{f"{k}_mean": v for k, v in agg.items()},
                     **{f"{k}_std": v for k, v in std.items()}})
        print(f"{name:18s} MAE={agg['MAE_EGP']:,.0f}  MedAPE={agg['MedAPE_pct']:.1f}%  R2={agg['R2']:.3f}")
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CACHE / "cv_reference_models.csv", index=False)
    print("saved", CACHE / "cv_reference_models.csv")


def stage_tune():
    _, train, _ = load_split()
    fb = FeatureBuilder().fit(train)
    X = fb.transform(train, oof=True)
    y = np.log1p(train["priceEgp"].values)

    space = {
        "max_depth": [3, 4, 5, 6, 7, 8, 10],
        "learning_rate": [0.02, 0.03, 0.05, 0.07, 0.1],
        "n_estimators": [300, 500, 700, 900],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0],
        "min_child_weight": [1, 2, 4, 8],
        "reg_lambda": [0.5, 1.0, 3.0, 10.0],
        "reg_alpha": [0.0, 0.5, 2.0],
    }
    search = RandomizedSearchCV(
        xgb(), space, n_iter=24, cv=3, scoring="neg_mean_absolute_error",
        random_state=SEED, n_jobs=1, verbose=1,
    )
    search.fit(X, y)
    best = {k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v)
            for k, v in search.best_params_.items()}
    result = {"best_params": best, "best_cv_MAE_log": float(-search.best_score_),
              "n_iter": 24, "cv_folds": 3}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "best_params.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def stage_final():
    _, train, test = load_split()
    best = json.loads((CACHE / "best_params.json").read_text())["best_params"]

    # 1) Model choice happens on the training split only: 5-fold CV, out-of-fold
    #    predictions, out-of-fold target encoding inside every fold.
    candidates = {"xgboost": xgb(), "xgboost_tuned": xgb(**best)}
    kf = KFold(5, shuffle=True, random_state=SEED)
    cv_rows, oof_pred = [], {}
    for name, _ in candidates.items():
        preds = np.zeros(len(train))
        for tr_idx, va_idx in kf.split(train):
            tr, va = train.iloc[tr_idx], train.iloc[va_idx]
            fb = FeatureBuilder().fit(tr)
            model = candidates[name].__class__(**candidates[name].get_params())
            model.fit(fb.transform(tr, oof=True), np.log1p(tr["priceEgp"].values))
            preds[va_idx] = model.predict(fb.transform(va, oof=False))
        oof_pred[name] = preds
        cv_rows.append({"model": name, **metrics(train["priceEgp"].values, np.expm1(preds))})
        print(f"CV {name:15s} MAE={cv_rows[-1]['MAE_EGP']:,.0f}  MedAPE={cv_rows[-1]['MedAPE_pct']:.1f}%  R2={cv_rows[-1]['R2']:.3f}")
    cv_table = pd.DataFrame(cv_rows)
    cv_table.to_csv(MODELS / "cv_model_choice.csv", index=False)
    chosen = cv_table.sort_values("MAE_EGP").iloc[0]["model"]
    print("chosen by CV MAE:", chosen)

    # 2) Prediction interval calibrated on out-of-fold residuals of the chosen model.
    resid = np.log1p(train["priceEgp"].values) - oof_pred[chosen]
    q_low, q_high = np.quantile(resid, [0.10, 0.90])
    print(f"calibrated residual quantiles: q10={q_low:.4f} q90={q_high:.4f} (log space)")

    # 3) Final fit on the whole training split, then one look at the test set.
    fb = FeatureBuilder().fit(train)
    Xtr = fb.transform(train, oof=True)
    Xte = fb.transform(test, oof=False)
    ytr = np.log1p(train["priceEgp"].values)
    yte = test["priceEgp"].values

    models = reference_models()
    models["xgboost_tuned"] = xgb(**best)
    rows, preds = [], {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        pred = np.expm1(model.predict(Xte))
        preds[name] = pred
        rows.append({"model": name, **metrics(yte, pred)})
        print(f"{name:18s} test MAE={rows[-1]['MAE_EGP']:,.0f}  MedAPE={rows[-1]['MedAPE_pct']:.1f}%  R2={rows[-1]['R2']:.3f}")

    log_pred = np.log1p(preds[chosen])
    lo, hi = np.expm1(log_pred + q_low), np.expm1(log_pred + q_high)
    coverage = float(np.mean((yte >= lo) & (yte <= hi)))
    width = float(np.median(hi - lo))
    print(f"80% calibrated interval: coverage={coverage:.3f} median width={width:,.0f} EGP")

    metrics_table = pd.DataFrame(rows)
    metrics_table.to_csv(MODELS / "test_metrics.csv", index=False)

    by_city = test.assign(abs_err=np.abs(preds[chosen] - yte), ape=np.abs(preds[chosen] - yte) / yte)
    city_table = by_city.groupby("city").agg(n=("priceEgp", "size"), MAE_EGP=("abs_err", "mean"),
                                             MedAPE_pct=("ape", lambda s: float(np.median(s) * 100))).round(0)
    city_table.sort_values("n", ascending=False).to_csv(MODELS / "test_error_by_city.csv")

    summary = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "features": len(fb.feature_names),
        "chosen_model": chosen,
        "chosen_by": "lowest 5-fold CV MAE on the training split",
        "cv_model_choice": {r["model"]: {k: r[k] for k in ["MAE_EGP", "RMSE_EGP", "R2", "MedAPE_pct"]} for r in cv_rows},
        "test_metrics": {r["model"]: {k: r[k] for k in ["MAE_EGP", "RMSE_EGP", "R2", "MAPE_pct", "MedAPE_pct"]} for r in rows},
        "interval_80pct": {
            "method": "conformal-style, residual q10/q90 from out-of-fold predictions",
            "coverage": coverage,
            "median_width_EGP": width,
            "q10_log": float(q_low), "q90_log": float(q_high),
        },
        "target": "log1p(priceEgp)",
        "split": "80/20 stratified by city, random_state=42; test untouched until final evaluation",
        "best_params": best,
    }
    (MODELS / "metrics.json").write_text(json.dumps(summary, indent=2))

    importance = pd.DataFrame({
        "feature": fb.feature_names,
        "gain": models["xgboost_tuned"].feature_importances_,
    }).sort_values("gain", ascending=False)
    importance.to_csv(MODELS / "feature_importance.csv", index=False)

    joblib.dump({
        "feature_builder": fb,
        "model": models[chosen],
        "model_name": chosen,
        "feature_names": fb.feature_names,
        "interval": {"q_low": float(q_low), "q_high": float(q_high)},
        "metrics": summary["test_metrics"][chosen],
        "trained_on_rows": int(len(train)),
        "trained_at": pd.Timestamp.utcnow().strftime("%Y-%m-%d"),
    }, MODELS / "price_model.joblib", compress=3)

    pd.DataFrame({
        "price_egp": yte, "pred_egp": preds[chosen], "lo_egp": lo, "hi_egp": hi,
        "pred_median_baseline": preds["median_baseline"],
    }).to_csv(MODELS / "test_predictions.csv", index=False)
    print(f"saved {MODELS/'price_model.joblib'}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cv", "tune", "final"])
    args = ap.parse_args()
    {"cv": stage_cv, "tune": stage_tune, "final": stage_final}[args.stage]()
