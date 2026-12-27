"""
Report figures: data overview, model diagnostics, and SHAP explanations.

Reads the artifacts written by src/train.py and writes PNGs to reports/figures/.
Run:  python src/explain.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIGS = ROOT / "reports" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
SEED = 42
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})


def fmt_egp(x, _=None):
    if abs(x) >= 1e6:
        return f"{x/1e6:.1f}M"
    if abs(x) >= 1e3:
        return f"{x/1e3:.0f}k"
    return f"{x:.0f}"


def main() -> None:
    clean = pd.read_csv(ROOT / "data" / "processed" / "apartments_clean.csv")
    art = joblib.load(ROOT / "models" / "price_model.joblib")
    fb, model = art["feature_builder"], art["model"]
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())

    _, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["city"])
    test = test.reset_index(drop=True)
    Xte = fb.transform(test, oof=False)
    pred = np.expm1(model.predict(Xte))
    y = test["priceEgp"].values

    # ---- 1. price and price/m^2 distributions ---------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].hist(clean.priceEgp / 1e6, bins=60, color="#1B7FC4")
    ax[0].set(title="Asking price (EGP, millions)", xlabel="price (M EGP)", ylabel="listings")
    ax[1].hist(clean.pricePerSqm / 1e3, bins=60, color="#17C5C5")
    ax[1].set(title="Price per m^2 (thousand EGP)", xlabel="EGP/m^2 (k)", ylabel="listings")
    fig.tight_layout(); fig.savefig(FIGS / "fig1_price_distributions.png"); plt.close(fig)

    # ---- 2. price per m^2 by city --------------------------------------------
    top = clean.city.value_counts().head(12).index
    sub = clean[clean.city.isin(top)]
    order = sub.groupby("city").pricePerSqm.median().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 4))
    data = [sub.loc[sub.city == c, "pricePerSqm"].values / 1e3 for c in order]
    bp = ax.boxplot(data, vert=False, labels=[f"{c} (n={len(d)})" for c, d in zip(order, data)],
                    showfliers=False, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set(facecolor="#17C5C5", alpha=0.65, edgecolor="#0f6f6f")
    ax.set(xlabel="asking price per m^2 (thousand EGP)", title="Price per m^2 by city (median, IQR)")
    fig.tight_layout(); fig.savefig(FIGS / "fig2_price_per_sqm_by_city.png"); plt.close(fig)

    # ---- 3. model comparison --------------------------------------------------
    cv = pd.read_csv(ROOT / "models" / "cv_model_choice.csv").sort_values("MAE_EGP")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(cv.model, cv.MAE_EGP / 1e6, color=["#0f6f6f" if m == metrics["chosen_model"] else "#9fd8d8" for m in cv.model])
    for i, (m, v) in enumerate(zip(cv.model, cv.MAE_EGP / 1e6)):
        ax.text(v + .02, i, f"{v:.2f}M", va="center", fontsize=8)
    ax.set(xlabel="5-fold CV MAE (million EGP)", title="Model choice on the training split (lower is better)")
    fig.tight_layout(); fig.savefig(FIGS / "fig3_model_comparison.png"); plt.close(fig)

    # ---- 4. predicted vs actual ----------------------------------------------
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(y / 1e6, pred / 1e6, s=9, alpha=.45, color="#1B7FC4", edgecolor="none")
    lim = [0, min(np.percentile(y, 99.5), 60)]
    ax.plot(lim, lim, "--", color="#444", lw=1, label="perfect prediction")
    ax.set(xlim=lim, ylim=lim, xlabel="actual price (M EGP)", ylabel="predicted price (M EGP)",
           title=f"Hold-out test set (n={len(y)})\nMAE {metrics['test_metrics'][metrics['chosen_model']]['MAE_EGP']/1e6:.2f}M EGP, "
                 f"median error {metrics['test_metrics'][metrics['chosen_model']]['MedAPE_pct']:.1f}%")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "fig4_predicted_vs_actual.png"); plt.close(fig)

    # ---- 5. residuals ---------------------------------------------------------
    ape = np.abs(pred - y) / y * 100
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].hist(np.log(pred / y), bins=50, color="#1B7FC4")
    ax[0].set(title="log(predicted / actual)", xlabel="log ratio", ylabel="listings")
    ax[1].hist(np.clip(ape, 0, 60), bins=50, color="#17C5C5")
    ax[1].set(title="absolute percentage error (clipped at 60%)", xlabel="APE (%)", ylabel="listings")
    fig.tight_layout(); fig.savefig(FIGS / "fig5_residuals.png"); plt.close(fig)

    # ---- 6. SHAP --------------------------------------------------------------
    # XGBoost's own TreeSHAP (pred_contribs) instead of shap.TreeExplainer:
    # shap 0.49 cannot parse the base_score format of xgboost >= 3.1. Same
    # TreeSHAP algorithm, computed by the booster itself.
    import xgboost as xgb
    booster = model.get_booster()
    contribs = booster.predict(xgb.DMatrix(Xte, feature_names=list(Xte.columns)), pred_contribs=True)
    sv, base_value = contribs[:, :-1], float(contribs[0, -1])
    np.save(ROOT / "reports" / "shap_values_test.npy", sv)
    Xte.to_csv(ROOT / "reports" / "X_test_features.csv", index=False)

    shap.summary_plot(sv, Xte, max_display=20, show=False)
    plt.title("SHAP: what moves the predicted price (log EGP)", fontsize=9)
    plt.tight_layout(); plt.savefig(FIGS / "fig6_shap_beeswarm.png", bbox_inches="tight"); plt.close()

    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=Xte.columns).sort_values(ascending=False)
    mean_abs.head(20).iloc[::-1].plot(kind="barh", figsize=(7, 5), color="#1B7FC4")
    plt.xlabel("mean |SHAP| (log EGP)")
    plt.title("Global feature impact")
    plt.tight_layout(); plt.savefig(FIGS / "fig7_shap_bar.png"); plt.close()
    mean_abs.to_csv(ROOT / "reports" / "shap_mean_abs.csv")

    area_idx = list(Xte.columns).index("areaSqm")
    shap.dependence_plot(area_idx, sv, Xte, show=False, alpha=.5)
    plt.title("SHAP dependence: apartment size", fontsize=9)
    plt.tight_layout(); plt.savefig(FIGS / "fig8_shap_dependence_area.png", bbox_inches="tight"); plt.close()

    # one worked example: a median-sized flat in New Cairo
    cand = test.reset_index(drop=True)
    pick = cand[(cand.city == "New Cairo")].index
    pick = int(pick[np.argsort(np.abs(cand.loc[pick, "areaSqm"] - 145).values)[0]]) if len(pick) else 0
    expl = shap.Explanation(values=sv[pick], base_values=base_value,
                            data=Xte.iloc[pick].values, feature_names=list(Xte.columns))
    shap.waterfall_plot(expl, max_display=12, show=False)
    plt.title(f"Single listing: {cand.loc[pick,'city']} / {cand.loc[pick,'district']}, "
              f"{cand.loc[pick,'areaSqm']:.0f} m^2 -> predicted {pred[pick]/1e6:.2f}M vs actual {y[pick]/1e6:.2f}M EGP",
              fontsize=8)
    plt.tight_layout(); plt.savefig(FIGS / "fig9_shap_waterfall_example.png", bbox_inches="tight"); plt.close()

    # ---- 7. error by city -----------------------------------------------------
    err = pd.DataFrame({"city": test.city.values, "ape": ape})
    g = err.groupby("city").ape.agg(["median", "size"]).query("size >= 25").sort_values("median")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(g.index, g["median"], color="#17C5C5")
    ax.set(xlabel="median absolute % error", title="Hold-out error by city (cities with >= 25 test listings)")
    fig.tight_layout(); fig.savefig(FIGS / "fig10_error_by_city.png"); plt.close(fig)

    print("figures written to", FIGS)
    for f in sorted(FIGS.glob("*.png")):
        print(" -", f.name, f"{f.stat().st_size//1024} KB")


if __name__ == "__main__":
    main()
