"""Validation: forward-chaining time folds, baselines, ablations, unseen cities.

Why this split: the 12,000 loads to predict are dated Nov-Dec 2025, strictly
after the labelled data (Jan-Oct 2025). A random K-fold would leak future
market conditions into training and overstate accuracy, so every fold here
trains on the past and tests on the following 1-2 months -- the same shape as
the real task. Folds 3 and 4 (8-9 months of history) are the closest analogue
to the final model, which sees 10 months.

Metrics are reported on two views of each test window:
  * clean: excluding the ~1.4% of rows whose label is grossly corrupted
           (x3-5 or x0.2-0.35); no model can predict those, so this view
           measures the model rather than the label noise.
  * all:   every row, as Spotter will score it.

Usage:  python src/validate.py           (writes reports/*.csv and figures)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROOT, city_table, daily_market_table, load_raw, prepare  # noqa: E402
from metrics import regression_metrics  # noqa: E402
from model import FreightRateModel, base_predict, fit_base, outlier_mask  # noqa: E402

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

FOLDS = [
    ("F1", "2025-07-01", "2025-09-01"),  # train Jan-Jun, test Jul-Aug
    ("F2", "2025-08-01", "2025-10-01"),  # train Jan-Jul, test Aug-Sep
    ("F3", "2025-09-01", "2025-11-01"),  # train Jan-Aug, test Sep-Oct  (primary)
    ("F4", "2025-10-01", "2025-11-01"),  # train Jan-Sep, test Oct
]


class MedianRPM:
    """Baseline 1: median rate-per-mile x distance."""

    def fit(self, df, y, coords):
        self.rpm = float(np.median(y.to_numpy() / df["distance"].to_numpy()))
        return self

    def predict(self, df):
        return self.rpm * df["distance"].to_numpy()


class LogLinear:
    """Baseline 2: robust log-linear model (distance, equipment, weight, market, trend)."""

    def fit(self, df, y, coords):
        self.coef = fit_base(df, np.log(y.to_numpy()))
        return self

    def predict(self, df):
        return np.exp(base_predict(df, self.coef))


EXPERIMENTS = {
    "Baseline: median $/mile": lambda: MedianRPM(),
    "Baseline: log-linear": lambda: LogLinear(),
    "GBM, no time handling": lambda: FreightRateModel(time_mode="none", seeds=(42,)),
    "GBM + linear trend": lambda: FreightRateModel(time_mode="trend", seeds=(42,)),
    "GBM + linear day component": lambda: FreightRateModel(time_mode="linear", seeds=(42,)),
    "GBM hybrid (final)": lambda: FreightRateModel(seeds=(42,)),
    "Final w/o outlier removal": lambda: FreightRateModel(drop_outliers=False, seeds=(42,)),
    "Final w/o lane encoding": lambda: FreightRateModel(use_lane_encoding=False, seeds=(42,)),
}
FINAL = "GBM hybrid (final)"


def run_folds(d, y, coords):
    rows, fold_preds = [], {}
    for fold, start, end in FOLDS:
        trm = d["date"] < start
        tem = (d["date"] >= start) & (d["date"] < end)
        de, ye = d[tem], y[tem]
        corrupted = outlier_mask(de, np.log(ye.to_numpy()))
        for name, make in EXPERIMENTS.items():
            t0 = time.time()
            pred = make().fit(d[trm], y[trm], coords).predict(de)
            for view, mask in (("clean", ~corrupted), ("all", np.ones(len(de), bool))):
                rows.append(
                    {"fold": fold, "train_end": start, "test_end": end, "model": name, "view": view,
                     **regression_metrics(ye[mask], pred[mask])}
                )
            if name == FINAL:
                fold_preds[fold] = de.assign(actual=ye.to_numpy(), pred=pred, corrupted=corrupted)
            print(f"{fold} {name:30s} {time.time() - t0:5.1f}s")
    return pd.DataFrame(rows), fold_preds


def run_unseen_cities(d, y, coords, n_cities=8, repeats=3):
    """Simulate validation.csv's 8 never-seen cities on fold F3."""
    _, start, end = FOLDS[2]
    trm, tem = d["date"] < start, (d["date"] >= start) & (d["date"] < end)
    cities = sorted(set(d.loc[trm, "pickup"]) | set(d.loc[trm, "delivery"]))
    rng = np.random.default_rng(0)
    rows = []
    for r in range(repeats):
        hold = set(rng.choice(cities, n_cities, replace=False))
        touches = d["pickup"].isin(hold) | d["delivery"].isin(hold)
        model = FreightRateModel(seeds=(42,)).fit(d[trm & ~touches], y[trm & ~touches], coords)
        de, ye = d[tem], y[tem]
        pred = model.predict(de)
        clean = ~outlier_mask(de, np.log(ye.to_numpy()))
        for group, gm in (("lanes touching unseen city", touches[tem].to_numpy()), ("lanes of seen cities", ~touches[tem].to_numpy())):
            m = gm & clean
            rows.append({"repeat": r, "group": group, "held_out": ", ".join(sorted(hold)), **regression_metrics(ye[m], pred[m])})
    return pd.DataFrame(rows)


def figures(results, fold_preds, final_model_importance):
    FIG.mkdir(parents=True, exist_ok=True)
    clean = results[results.view == "clean"]

    # 1. MAPE by fold and model
    piv = clean.pivot(index="model", columns="fold", values="MAPE_%").loc[list(EXPERIMENTS)]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    piv.plot.barh(ax=ax, width=0.8, color=["#9DB4C0", "#5C6B73", "#064A56", "#E08D3C"])
    ax.invert_yaxis()
    ax.set_xlabel("MAPE on clean labels (%)")
    ax.set_title("Forward-chaining validation: MAPE by model and fold", loc="left", fontweight="bold")
    ax.grid(axis="x", color="#ddd")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fold_mape.png")
    plt.close(fig)

    # 2. Daily actual vs predicted on primary fold
    f3 = fold_preds["F3"]
    f3c = f3[~f3.corrupted]
    daily = np.exp(
        f3c.assign(actual=np.log(f3c.actual / f3c.distance), pred=np.log(f3c.pred / f3c.distance))
        .groupby("date")[["actual", "pred"]].mean()
    )
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    ax.plot(daily.index, daily.actual, label="Actual (geo-mean $/mile)", color="#5C6B73")
    ax.plot(daily.index, daily.pred, label="Predicted", color="#E08D3C")
    ax.set_title("Fold F3 (train Jan-Aug, test Sep-Oct): daily rate level", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "f3_daily_level.png")
    plt.close(fig)

    # 3. Error by distance band and equipment on F3
    f3c = f3c.assign(ape=100 * (f3c.pred - f3c.actual).abs() / f3c.actual,
                     band=pd.cut(f3c.distance, [0, 250, 500, 1000, 1500, 2000, 4000]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    f3c.groupby("band", observed=True).ape.mean().plot.bar(ax=axes[0], color="#064A56")
    axes[0].set_title("F3 MAPE by distance (mi)", loc="left")
    f3c.groupby("equipment").ape.mean().plot.bar(ax=axes[1], color="#064A56")
    axes[1].set_title("F3 MAPE by equipment", loc="left")
    for a in axes:
        a.set_xlabel("")
        a.tick_params(axis="x", rotation=30)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "f3_error_breakdown.png")
    plt.close(fig)

    # 4. Feature importance
    imp = final_model_importance.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.barh(imp.index, imp.values, color="#064A56")
    ax.set_title("Feature importance (gain share, final model)", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png")
    plt.close(fig)


def main():
    REPORTS.mkdir(exist_ok=True)
    train, valid = load_raw()
    coords = city_table(train, valid)
    d = prepare(train, daily_market_table(train, valid))
    y = train["posted_rate"]

    results, fold_preds = run_folds(d, y, coords)
    results.to_csv(REPORTS / "validation_results.csv", index=False)

    unseen = run_unseen_cities(d, y, coords)
    unseen.to_csv(REPORTS / "unseen_city_results.csv", index=False)

    full = FreightRateModel(seeds=(42,)).fit(d, y, coords)
    figures(results, fold_preds, full.feature_importance())

    summary = (
        results[results.view == "clean"]
        .pivot(index="model", columns="fold", values="MAPE_%")
        .loc[list(EXPERIMENTS)]
    )
    summary["mean"] = summary.mean(axis=1)
    pd.options.display.float_format = "{:.2f}".format
    print("\nMAPE % (clean labels)\n", summary)
    print("\nFinal model, all views\n",
          results[results.model == FINAL][["fold", "view", "MAE", "RMSE", "MAPE_%", "MedAPE_%", "within_5%", "bias_%"]])
    print("\nUnseen-city simulation (F3)\n", unseen.groupby("group")[["MAE", "MAPE_%", "bias_%", "n"]].mean())
    (REPORTS / "validation_summary.json").write_text(json.dumps({
        "mape_clean_by_fold": summary.round(3).to_dict(orient="index"),
        "unseen_city": unseen.groupby("group")[["MAE", "MAPE_%", "bias_%"]].mean().round(3).to_dict(orient="index"),
    }, indent=2))


if __name__ == "__main__":
    main()
