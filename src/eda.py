"""Exploratory analysis: prints data-quality facts and writes EDA figures.

Usage:  python src/eda.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROOT, daily_market_table, load_raw, prepare  # noqa: E402
from model import base_predict, fit_base, outlier_mask  # noqa: E402

FIG = ROOT / "reports" / "figures"
TEAL, GREY, ORANGE = "#064A56", "#9DAFB3", "#E08D3C"


def style(ax, title):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    train, valid = load_raw()
    daily = daily_market_table(train, valid)
    d = prepare(train, daily)
    y_log = np.log(train["posted_rate"].to_numpy())
    bad = outlier_mask(d, y_log)

    new_cities = sorted((set(valid.pickup) | set(valid.delivery)) - (set(train.pickup) | set(train.delivery)))
    facts = {
        "train_rows": len(train),
        "train_dates": f"{train.date.min().date()} to {train.date.max().date()}",
        "validation_rows": len(valid),
        "validation_dates": f"{valid.date.min().date()} to {valid.date.max().date()}",
        "missing_weight_train": int(train.weight.isna().sum()),
        "negative_weight_train": int((train.weight < 0).sum()),
        "missing_market_index_train": int(train.market_index.isna().sum()),
        "corrupted_labels_train": int(bad.sum()),
        "corrupted_labels_pct": round(100 * bad.mean(), 2),
        "unseen_cities_in_validation": new_cities,
        "validation_rows_touching_unseen_city": int((valid.pickup.isin(new_cities) | valid.delivery.isin(new_cities)).sum()),
    }
    print(json.dumps(facts, indent=2))
    (ROOT / "reports" / "eda_facts.json").write_text(json.dumps(facts, indent=2))

    # 1. Rate vs distance, corrupted labels highlighted
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.scatter(train.distance[~bad], train.posted_rate[~bad], s=2, alpha=0.15, color=TEAL, label="clean")
    ax.scatter(train.distance[bad], train.posted_rate[bad], s=6, alpha=0.8, color=ORANGE, label=f"corrupted label ({bad.sum()})")
    ax.set_xlabel("distance (mi)")
    ax.set_ylabel("posted_rate ($)")
    ax.legend(frameon=False, markerscale=3)
    style(ax, "Rate vs distance: ~1.4% of labels are off by x3-5 or x0.2-0.35")
    fig.tight_layout()
    fig.savefig(FIG / "eda_rate_vs_distance.png")
    plt.close(fig)

    # 2. Residual histogram (log scale) from robust base model
    coef = fit_base(d, y_log)
    res = y_log - base_predict(d, coef)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.hist(res, bins=200, color=TEAL)
    ax.set_yscale("log")
    for x in (-0.4, 0.4):
        ax.axvline(x, color=ORANGE, ls="--", lw=1)
    ax.set_xlabel("log(actual / log-linear prediction)")
    style(ax, "Residuals are bimodal: clean core (sd ~0.04) + two corrupted clusters")
    fig.tight_layout()
    fig.savefig(FIG / "eda_residual_hist.png")
    plt.close(fig)

    # 3. Daily rate level vs market drivers
    cs = d[~bad].assign(r=y_log[~bad] - (coef[0] + coef[1] * d.log_distance[~bad]))
    lvl = cs.groupby("date").r.mean()
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    ax.plot(lvl.index, 100 * (lvl - lvl.mean()), color=TEAL, lw=1.4, label="daily rate level (% vs mean)")
    ax2 = ax.twinx()
    md = daily.loc[daily.index <= lvl.index.max(), "market_day"]
    ax2.plot(md.index, md, color=GREY, lw=1.2, label="market_index (daily mean)")
    for q in ("2025-03-31", "2025-06-30", "2025-09-30"):
        ax.axvspan(pd.Timestamp(q) - pd.Timedelta(days=10), pd.Timestamp(q), color=ORANGE, alpha=0.15)
    ax.set_ylabel("rate level (%)")
    ax2.set_ylabel("market_index")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
    style(ax, "Daily rate level tracks market_index + upward drift; quarter-ends (shaded) spike")
    ax2.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "eda_daily_level.png")
    plt.close(fig)

    # 4. Monthly summary table
    monthly = d[~bad].assign(rpm=train.posted_rate[~bad] / d.distance[~bad]).groupby(d.date.dt.to_period("M")).agg(
        loads=("rpm", "size"), median_rpm=("rpm", "median"), market_index=("market_index", "mean"))
    monthly.to_csv(ROOT / "reports" / "eda_monthly.csv")
    print(monthly.round(3))


if __name__ == "__main__":
    main()
