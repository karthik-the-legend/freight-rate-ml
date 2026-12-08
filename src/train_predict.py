"""Train the final model on all labelled data and write both deliverables.

Outputs
  validation_predictions.csv          load_id,predicted_rate for all 12,000 loads
  data/december_chart_inputs.csv      predicted_rate filled for the 31 fixed loads
  artifacts/model.pkl                 fitted model (for reuse / inspection)

Usage:  python src/train_predict.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import DATA, ROOT, city_table, daily_market_table, load_raw, prepare  # noqa: E402
from model import FreightRateModel  # noqa: E402


def december_frame(raw: pd.DataFrame, coords: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Turn the 7-column December chart inputs into model-ready rows.

    The chart inputs fix lane, distance, equipment and weight and vary only the
    date; they do not carry market_index or quote_signal. For each date we use
    that day's market level and average quote signal observed across the
    validation.csv loads on the same date (features only -- no labels), so the
    chart shows how the model's price for this one load moves with the market
    through December.
    """
    df = raw.drop(columns=["predicted_rate"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    for side in ("pickup", "delivery"):
        df[f"{side}_lat"] = df[side].map(coords["lat"])
        df[f"{side}_lon"] = df[side].map(coords["lon"])
    missing = df[["pickup_lat", "delivery_lat"]].isna().any(axis=1)
    if missing.any():
        raise SystemExit(f"No coordinates for: {set(df.loc[missing, 'pickup']) | set(df.loc[missing, 'delivery'])}")
    day = daily.reindex(df["date"])
    if day.isna().any().any():
        raise SystemExit("Missing daily market data for some December dates")
    df["market_index"] = day["market_day"].to_numpy()
    df["quote_signal"] = day["quote_day"].to_numpy()
    return df


def main():
    train, valid = load_raw()
    coords = city_table(train, valid)
    daily = daily_market_table(train, valid)

    d_train = prepare(train, daily)
    d_valid = prepare(valid, daily)

    model = FreightRateModel().fit(d_train, train["posted_rate"], coords)
    print(f"Trained on {len(d_train) - model.n_dropped_:,} rows "
          f"({model.n_dropped_} corrupted labels removed); trend {model.trend_per_day_ * 3000:.2f}%/month")

    # ---- 12,000 validation loads -------------------------------------------
    pred = pd.Series(model.predict(d_valid), index=valid["load_id"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    template["predicted_rate"] = template["load_id"].map(pred).round(2)
    assert len(template) == 12_000 and template["predicted_rate"].notna().all()
    assert (template["predicted_rate"] > 0).all() and np.isfinite(template["predicted_rate"]).all()
    out = ROOT / "validation_predictions.csv"
    template[["load_id", "predicted_rate"]].to_csv(out, index=False)
    print(f"Wrote {out.name}: {len(template):,} rows")
    rpm_train = (train["posted_rate"] / train["distance"]).median()
    rpm_pred = (template["predicted_rate"].to_numpy() / valid.set_index("load_id").loc[template["load_id"], "distance"].to_numpy())
    print(f"  median $/mile: train {rpm_train:.3f} | predicted Nov-Dec {np.median(rpm_pred):.3f}")

    # ---- December chart inputs ----------------------------------------------
    dec_path = DATA / "december_chart_inputs.csv"
    dec_raw = pd.read_csv(dec_path)
    dec = prepare(december_frame(dec_raw, coords, daily), daily)
    dec_raw["predicted_rate"] = np.round(model.predict(dec), 2)
    dec_raw.to_csv(dec_path, index=False)
    print(f"Filled {dec_path.relative_to(ROOT)}: "
          f"min {dec_raw.predicted_rate.min():.2f}, max {dec_raw.predicted_rate.max():.2f}")

    (ROOT / "artifacts").mkdir(exist_ok=True)
    with open(ROOT / "artifacts" / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)


if __name__ == "__main__":
    main()
