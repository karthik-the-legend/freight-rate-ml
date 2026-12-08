"""Data loading, cleaning and feature engineering for the freight rate model.

Every transformation here uses only load features (never labels), so the same
function is applied unchanged to training, validation and December inputs.
Label-dependent steps (outlier filtering, target encoding) live in model.py and
are always fit inside a training fold.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

EARTH_RADIUS_MI = 3958.8
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    return train, valid


def city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon), from both pickup and delivery columns of all frames."""
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            parts.append(
                f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
            )
    return pd.concat(parts).groupby("city")[["lat", "lon"]].median()


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(h))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Repair feature-level data quality issues found in EDA.

    * weight < 0 (~0.6% of rows): magnitudes match the positive distribution and
      rates behave like ordinary loads, so this is a sign error -> abs().
    * weight missing (~0.6%): left NaN; LightGBM learns a missing branch and a
      flag column is kept.
    * market_index missing (~0.8%): the index is essentially a daily market
      level (within-day std 0.025 vs 0.17 overall), so impute with that day's
      mean across all loads on the same date.
    """
    out = df.copy()
    out["weight_negative"] = (out["weight"] < 0).astype(int)
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs()

    out["market_index_missing"] = out["market_index"].isna().astype(int)
    day_mean = out.groupby("date")["market_index"].transform("mean")
    out["market_index"] = out["market_index"].fillna(day_mean)
    return out


TREND_ORIGIN = pd.Timestamp("2025-01-01")


def daily_market_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """Per-date market aggregates computed from load *features* only.

    market_index is a noisy per-load reading of a daily market level, and the
    day's average quote_signal carries an additional market-level signal (EDA:
    corr 0.64 with the daily residual after market_index and trend). Both are
    available for every date we predict (validation.csv covers Nov-Dec), so
    the December chart inputs can borrow the same daily values.
    """
    allf = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames])
    return allf.groupby("date").agg(
        market_day=("market_index", "mean"), quote_day=("quote_signal", "mean")
    )


def add_features(df: pd.DataFrame, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    out = df.copy()
    out["log_distance"] = np.log(out["distance"])
    out["great_circle"] = haversine(out.pickup_lat, out.pickup_lon, out.delivery_lat, out.delivery_lon)
    out["circuity"] = out["distance"] / out["great_circle"].clip(lower=1.0)
    out["d_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["d_lon"] = out["delivery_lon"] - out["pickup_lon"]
    out["bearing"] = np.degrees(np.arctan2(out["d_lon"], out["d_lat"]))
    out["mid_lat"] = (out["pickup_lat"] + out["delivery_lat"]) / 2
    out["mid_lon"] = (out["pickup_lon"] + out["delivery_lon"]) / 2

    out["equipment_code"] = out["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)}).astype(int)
    out["log_weight"] = np.log(out["weight"])

    # Daily market level: mean of the index across that day's loads, plus each
    # load's deviation from it. Uses features only (no labels).
    if daily is None:
        daily = daily_market_table(out)
    out = out.join(daily, on="date")
    out["market_dev"] = out["market_index"] - out["market_day"]
    out["quote_abs_dev"] = (out["quote_signal"] - 2.05).abs()

    out["dow"] = out["date"].dt.dayofweek
    out["t_days"] = (out["date"] - TREND_ORIGIN).dt.days.astype(float)

    # Quarter-end capacity crunch: in Mar/Jun/Sep rates ramp up over the last
    # ~10 days (+2-2.5% vs market-implied) and snap back on the 1st.
    quarter_end = out["date"] + pd.offsets.QuarterEnd(0)
    out["days_to_qend"] = (quarter_end - out["date"]).dt.days.astype(float)
    out["qend_ramp"] = (1.0 - out["days_to_qend"] / 12.0).clip(lower=0.0)
    return out


FEATURES = [
    "distance",
    "log_distance",
    "great_circle",
    "circuity",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "d_lat",
    "d_lon",
    "bearing",
    "mid_lat",
    "mid_lon",
    "equipment_code",
    "weight",
    "weight_missing",
    "market_index",
    "market_day",
    "market_dev",
    "quote_signal",
    "quote_abs_dev",
    "quote_day",
    "days_to_qend",
    "dow",
]


def prepare(df: pd.DataFrame, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """Clean + engineer. Pass `daily` (from daily_market_table) to use market
    aggregates computed over a wider set of loads than `df` itself."""
    return add_features(clean(df), daily)
