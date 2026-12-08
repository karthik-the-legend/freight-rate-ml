"""Model: label cleaning + LightGBM on log(rate), with fold-safe lane encodings.

Structure of the problem (see REPORT / reports/):
  log(rate) ~ 0.87*log(distance) + equipment + weight + quote_signal (U-shape)
              + origin/destination/lane premium                 (cross-section)
            + market level + daily quote level + quarter-end ramp + trend
                                                                (day level)
so the model is trained on log(posted_rate). This makes errors relative
(a $50 miss on a 100-mile load matters more than on a 3,000-mile load) and
keeps all predictions positive.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURES

SEED = 42

LGB_PARAMS = dict(
    objective="regression",  # L2 on log-rate; gross label errors are removed first
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=1500,  # chosen on forward folds (see validate.py)
    verbose=-1,
    random_state=SEED,
)

# Rows whose log-rate is further than this from a simple fitted model are
# treated as corrupted labels. Clean residual std is ~0.05, and the corrupted
# clusters sit at ~x3-5 and ~x0.2-0.35 (|log ratio| > 0.8), so 0.4 is a wide,
# unambiguous gap.
OUTLIER_LOG_THRESHOLD = 0.4


def _design(df: pd.DataFrame) -> np.ndarray:
    eq = pd.get_dummies(df["equipment_code"].astype("category").cat.set_categories([0, 1, 2]))
    w = df["log_weight"].fillna(np.log(31500.0))
    return np.column_stack(
        [
            np.ones(len(df)),
            df["log_distance"],
            eq.iloc[:, 1:].to_numpy(float),
            w,
            df["market_day"],
            df["quote_day"],
            df["quote_abs_dev"],
            df["qend_ramp"],
            df["t_days"],
        ]
    )


# Positions of the day-level ("market clock") terms in _design.
DESIGN_COLS = {"market_day": 5, "quote_day": 6, "qend_ramp": 8, "t_days": 9}
DAY_LEVEL_FEATURES = ["market_day", "quote_day", "days_to_qend", "dow"]


def fit_base(df: pd.DataFrame, y_log: np.ndarray) -> np.ndarray:
    """Robust (iteratively trimmed) log-linear base model; returns coefficients."""
    X = _design(df)
    keep = np.ones(len(df), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(X[keep], y_log[keep], rcond=None)[0]
        keep = np.abs(y_log - X @ coef) < OUTLIER_LOG_THRESHOLD
    return coef


def base_predict(df: pd.DataFrame, coef: np.ndarray) -> np.ndarray:
    return _design(df) @ coef


def outlier_mask(df: pd.DataFrame, y_log: np.ndarray) -> np.ndarray:
    coef = fit_base(df, y_log)
    return np.abs(y_log - base_predict(df, coef)) >= OUTLIER_LOG_THRESHOLD


def _smoothed_mean(keys: pd.Series, resid: np.ndarray, k: float) -> pd.Series:
    g = pd.DataFrame({"k": keys.to_numpy(), "r": resid}).groupby("k")["r"].agg(["sum", "count"])
    return g["sum"] / (g["count"] + k)  # shrink towards 0 (the base model)


@dataclass
class LaneEncoder:
    """Origin / destination / lane premiums in log space, relative to the base model.

    Out-of-fold within the training set (so the GBM never sees a row's own
    label through its encoding). Cities never seen in training fall back to a
    distance-weighted average of nearby known cities, which matters because 8
    of the validation cities do not appear in train_test.csv.
    """

    smoothing_city: float = 20.0
    smoothing_lane: float = 10.0
    n_folds: int = 5
    bandwidth_deg: float = 2.5
    maps: dict = field(default_factory=dict)
    coords: pd.DataFrame | None = None

    @staticmethod
    def _keys(df):
        return {
            "te_origin": df["pickup"],
            "te_dest": df["delivery"],
            "te_lane": df["pickup"] + ">" + df["delivery"],
        }

    def _fit_maps(self, df, resid):
        keys = self._keys(df)
        return {
            "te_origin": _smoothed_mean(keys["te_origin"], resid, self.smoothing_city),
            "te_dest": _smoothed_mean(keys["te_dest"], resid, self.smoothing_city),
            "te_lane": _smoothed_mean(keys["te_lane"], resid, self.smoothing_lane),
        }

    def _spatial_fill(self, name: str, mapping: pd.Series, cities: pd.Series) -> pd.Series:
        """For unseen cities, Gaussian-kernel average of known city premiums."""
        unknown = pd.Index(cities.unique()).difference(mapping.index)
        if len(unknown) == 0 or self.coords is None:
            return mapping
        known = self.coords.loc[mapping.index]
        extra = {}
        for city in unknown:
            if city not in self.coords.index:
                extra[city] = 0.0
                continue
            lat, lon = self.coords.loc[city]
            d2 = (known["lat"] - lat) ** 2 + (known["lon"] - lon) ** 2
            w = np.exp(-d2 / (2 * self.bandwidth_deg**2))
            extra[city] = float((w * mapping).sum() / (w.sum() + 1e-9)) if w.sum() > 1e-6 else 0.0
        return pd.concat([mapping, pd.Series(extra)])

    def _apply(self, df, maps):
        out = {}
        keys = self._keys(df)
        for name, m in maps.items():
            if name in ("te_origin", "te_dest"):
                m = self._spatial_fill(name, m, keys[name])
            out[name] = keys[name].map(m).fillna(0.0).to_numpy()
        return pd.DataFrame(out, index=df.index)

    def fit_transform(self, df, resid, coords):
        self.coords = coords
        rng = np.random.default_rng(SEED)
        fold = rng.integers(0, self.n_folds, len(df))
        oof = pd.DataFrame(index=df.index, columns=["te_origin", "te_dest", "te_lane"], dtype=float)
        for k in range(self.n_folds):
            tr, va = fold != k, fold == k
            oof.loc[df.index[va]] = self._apply(df[va], self._fit_maps(df[tr], resid[tr])).to_numpy()
        self.maps = self._fit_maps(df, resid)
        return oof

    def transform(self, df):
        return self._apply(df, self.maps)


TE_FEATURES = ["te_origin", "te_dest", "te_lane"]


@dataclass
class FreightRateModel:
    """LightGBM ensemble on log(rate) with an explicit linear time trend.

    Trees cannot extrapolate in time, and EDA found a steady drift of
    ~+0.6%/month in rates not explained by market_index (fitting a trend
    halves the unexplained day-to-day variance). We therefore estimate the
    day-level component with the robust log-linear base model on the training
    fold, remove it from the target as an offset, let the GBM learn the
    cross-sectional structure, and add the offset back at prediction time.
    """

    use_lane_encoding: bool = True
    drop_outliers: bool = True
    # "none": GBM sees raw log-rate.
    # "trend": remove a fitted linear time trend; GBM learns market effects.
    # "linear": remove the whole fitted day-level component (market level,
    #           daily quote level, quarter-end ramp, trend) and let the GBM
    #           model only the cross-sectional structure. Day-level drivers then
    #           extrapolate linearly instead of as tree step functions.
    # "hybrid": same offset as "linear", but the GBM also sees the day-level
    #           features so it can correct non-linear market effects.
    time_mode: str = "hybrid"
    params: dict = field(default_factory=lambda: dict(LGB_PARAMS))
    seeds: tuple = (42, 7, 2025)
    features: list = field(default_factory=lambda: list(FEATURES))

    def _feature_list(self):
        if self.time_mode == "linear":
            return [f for f in self.features if f not in DAY_LEVEL_FEATURES]
        return list(self.features)

    def _offset(self, df):
        if self.time_mode == "none":
            return np.zeros(len(df))
        cols = ["t_days"] if self.time_mode == "trend" else list(DESIGN_COLS)  # linear / hybrid
        return sum(self.base_coef_[DESIGN_COLS[c]] * df[c].to_numpy() for c in cols)

    def _matrix(self, df, te):
        X = df[self._feature_list()].copy()
        if te is not None:
            X = pd.concat([X, te], axis=1)
        return X

    def fit(self, df: pd.DataFrame, y: pd.Series, coords: pd.DataFrame):
        y_log = np.log(y.to_numpy())
        keep = ~outlier_mask(df, y_log) if self.drop_outliers else np.ones(len(df), bool)
        self.n_dropped_ = int((~keep).sum())
        df, y_log = df[keep], y_log[keep]

        self.base_coef_ = fit_base(df, y_log)
        self.trend_per_day_ = float(self.base_coef_[DESIGN_COLS["t_days"]])
        te = None
        if self.use_lane_encoding:
            self.encoder_ = LaneEncoder()
            te = self.encoder_.fit_transform(df, y_log - base_predict(df, self.base_coef_), coords)
        X = self._matrix(df, te)
        target = y_log - self._offset(df)
        self.models_ = []
        for s in self.seeds:
            m = lgb.LGBMRegressor(**{**self.params, "random_state": s})
            m.fit(X, target, categorical_feature=["equipment_code"])
            self.models_.append(m)
        self.feature_names_ = list(X.columns)
        return self

    def predict_log(self, df: pd.DataFrame, num_iteration: int | None = None) -> np.ndarray:
        te = self.encoder_.transform(df) if self.use_lane_encoding else None
        X = self._matrix(df, te)
        log_pred = np.mean([m.predict(X, num_iteration=num_iteration) for m in self.models_], axis=0)
        return log_pred + self._offset(df)

    def predict(self, df: pd.DataFrame, num_iteration: int | None = None) -> np.ndarray:
        return np.exp(self.predict_log(df, num_iteration))

    def feature_importance(self) -> pd.Series:
        imp = np.mean([m.booster_.feature_importance("gain") for m in self.models_], axis=0)
        return pd.Series(imp / imp.sum(), index=self.feature_names_).sort_values(ascending=False)
