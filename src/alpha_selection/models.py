"""Open, deterministic candidate model specifications (PROTOCOL.md Section 5.4).

Uses strictly standard open-source model families (Ridge, LightGBM, CatBoost,
HistGradientBoosting, MLP) with fixed random seeds and zero proprietary logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ModelSpec:
    """Immutable specification of an open candidate model."""

    spec_id: str
    family: str
    feature_set: str  # "small" | "medium" | "all"
    target_col: str
    params: tuple[tuple[str, Any], ...]
    is_control: bool = False

    def params_dict(self) -> dict[str, Any]:
        return dict(self.params)


def build_candidate_grid(mode: str = "full") -> list[ModelSpec]:
    """Return the pre-registered open candidate model grid.

    - ``smoke``: 1 control + 7 diverse non-control models across all 5 families (fast check).
    - ``full``: 1 control + 35 diverse non-control models (36 total per cohort).
    """
    control = ModelSpec(
        spec_id="ctrl_lgbm_d5_med",
        family="lightgbm",
        feature_set="medium",
        target_col="target",
        params=(
            ("n_estimators", 400 if mode == "full" else 120),
            ("learning_rate", 0.02 if mode == "full" else 0.05),
            ("max_depth", 5),
            ("num_leaves", 31),
            ("colsample_bytree", 0.2),
            ("min_child_samples", 500),
            ("subsample", 0.8),
            ("subsample_freq", 1),
            ("random_state", 42),
        ),
        is_control=True,
    )

    if mode == "smoke":
        return [
            control,
            ModelSpec(
                spec_id="ridge_a1e3_small_t",
                family="ridge",
                feature_set="small",
                target_col="target",
                params=(("alpha", 1_000.0),),
            ),
            ModelSpec(
                spec_id="ridge_a1e4_med_fn",
                family="ridge",
                feature_set="medium",
                target_col="target_factor_neutral_60",
                params=(("alpha", 10_000.0),),
            ),
            ModelSpec(
                spec_id="lgbm_d3_small_t",
                family="lightgbm",
                feature_set="small",
                target_col="target",
                params=(
                    ("n_estimators", 120),
                    ("learning_rate", 0.05),
                    ("max_depth", 3),
                    ("num_leaves", 8),
                    ("colsample_bytree", 0.3),
                    ("min_child_samples", 500),
                    ("random_state", 101),
                ),
            ),
            ModelSpec(
                spec_id="lgbm_d6_med_fn",
                family="lightgbm",
                feature_set="medium",
                target_col="target_factor_neutral_60",
                params=(
                    ("n_estimators", 120),
                    ("learning_rate", 0.05),
                    ("max_depth", 6),
                    ("num_leaves", 48),
                    ("colsample_bytree", 0.2),
                    ("min_child_samples", 300),
                    ("random_state", 102),
                ),
            ),
            ModelSpec(
                spec_id="lgbm_d5_med_raw",
                family="lightgbm",
                feature_set="medium",
                target_col="target_raw_return_60",
                params=(
                    ("n_estimators", 120),
                    ("learning_rate", 0.05),
                    ("max_depth", 5),
                    ("num_leaves", 31),
                    ("colsample_bytree", 0.2),
                    ("min_child_samples", 500),
                    ("random_state", 103),
                ),
            ),
            ModelSpec(
                spec_id="cat_d4_small_t",
                family="catboost",
                feature_set="small",
                target_col="target",
                params=(
                    ("iterations", 150),
                    ("learning_rate", 0.05),
                    ("depth", 4),
                    ("l2_leaf_reg", 10.0),
                    ("random_seed", 201),
                ),
            ),
            ModelSpec(
                spec_id="hgb_d4_small_t",
                family="hgb",
                feature_set="small",
                target_col="target",
                params=(
                    ("max_iter", 100),
                    ("learning_rate", 0.05),
                    ("max_depth", 4),
                    ("l2_regularization", 5.0),
                    ("random_state", 301),
                ),
            ),
            ModelSpec(
                spec_id="mlp_64x32_small_t",
                family="mlp",
                feature_set="small",
                target_col="target",
                params=(
                    ("hidden_layer_sizes", (64, 32)),
                    ("alpha", 0.5),
                    ("max_iter", 15),
                    ("batch_size", 4096),
                    ("random_state", 401),
                ),
            ),
        ]

    if mode != "full":
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'smoke' or 'full'.")

    specs: list[ModelSpec] = [control]

    # 1. Ridge linear baselines (6 specs)
    for fs in ("small", "medium"):
        for alpha in (1e2, 1e3, 1e4):
            tcol = "target" if alpha != 1e4 else "target_factor_neutral_60"
            tag = "t" if tcol == "target" else "fn"
            specs.append(
                ModelSpec(
                    spec_id=f"ridge_a{int(alpha)}_{fs}_{tag}",
                    family="ridge",
                    feature_set=fs,
                    target_col=tcol,
                    params=(("alpha", float(alpha)),),
                )
            )

    # 2. LightGBM grid (17 non-control specs -> 18 total including control)
    lgbm_configs = [
        ("lgbm_d3_l8_c01_small_t", "small", "target", 3, 8, 0.1, 500, 400, 0.02, 101),
        ("lgbm_d3_l8_c03_small_t", "small", "target", 3, 8, 0.3, 1000, 400, 0.02, 102),
        ("lgbm_d5_l31_c01_small_t", "small", "target", 5, 31, 0.1, 500, 400, 0.02, 103),
        (
            "lgbm_d5_l31_c03_small_fn",
            "small",
            "target_factor_neutral_60",
            5,
            31,
            0.3,
            500,
            400,
            0.02,
            104,
        ),
        ("lgbm_d3_l8_c01_med_t", "medium", "target", 3, 8, 0.1, 500, 400, 0.02, 105),
        ("lgbm_d3_l8_c03_med_t", "medium", "target", 3, 8, 0.3, 1000, 400, 0.02, 106),
        ("lgbm_d5_l31_c01_med_t", "medium", "target", 5, 31, 0.1, 200, 400, 0.02, 107),
        ("lgbm_d5_l31_c03_med_t", "medium", "target", 5, 31, 0.3, 1000, 400, 0.02, 108),
        ("lgbm_d7_l63_c01_med_t", "medium", "target", 7, 63, 0.1, 200, 400, 0.02, 109),
        ("lgbm_d7_l63_c03_med_t", "medium", "target", 7, 63, 0.3, 1000, 400, 0.02, 110),
        (
            "lgbm_d5_l31_c02_med_fn",
            "medium",
            "target_factor_neutral_60",
            5,
            31,
            0.2,
            500,
            400,
            0.02,
            111,
        ),
        (
            "lgbm_d7_l63_c01_med_fn",
            "medium",
            "target_factor_neutral_60",
            7,
            63,
            0.1,
            300,
            400,
            0.02,
            112,
        ),
        (
            "lgbm_d5_l31_c02_med_raw",
            "medium",
            "target_raw_return_60",
            5,
            31,
            0.2,
            500,
            400,
            0.02,
            113,
        ),
        ("lgbm_d3_l8_c01_all_t", "all", "target", 3, 8, 0.1, 500, 400, 0.02, 114),
        ("lgbm_d5_l31_c01_all_t", "all", "target", 5, 31, 0.1, 500, 400, 0.02, 115),
        ("lgbm_d7_l63_c01_all_t", "all", "target", 7, 63, 0.1, 1000, 400, 0.02, 116),
        (
            "lgbm_d5_l31_c01_all_fn",
            "all",
            "target_factor_neutral_60",
            5,
            31,
            0.1,
            500,
            400,
            0.02,
            117,
        ),
    ]
    for sid, fs, tc, md, nl, cs, mcs, ne, lr, seed in lgbm_configs:
        specs.append(
            ModelSpec(
                spec_id=sid,
                family="lightgbm",
                feature_set=fs,
                target_col=tc,
                params=(
                    ("n_estimators", ne),
                    ("learning_rate", lr),
                    ("max_depth", md),
                    ("num_leaves", nl),
                    ("colsample_bytree", cs),
                    ("min_child_samples", mcs),
                    ("subsample", 0.8),
                    ("subsample_freq", 1),
                    ("random_state", seed),
                ),
            )
        )

    # 3. CatBoost symmetric oblivious trees (4 specs)
    for idx, (fs, depth, l2, tc) in enumerate(
        [
            ("small", 4, 5.0, "target"),
            ("small", 6, 25.0, "target_factor_neutral_60"),
            ("medium", 4, 5.0, "target"),
            ("medium", 6, 25.0, "target"),
        ],
        start=201,
    ):
        tag = "t" if tc == "target" else "fn"
        specs.append(
            ModelSpec(
                spec_id=f"cat_d{depth}_l2{int(l2)}_{fs}_{tag}",
                family="catboost",
                feature_set=fs,
                target_col=tc,
                params=(
                    ("iterations", 400),
                    ("learning_rate", 0.03),
                    ("depth", depth),
                    ("l2_leaf_reg", l2),
                    ("random_seed", idx),
                ),
            )
        )

    # 4. Scikit-learn HistGradientBoosting (4 specs)
    for idx, (fs, md, l2, tc) in enumerate(
        [
            ("small", 4, 1.0, "target"),
            ("small", 6, 10.0, "target_factor_neutral_60"),
            ("medium", 4, 1.0, "target"),
            ("medium", 6, 10.0, "target"),
        ],
        start=301,
    ):
        tag = "t" if tc == "target" else "fn"
        specs.append(
            ModelSpec(
                spec_id=f"hgb_d{md}_l2{int(l2)}_{fs}_{tag}",
                family="hgb",
                feature_set=fs,
                target_col=tc,
                params=(
                    ("max_iter", 250),
                    ("learning_rate", 0.03),
                    ("max_depth", md),
                    ("l2_regularization", l2),
                    ("random_state", idx),
                ),
            )
        )

    # 5. Neural networks MLPRegressor (4 specs — orthogonal non-tree family)
    for idx, (fs, layers, alpha, tc) in enumerate(
        [
            ("small", (64, 32), 0.1, "target"),
            ("small", (128, 64), 1.0, "target_factor_neutral_60"),
            ("medium", (64, 32), 0.1, "target"),
            ("medium", (128, 64), 1.0, "target"),
        ],
        start=401,
    ):
        tag = "t" if tc == "target" else "fn"
        ltag = "x".join(str(x) for x in layers)
        specs.append(
            ModelSpec(
                spec_id=f"mlp_{ltag}_a{alpha}_{fs}_{tag}",
                family="mlp",
                feature_set=fs,
                target_col=tc,
                params=(
                    ("hidden_layer_sizes", layers),
                    ("alpha", alpha),
                    ("max_iter", 25),
                    ("batch_size", 4096),
                    ("early_stopping", True),
                    ("n_iter_no_change", 5),
                    ("random_state", idx),
                ),
            )
        )

    return specs


def fit_model(
    spec: ModelSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    n_jobs: int = 4,
) -> Any:
    """Fit a deterministic open model on ``(x_train, y_train)`` and return the estimator."""
    valid_y = np.isfinite(y_train)
    xt = x_train if bool(valid_y.all()) else x_train[valid_y]
    yt = np.asarray(y_train[valid_y], dtype=np.float32)
    params = spec.params_dict()

    if spec.family == "ridge":
        xt_f = xt.astype(np.float32, copy=False)
        if np.isnan(xt_f).any():
            xt_f = np.nan_to_num(xt_f, nan=2.0)
        model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(**params))])
        model.fit(xt_f, yt)
        return model

    if spec.family == "lightgbm":
        xt_f = xt.astype(np.float32, copy=False)
        model = LGBMRegressor(
            n_jobs=n_jobs,
            verbosity=-1,
            force_col_wise=True,
            max_bin=15,
            **params,
        )
        model.fit(xt_f, yt)
        return model

    if spec.family == "catboost":
        xt_f = xt.astype(np.float32, copy=False)
        model = CatBoostRegressor(
            thread_count=n_jobs,
            verbose=False,
            allow_writing_files=False,
            **params,
        )
        model.fit(xt_f, yt)
        return model

    if spec.family == "hgb":
        xt_f = xt.astype(np.float32, copy=False)
        model = HistGradientBoostingRegressor(**params)
        model.fit(xt_f, yt)
        return model

    if spec.family == "mlp":
        xt_f = xt.astype(np.float32, copy=False)
        if np.isnan(xt_f).any():
            xt_f = np.nan_to_num(xt_f, nan=2.0)
        model = Pipeline([("scaler", StandardScaler()), ("mlp", MLPRegressor(**params))])
        model.fit(xt_f, yt)
        return model

    raise ValueError(f"Unsupported model family: {spec.family!r}")


def predict_model(
    spec: ModelSpec,
    model: Any,
    x_eval: np.ndarray,
    *,
    chunk_size: int = 65_536,
) -> np.ndarray:
    """Predict in bounded-RAM chunks so dense evaluation matrices never double-allocate."""
    n = x_eval.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    needs_impute = spec.family in ("ridge", "mlp")
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        xb = x_eval[start:stop].astype(np.float32, copy=False)
        if needs_impute and np.isnan(xb).any():
            xb = np.nan_to_num(xb, nan=2.0)
        out[start:stop] = np.asarray(model.predict(xb), dtype=np.float64)
    return out


def fit_and_predict_splits(
    spec: ModelSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_dev: np.ndarray,
    x_oos: np.ndarray,
    *,
    n_jobs: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit on ``(x_train, y_train)`` and predict ``x_dev`` and ``x_oos`` without vstack copy."""
    model = fit_model(spec, x_train, y_train, n_jobs=n_jobs)
    return (
        predict_model(spec, model, x_dev),
        predict_model(spec, model, x_oos),
    )


def fit_and_predict(
    spec: ModelSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    *,
    n_jobs: int = 4,
) -> np.ndarray:
    """Fit a deterministic open model on ``(x_train, y_train)`` and predict on ``x_eval``."""
    model = fit_model(spec, x_train, y_train, n_jobs=n_jobs)
    return predict_model(spec, model, x_eval)
