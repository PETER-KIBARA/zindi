#!/usr/bin/env python3
"""Train leakage-aware CV models and create a Zindi probability submission."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from xgboost import XGBClassifier


TARGET = "liquidity_stress_next_30d"
ID_COLUMN = "ID"
RANDOM_SEED = 42
N_SPLITS = 10
TARGET_ENCODING_SPLITS = 5
TARGET_ENCODING_SMOOTHING = 10.0
EARLY_STOPPING_ROUNDS = 150
MAX_ITERATIONS = 5000

GROUP_KEY_PATTERN = re.compile(
    r"(^|_)(household|respondent|group|cluster|batch|family|enumerator)"
    r"(_id|_key|_identifier)?$"
)


def detect_categorical_columns(frame):
    """Return feature columns stored as strings or pandas categories."""
    excluded = {ID_COLUMN, TARGET}
    return [
        column
        for column in frame.columns
        if column not in excluded
        and (
            pd.api.types.is_object_dtype(frame[column].dtype)
            or pd.api.types.is_string_dtype(frame[column].dtype)
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
        )
    ]


def detect_group_column(columns):
    """Find an explicit group identifier, not ordinary categories such as region."""
    candidates = [
        column
        for column in columns
        if column != ID_COLUMN and GROUP_KEY_PATTERN.search(str(column).lower())
    ]
    return candidates[0] if len(candidates) == 1 else None


def audit_data(train_df, test_df):
    """Validate the challenge schema and print a concise data audit."""
    if TARGET not in train_df:
        raise ValueError(f"Training data is missing target column {TARGET!r}")
    if ID_COLUMN not in train_df or ID_COLUMN not in test_df:
        raise ValueError(f"Both datasets must contain {ID_COLUMN!r}")

    train_features = [
        column for column in train_df.columns if column not in (ID_COLUMN, TARGET)
    ]
    test_features = [column for column in test_df.columns if column != ID_COLUMN]
    if set(train_features) != set(test_features):
        raise ValueError(
            "Train/test feature columns differ: "
            f"train-only={sorted(set(train_features) - set(test_features))}, "
            f"test-only={sorted(set(test_features) - set(train_features))}"
        )
    test_df = test_df.loc[:, [*train_features, ID_COLUMN]]
    target = train_df[TARGET]
    if target.isna().any() or target.nunique() != 2:
        raise ValueError("The training target must be complete and binary")

    categorical = detect_categorical_columns(train_df[train_features])
    id_like_groups = [
        column
        for column in train_features
        if GROUP_KEY_PATTERN.search(str(column).lower())
    ]
    group_column = detect_group_column(train_features)
    train_duplicate_count = int(train_df[train_features].duplicated().sum())
    test_duplicate_count = int(test_df[train_features].duplicated().sum())
    cross_matches = int(
        test_df[train_features]
        .merge(train_df[train_features].drop_duplicates(), on=train_features, how="inner")
        .shape[0]
    )

    print(f"Train shape: {train_df.shape}; test shape: {test_df.shape}")
    print(f"Train columns ({len(train_df.columns)}): {train_df.columns.tolist()}")
    print(f"Test columns ({len(test_df.columns)}): {test_df.columns.tolist()}")
    print(f"Train dtypes: {train_df.dtypes.astype(str).value_counts().to_dict()}")
    print(
        "Target counts: "
        f"{target.value_counts(dropna=False).sort_index().to_dict()}; "
        f"positive rate={target.mean():.4f}"
    )
    print(
        "Missing values: "
        f"train={train_df.isna().sum()[train_df.isna().sum().gt(0)].to_dict()}, "
        f"test={test_df.isna().sum()[test_df.isna().sum().gt(0)].to_dict()}"
    )
    print(
        f"Categorical features ({len(categorical)}): {categorical}; "
        f"group-key candidates={id_like_groups or 'none'}"
    )
    print(
        "Duplicate feature rows: "
        f"train={train_duplicate_count}, test={test_duplicate_count}, "
        f"test rows matching train={cross_matches}"
    )
    if len(train_df[ID_COLUMN]) != train_df[ID_COLUMN].nunique():
        raise ValueError(f"Training {ID_COLUMN} values must be unique")
    if len(test_df[ID_COLUMN]) != test_df[ID_COLUMN].nunique():
        raise ValueError(f"Test {ID_COLUMN} values must be unique")
    if set(train_df[ID_COLUMN]) & set(test_df[ID_COLUMN]):
        raise ValueError("Training and test IDs overlap")
    if len(id_like_groups) > 1:
        raise ValueError(
            "Multiple possible group keys found; choose a single group column "
            f"before training: {id_like_groups}"
        )
    return target.astype(int), train_features, categorical, group_column, test_df


def build_features(train_df, test_df):
    """Build shared train/test features without using target labels."""
    train_features = [
        column for column in train_df.columns if column not in (ID_COLUMN, TARGET)
    ]
    test_features = [column for column in test_df.columns if column != ID_COLUMN]
    if set(train_features) != set(test_features):
        raise ValueError("Train and test feature columns must match")

    combined = pd.concat(
        [
            train_df.loc[:, train_features],
            test_df.loc[:, train_features],
        ],
        ignore_index=True,
    )
    categorical_columns = detect_categorical_columns(combined)
    for column in categorical_columns:
        combined[column] = combined[column].fillna("__MISSING__").astype(str)

    numeric_columns = [
        column
        for column in train_features
        if column not in categorical_columns
        and pd.api.types.is_numeric_dtype(combined[column].dtype)
    ]
    original_numeric = combined[numeric_columns].copy()
    engineered = {}
    engineered["row_null_count"] = combined[train_features].isna().sum(axis=1)

    monthly_series = {}
    for column in numeric_columns:
        match = re.fullmatch(r"m([1-6])_(.+)", column)
        if match:
            month, metric = int(match.group(1)), match.group(2)
            monthly_series.setdefault(metric, {})[month] = column

    for metric, month_columns in monthly_series.items():
        available = [month_columns[m] for m in sorted(month_columns)]
        values = combined[available].to_numpy(dtype=np.float64)
        engineered[f"{metric}_6m_sum"] = np.nansum(values, axis=1)
        engineered[f"{metric}_6m_mean"] = np.nanmean(values, axis=1)
        engineered[f"{metric}_6m_std"] = np.nanstd(values, axis=1)
        engineered[f"{metric}_6m_min"] = np.nanmin(values, axis=1)
        engineered[f"{metric}_6m_max"] = np.nanmax(values, axis=1)
        if all(month in month_columns for month in range(1, 7)):
            recent = combined[[month_columns[1], month_columns[2]]].mean(axis=1)
            older = combined[[month_columns[5], month_columns[6]]].mean(axis=1)
            engineered[f"{metric}_recent2_mean"] = recent
            engineered[f"{metric}_older2_mean"] = older
            engineered[f"{metric}_recent_change"] = recent - older
            engineered[f"{metric}_recent_ratio"] = recent / (older.abs() + 1.0)
        engineered[f"{metric}_zero_months"] = (values == 0).sum(axis=1)

    monthly_financial = {}
    for column in numeric_columns:
        match = re.fullmatch(r"m([1-6])_(.+_total_value)", column)
        if match:
            monthly_financial.setdefault(int(match.group(1)), []).append(column)
    for month, columns in monthly_financial.items():
        for i, left in enumerate(sorted(columns)):
            for right in sorted(columns)[i + 1 :]:
                stem = f"m{month}_{left.split('_', 1)[1]}_vs_{right.split('_', 1)[1]}"
                engineered[f"{stem}_diff"] = combined[left] - combined[right]
                engineered[f"{stem}_ratio"] = combined[left] / (
                    combined[right].abs() + 1.0
                )

    for month in range(1, 7):
        prefix = f"m{month}_"
        incoming_columns = [
            f"{prefix}{metric}_total_value"
            for metric in ("received", "transfer_from_bank", "deposit")
            if f"{prefix}{metric}_total_value" in combined
        ]
        outgoing_columns = [
            f"{prefix}{metric}_total_value"
            for metric in ("withdraw", "mm_send", "paybill", "merchantpay")
            if f"{prefix}{metric}_total_value" in combined
        ]
        balance_column = f"{prefix}daily_avg_bal"
        if incoming_columns and outgoing_columns and balance_column in combined:
            incoming = combined[incoming_columns].sum(axis=1)
            outgoing = combined[outgoing_columns].sum(axis=1)
            balance = combined[balance_column]
            engineered[f"m{month}_inflows_minus_outflows"] = incoming - outgoing
            engineered[f"m{month}_balance_to_inflows"] = balance / (
                incoming.abs() + 1.0
            )
            engineered[f"m{month}_outflows_to_inflows"] = outgoing / (
                incoming.abs() + 1.0
            )
        for metric in {c[len(prefix) :].split("_", 1)[0] for c in numeric_columns if c.startswith(prefix)}:
            volume = f"{prefix}{metric}_volume"
            total = f"{prefix}{metric}_total_value"
            highest = f"{prefix}{metric}_highest_amount"
            if total in combined and volume in combined:
                engineered[f"{prefix}{metric}_mean_transaction_value"] = (
                    combined[total] / (combined[volume].abs() + 1.0)
                )
            if highest in combined and total in combined:
                engineered[f"{prefix}{metric}_largest_share"] = (
                    combined[highest] / (combined[total].abs() + 1.0)
                )

        monthly_columns = [
            column
            for column in numeric_columns
            if column.startswith(prefix)
        ]
        if monthly_columns:
            values = combined[monthly_columns]
            engineered[f"m{month}_numeric_sum"] = values.sum(axis=1)
            engineered[f"m{month}_numeric_mean"] = values.mean(axis=1)
            engineered[f"m{month}_numeric_std"] = values.std(axis=1, ddof=0)

    all_monthly_columns = [
        column for column in numeric_columns if re.match(r"m[1-6]_", column)
    ]
    if all_monthly_columns:
        monthly_values = combined[all_monthly_columns]
        engineered["monthly_numeric_sum"] = monthly_values.sum(axis=1)
        engineered["monthly_numeric_mean"] = monthly_values.mean(axis=1)
        engineered["monthly_numeric_std"] = monthly_values.std(axis=1, ddof=0)

    financial_columns = [
        column
        for column in numeric_columns
        if any(
            token in column.lower()
            for token in ("arpu", "total_value", "highest_amount", "daily_avg_bal")
        )
    ]
    for column in financial_columns:
        engineered[f"{column}_log1p"] = np.log1p(
            combined[column].clip(lower=0)
        )

    result = pd.concat(
        [combined, pd.DataFrame(engineered, index=combined.index)], axis=1
    )

    financial_priority = [
        column
        for column in (
            "arpu",
            "m1_daily_avg_bal",
            "m1_received_total_value",
            "m1_withdraw_total_value",
            "m1_transfer_from_bank_total_value",
            "m1_deposit_total_value",
            "m1_mm_send_total_value",
            "m1_paybill_total_value",
            "m1_merchantpay_total_value",
        )
        if column in original_numeric
    ]
    if len(financial_priority) < 8:
        financial_priority.extend(
            column
            for column in financial_columns
            if column not in financial_priority
        )
    top_financial = financial_priority[:8]
    additional_features = {}
    for category in categorical_columns:
        keys = result[category]
        for number in top_financial:
            grouped = original_numeric.groupby(
                keys, observed=True, dropna=False
            )[number].agg(["mean", "std", "min", "max"])
            group_mean = keys.map(grouped["mean"])
            for statistic in ("mean", "std", "min", "max"):
                additional_features[f"{category}_{number}_group_{statistic}"] = keys.map(
                    grouped[statistic]
                )
            additional_features[f"{category}_{number}_minus_group_mean"] = (
                original_numeric[number] - group_mean
            )
            additional_features[f"{category}_{number}_to_group_mean"] = (
                original_numeric[number] / (group_mean.abs() + 1e-5)
            )

    for category in categorical_columns:
        counts = result[category].value_counts(dropna=False)
        additional_features[f"{category}_frequency"] = (
            result[category].map(counts).astype(float)
        )
    result = pd.concat(
        [result, pd.DataFrame(additional_features, index=result.index)], axis=1
    )

    for category in categorical_columns:
        categories = pd.Index(result[category].unique()).sort_values()
        result[category] = pd.Categorical(
            result[category], categories=categories
        )

    n_train = len(train_df)
    train_result = result.iloc[:n_train].reset_index(drop=True)
    test_result = result.iloc[n_train:].reset_index(drop=True)
    if train_result.columns.tolist() != test_result.columns.tolist():
        raise RuntimeError("Feature engineering produced inconsistent columns")
    return train_result, test_result, categorical_columns


def smoothed_target_encode(train_x, train_y, valid_x, test_x, cat_columns, seed):
    """Add inner-OOF target encodings for training rows and train-only maps elsewhere."""
    train_encoded = train_x.copy()
    valid_encoded = valid_x.copy()
    test_encoded = test_x.copy()
    inner_cv = StratifiedKFold(
        n_splits=TARGET_ENCODING_SPLITS, shuffle=True, random_state=seed
    )
    y = np.asarray(train_y, dtype=float)
    prior = float(y.mean())
    inner_splits = list(inner_cv.split(np.zeros(len(y)), y))

    for column in cat_columns:
        train_keys = train_x[column].astype("string").fillna("__MISSING__")
        valid_keys = valid_x[column].astype("string").fillna("__MISSING__")
        test_keys = test_x[column].astype("string").fillna("__MISSING__")
        oof_values = np.full(len(train_x), prior, dtype=float)

        for fit_indices, holdout_indices in inner_splits:
            stats = pd.DataFrame(
                {
                    "key": train_keys.iloc[fit_indices].to_numpy(),
                    "target": y[fit_indices],
                }
            ).groupby("key", observed=True)["target"].agg(["sum", "count"])
            encoded = (stats["sum"] + TARGET_ENCODING_SMOOTHING * prior) / (
                stats["count"] + TARGET_ENCODING_SMOOTHING
            )
            oof_values[holdout_indices] = (
                train_keys.iloc[holdout_indices].map(encoded).fillna(prior).to_numpy()
            )

        full_stats = pd.DataFrame({"key": train_keys.to_numpy(), "target": y})
        full_stats = full_stats.groupby("key", observed=True)["target"].agg(
            ["sum", "count"]
        )
        full_encoded = (
            full_stats["sum"] + TARGET_ENCODING_SMOOTHING * prior
        ) / (full_stats["count"] + TARGET_ENCODING_SMOOTHING)
        feature_name = f"{column}_target_mean"
        train_encoded[feature_name] = oof_values
        valid_encoded[feature_name] = (
            valid_keys.map(full_encoded).fillna(prior).to_numpy()
        )
        test_encoded[feature_name] = (
            test_keys.map(full_encoded).fillna(prior).to_numpy()
        )
    return train_encoded, valid_encoded, test_encoded


def make_model_factories():
    return {
        "LightGBM": lambda: LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            learning_rate=0.02,
            num_leaves=31,
            max_depth=6,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_estimators=MAX_ITERATIONS,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=-1,
        ),
        "CatBoost": lambda: CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            learning_rate=0.025,
            depth=6,
            l2_leaf_reg=5.0,
            iterations=MAX_ITERATIONS,
            random_seed=RANDOM_SEED,
            verbose=False,
            thread_count=-1,
            allow_writing_files=False,
        ),
        "XGBoost": lambda: XGBClassifier(
            enable_categorical=True,
            tree_method="hist",
            objective="binary:logistic",
            eval_metric="logloss",
            learning_rate=0.02,
            max_depth=5,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_estimators=MAX_ITERATIONS,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=0,
        ),
    }


def fit_fold_model(name, model, train_x, train_y, valid_x, valid_y, cat_columns):
    if name == "CatBoost":
        model.fit(
            train_x,
            train_y,
            cat_features=cat_columns,
            eval_set=(valid_x, valid_y),
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            use_best_model=True,
            verbose=False,
        )
    elif name == "LightGBM":
        model.fit(
            train_x,
            train_y,
            eval_set=[(valid_x, valid_y)],
            eval_metric="binary_logloss",
            callbacks=[
                early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                log_evaluation(0),
            ],
        )
    else:
        model.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS)
        model.fit(
            train_x,
            train_y,
            eval_set=[(valid_x, valid_y)],
            verbose=False,
        )
    return model


def optimize_blend(probabilities, target):
    """Find nonnegative probability blend weights summing to one."""
    n_models = probabilities.shape[1]

    def objective(weights):
        return log_loss(target, probabilities @ weights, labels=[0, 1])

    result = minimize(
        objective,
        x0=np.full(n_models, 1.0 / n_models),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Blend-weight optimization failed: {result.message}")
    weights = np.clip(result.x, 0.0, 1.0)
    weights /= weights.sum()
    return weights


def evaluate_and_select_ensemble(oof_matrix, y, test_matrix, fold_splits, model_names):
    """Compare fold-trained probability blends with fold-trained Platt models."""
    blend_oof = np.full(len(y), np.nan)
    platt_oof = np.full(len(y), np.nan)
    meta_fold_weights = []
    meta_metrics = []

    for fold, (fit_indices, holdout_indices) in enumerate(fold_splits, start=1):
        fit_probabilities = oof_matrix[fit_indices]
        holdout_probabilities = oof_matrix[holdout_indices]
        weights = optimize_blend(fit_probabilities, y[fit_indices])
        blend_oof[holdout_indices] = holdout_probabilities @ weights

        meta_model = LogisticRegression(max_iter=2000, solver="lbfgs")
        meta_model.fit(
            logit(np.clip(fit_probabilities, 1e-6, 1.0 - 1e-6)),
            y[fit_indices],
        )
        platt_oof[holdout_indices] = meta_model.predict_proba(
            logit(np.clip(holdout_probabilities, 1e-6, 1.0 - 1e-6))
        )[:, 1]
        meta_fold_weights.append(weights)
        meta_metrics.append(
            {
                "fold": fold,
                "blend_log_loss": log_loss(
                    y[holdout_indices], blend_oof[holdout_indices], labels=[0, 1]
                ),
                "blend_roc_auc": roc_auc_score(
                    y[holdout_indices], blend_oof[holdout_indices]
                ),
                "platt_log_loss": log_loss(
                    y[holdout_indices], platt_oof[holdout_indices], labels=[0, 1]
                ),
                "platt_roc_auc": roc_auc_score(
                    y[holdout_indices], platt_oof[holdout_indices]
                ),
            }
        )

    blend_cv_loss = log_loss(y, blend_oof, labels=[0, 1])
    platt_cv_loss = log_loss(y, platt_oof, labels=[0, 1])
    blend_weights = optimize_blend(oof_matrix, y)
    final_platt = LogisticRegression(max_iter=2000, solver="lbfgs")
    final_platt.fit(logit(np.clip(oof_matrix, 1e-6, 1.0 - 1e-6)), y)

    if platt_cv_loss < blend_cv_loss:
        selected_name = "Platt"
        test_prediction = final_platt.predict_proba(
            logit(np.clip(test_matrix, 1e-6, 1.0 - 1e-6))
        )[:, 1]
        selected_oof = platt_oof
    else:
        selected_name = "Blend"
        test_prediction = test_matrix @ blend_weights
        selected_oof = blend_oof

    print(f"OOF blend weights ({dict(zip(model_names, blend_weights))})")
    print(
        f"Meta-CV log loss: blend={blend_cv_loss:.6f}, "
        f"Platt={platt_cv_loss:.6f}; selected={selected_name}"
    )
    return (
        selected_name,
        np.clip(test_prediction, 1e-5, 1.0 - 1e-5),
        selected_oof,
        meta_metrics,
        meta_fold_weights,
        blend_weights,
    )


def save_fold_indices(fold_splits, path):
    arrays = {}
    for fold, (train_indices, valid_indices) in enumerate(fold_splits, start=1):
        arrays[f"fold_{fold}_train"] = train_indices
        arrays[f"fold_{fold}_valid"] = valid_indices
    np.savez_compressed(path, **arrays)
    print(f"Saved exact CV fold indices to {path}")


def run_pipeline(train_path, test_path, output_path, folds_path, metrics_path):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    y, _, categorical_columns, group_column, test_df = audit_data(
        train_df, test_df
    )
    X, X_test, categorical_columns = build_features(train_df, test_df)
    if X.isna().any().any() or X_test.isna().any().any():
        print(
            "Note: numeric missing values are retained for the tree models' "
            "native missing-value handling."
        )
    print(
        f"Engineered feature count: {X.shape[1]}; "
        f"categorical feature count: {len(categorical_columns)}"
    )

    if group_column:
        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED
        )
        fold_splits = list(
            splitter.split(X, y, groups=train_df[group_column])
        )
        print(f"Using StratifiedGroupKFold with group key {group_column!r}")
    else:
        splitter = StratifiedKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED
        )
        fold_splits = list(splitter.split(X, y))
        print("Using StratifiedKFold (no explicit group identifier found)")
    save_fold_indices(fold_splits, folds_path)

    model_names = list(make_model_factories())
    oof_predictions = {
        name: np.full(len(train_df), np.nan, dtype=float) for name in model_names
    }
    test_predictions = {
        name: np.zeros(len(test_df), dtype=float) for name in model_names
    }
    fold_metrics = []

    for fold, (train_indices, valid_indices) in enumerate(fold_splits, start=1):
        print(f"\nFold {fold}/{N_SPLITS}")
        fold_train_x, fold_valid_x, fold_test_x = smoothed_target_encode(
            X.iloc[train_indices],
            y.iloc[train_indices],
            X.iloc[valid_indices],
            X_test,
            categorical_columns,
            seed=RANDOM_SEED + fold,
        )
        fold_train_y = y.iloc[train_indices]
        fold_valid_y = y.iloc[valid_indices]

        for name, factory in make_model_factories().items():
            print(f"  Fitting {name}")
            model_train_x = fold_train_x
            model_valid_x = fold_valid_x
            model_test_x = fold_test_x
            if name == "CatBoost":
                model_train_x = fold_train_x.copy()
                model_valid_x = fold_valid_x.copy()
                model_test_x = fold_test_x.copy()
                for column in categorical_columns:
                    model_train_x[column] = model_train_x[column].astype(str)
                    model_valid_x[column] = model_valid_x[column].astype(str)
                    model_test_x[column] = model_test_x[column].astype(str)
            model = fit_fold_model(
                name,
                factory(),
                model_train_x,
                fold_train_y,
                model_valid_x,
                fold_valid_y,
                categorical_columns,
            )
            valid_probability = model.predict_proba(model_valid_x)[:, 1]
            test_probability = model.predict_proba(model_test_x)[:, 1]
            oof_predictions[name][valid_indices] = valid_probability
            test_predictions[name] += test_probability / N_SPLITS
            fold_metrics.append(
                {
                    "model": name,
                    "fold": fold,
                    "log_loss": log_loss(
                        fold_valid_y, valid_probability, labels=[0, 1]
                    ),
                    "roc_auc": roc_auc_score(fold_valid_y, valid_probability),
                }
            )
            best_iteration = getattr(
                model, "best_iteration_", getattr(model, "best_iteration", None)
            )
            print(
                f"    log_loss={fold_metrics[-1]['log_loss']:.6f}, "
                f"ROC-AUC={fold_metrics[-1]['roc_auc']:.6f}, "
                f"best_iteration={best_iteration}"
            )

    if any(np.isnan(predictions).any() for predictions in oof_predictions.values()):
        raise RuntimeError("At least one training row is missing an OOF prediction")
    oof_matrix = np.column_stack([oof_predictions[name] for name in model_names])
    test_matrix = np.column_stack([test_predictions[name] for name in model_names])
    (
        selected_ensemble,
        final_test_predictions,
        ensemble_oof,
        meta_metrics,
        _,
        _,
    ) = evaluate_and_select_ensemble(
        oof_matrix, y.to_numpy(), test_matrix, fold_splits, model_names
    )

    for fold_metric in meta_metrics:
        fold_metrics.extend(
            [
                {
                    "model": "Ensemble Blend",
                    "fold": fold_metric["fold"],
                    "log_loss": fold_metric["blend_log_loss"],
                    "roc_auc": fold_metric["blend_roc_auc"],
                },
                {
                    "model": "Ensemble Platt",
                    "fold": fold_metric["fold"],
                    "log_loss": fold_metric["platt_log_loss"],
                    "roc_auc": fold_metric["platt_roc_auc"],
                },
            ]
        )

    metric_frame = pd.DataFrame(fold_metrics)
    overall_rows = []
    for name in model_names:
        overall_rows.append(
            {
                "model": name,
                "fold": "OOF",
                "log_loss": log_loss(y, oof_predictions[name], labels=[0, 1]),
                "roc_auc": roc_auc_score(y, oof_predictions[name]),
            }
        )
    overall_rows.append(
        {
            "model": f"Selected Ensemble ({selected_ensemble})",
            "fold": "Meta-CV",
            "log_loss": log_loss(y, ensemble_oof, labels=[0, 1]),
            "roc_auc": roc_auc_score(y, ensemble_oof),
        }
    )
    metric_frame = pd.concat(
        [metric_frame, pd.DataFrame(overall_rows)], ignore_index=True
    )
    print("\nFold CV Log Loss and ROC AUC")
    print(
        metric_frame.to_string(
            index=False,
            formatters={
                "log_loss": lambda value: f"{value:.6f}",
                "roc_auc": lambda value: f"{value:.6f}",
            },
        )
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metric_frame.to_csv(metrics_path, index=False)
    print(f"Saved fold and OOF metrics to {metrics_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame(
        {
            ID_COLUMN: test_df[ID_COLUMN].to_numpy(),
            "Target": np.clip(final_test_predictions, 1e-5, 1.0 - 1e-5),
        }
    )
    if submission.columns.tolist() != [ID_COLUMN, "Target"]:
        raise ValueError(f"Unexpected submission columns: {submission.columns.tolist()}")
    if len(submission) != len(test_df):
        raise ValueError("Submission row count does not match test data")
    if submission[ID_COLUMN].isna().any() or not submission[ID_COLUMN].is_unique:
        raise ValueError("Submission IDs must be complete and unique")
    if not np.isfinite(submission["Target"].to_numpy()).all():
        raise ValueError("Submission predictions contain NaN or infinite values")
    if not submission["Target"].between(1e-5, 1.0 - 1e-5).all():
        raise ValueError("Submission predictions are outside the clipping bounds")
    submission.to_csv(output_path, index=False)
    print(f"Verified and wrote {len(submission):,} predictions to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("Train.csv"))
    parser.add_argument("--test", type=Path, default=Path("Test.csv"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument(
        "--fold-indices", type=Path, default=Path("cv_fold_indices_seed42.npz")
    )
    parser.add_argument(
        "--metrics-output", type=Path, default=Path("cv_metrics.csv")
    )
    args = parser.parse_args()
    run_pipeline(
        args.train,
        args.test,
        args.output,
        args.fold_indices,
        args.metrics_output,
    )


if __name__ == "__main__":
    main()
