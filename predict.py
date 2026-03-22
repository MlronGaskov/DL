import argparse
import os

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

NUM_BOOST_ROUND = 800
EARLY_STOPPING_ROUNDS = 50
RANDOM_SEED = 42
N_SPLITS = 5
TOP_K_META_FEATURES = 10
MIN_ABS_CORR = 0.05

PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "max_depth": 6,
    "eta": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.8,
    "min_child_weight": 2,
    "lambda": 1.0,
    "alpha": 0.0,
    "seed": RANDOM_SEED,
    "nthread": -1,
}
TRAIN_TARGET_PATH = "data/train_target.parquet"
TRAIN_FEATURES_PATH = "data/train_wide_features.parquet"
TEST_FEATURES_PATH = "data/test_wide_features.parquet"
SELECTED_FEATURES_PATH = "data/selected_features"
SAMPLE_SUBMIT_PATH = "data/sample_submit.parquet"

TRAIN_META_FEATURES_PATH = "data/train_meta_features.parquet"
TEST_META_FEATURES_PATH = "data/test_meta_features.parquet"
MY_SUBMIT_PATH = "data/my_submit.parquet"

if not os.path.exists(TRAIN_META_FEATURES_PATH):
    pl.read_parquet(TRAIN_TARGET_PATH, columns=["customer_id"]).write_parquet(
        TRAIN_META_FEATURES_PATH
    )
if not os.path.exists(TEST_META_FEATURES_PATH):
    pl.read_parquet(SAMPLE_SUBMIT_PATH, columns=["customer_id"]).write_parquet(
        TEST_META_FEATURES_PATH
    )
if not os.path.exists(MY_SUBMIT_PATH):
    pl.read_parquet(SAMPLE_SUBMIT_PATH, columns=["customer_id"]).write_parquet(MY_SUBMIT_PATH)


def load_selected_features(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def fit_predict_oof_and_test(
    X_train: pl.DataFrame,
    y_train: np.ndarray,
    X_test: pl.DataFrame,
    selected_features: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    dtest = xgb.DMatrix(X_test, feature_names=selected_features)

    fold_scores = []
    fold_best_rounds = []

    oof_pred = np.zeros(len(X_train), dtype=np.float64)
    test_pred_sum = np.zeros(len(X_test), dtype=np.float64)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X_train, y_train)):
        print(f"\n===== FOLD {fold}/{N_SPLITS} =====")
        dtrain = xgb.DMatrix(
            X_train[train_idx.tolist(), :],
            label=y_train[train_idx],
            feature_names=selected_features,
        )
        dvalid = xgb.DMatrix(
            X_train[valid_idx.tolist(), :],
            label=y_train[valid_idx],
            feature_names=selected_features,
        )

        model = xgb.train(
            params=PARAMS,
            dtrain=dtrain,
            num_boost_round=NUM_BOOST_ROUND,
            evals=[(dvalid, "valid")],
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose_eval=400,
        )
        best_num_boost_round = model.best_iteration + 1
        best_valid_score = float(model.best_score)

        print(f"fold {fold}: best_num_boost_round = {best_num_boost_round}")
        print(f"fold {fold}: best_valid_score = {best_valid_score}")

        fold_scores.append(best_valid_score)
        fold_best_rounds.append(best_num_boost_round)

        oof_pred[valid_idx] = model.predict(dvalid, iteration_range=(0, best_num_boost_round))
        test_pred_sum += model.predict(dtest, iteration_range=(0, best_num_boost_round))

    print("\n===== OOF SUMMARY =====")
    print(f"mean_best_valid_score = {np.mean(fold_scores):.6f}")
    print(f"std_best_valid_score = {np.std(fold_scores):.6f}")
    print(f"mean_best_num_boost_round = {np.mean(fold_best_rounds):.2f}")

    return oof_pred, test_pred_sum / N_SPLITS


def find_meta_features_for_targets(
    top_k: int = 10,
    min_abs_corr: float = 0.05,
) -> dict[str, list[str]]:
    train_targets = pl.read_parquet(TRAIN_TARGET_PATH)
    cols = train_targets.columns[1:]
    corr = abs(train_targets.select(cols).corr().to_numpy())
    np.fill_diagonal(corr, 0)
    result = dict()
    for i, target in enumerate(cols):
        candidates = list(zip(cols, corr[i]))
        candidates.sort(key=lambda x: x[1], reverse=True)
        result[target] = [
            name.replace("target", "predict") for name, v in candidates if v > min_abs_corr
        ][:top_k]
    return result


def predict_oof() -> None:
    targets = [
        c for c in pl.read_parquet(TRAIN_TARGET_PATH, n_rows=2).columns if c.startswith("target_")
    ]
    train_meta_features = pl.read_parquet(TRAIN_META_FEATURES_PATH)
    test_meta_features = pl.read_parquet(TEST_META_FEATURES_PATH)

    for target in targets:
        predict = target.replace("target", "predict")
        print(f"\n===== oof predictions for {target} =====")
        if predict in train_meta_features.columns and predict in test_meta_features.columns:
            print(f"Skip: {predict} feature already exists")
            continue
        selected_features = load_selected_features(f"{SELECTED_FEATURES_PATH}/{target}.txt")
        X_train = pl.read_parquet(TRAIN_FEATURES_PATH, columns=selected_features)
        X_test = pl.read_parquet(TEST_FEATURES_PATH, columns=selected_features)
        y_train = pl.read_parquet(TRAIN_TARGET_PATH, columns=[target])[target].to_numpy()

        oof_pred, test_pred = fit_predict_oof_and_test(X_train, y_train, X_test, selected_features)
        train_meta_features = train_meta_features.with_columns(
            pl.Series(name=predict, values=oof_pred)
        )
        test_meta_features = test_meta_features.with_columns(
            pl.Series(name=predict, values=test_pred)
        )
        train_meta_features.write_parquet(TRAIN_META_FEATURES_PATH)
        test_meta_features.write_parquet(TEST_META_FEATURES_PATH)
        print(f"{predict} feature added")


def predict_submit() -> None:
    targets = [
        c for c in pl.read_parquet(TRAIN_TARGET_PATH, n_rows=2).columns if c.startswith("target_")
    ]
    my_submit = pl.read_parquet(MY_SUBMIT_PATH)

    target_meta_features = find_meta_features_for_targets(
        top_k=TOP_K_META_FEATURES, min_abs_corr=MIN_ABS_CORR
    )

    for target in targets:
        predict = target.replace("target", "predict")
        print(f"\n===== final prediction for {target} =====")
        if predict in my_submit.columns:
            print(f"Skip: {predict} feature already exists")
            continue
        selected_features = load_selected_features(f"{SELECTED_FEATURES_PATH}/{target}.txt")
        X_train = pl.read_parquet(TRAIN_FEATURES_PATH, columns=selected_features)
        X_test = pl.read_parquet(TEST_FEATURES_PATH, columns=selected_features)
        y_train = pl.read_parquet(TRAIN_TARGET_PATH, columns=[target])[target].to_numpy()
        meta_features = target_meta_features[target]
        if not meta_features:
            print(f"No metafeatures chosen for {target}")
        else:
            print(f"Metafeatures for target {len(meta_features)}: {meta_features}")
            train_meta_features = pl.read_parquet(TRAIN_META_FEATURES_PATH, columns=meta_features)
            test_meta_features = pl.read_parquet(TEST_META_FEATURES_PATH, columns=meta_features)
            X_train = pl.concat([X_train, train_meta_features], how="horizontal")
            X_test = pl.concat([X_test, test_meta_features], how="horizontal")

        _, test_pred = fit_predict_oof_and_test(
            X_train, y_train, X_test, selected_features + meta_features
        )
        my_submit = my_submit.with_columns(pl.Series(name=predict, values=test_pred))
        my_submit.write_parquet(MY_SUBMIT_PATH)
        print(f"{predict} feature added to my final submit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["oof", "submit"], nargs="?")
    args = parser.parse_args()

    if args.mode == "oof":
        predict_oof()
    else:
        predict_submit()
