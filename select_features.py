import os

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.model_selection import train_test_split

SEED = 42
LOAD_BATCH_SIZE = 50_000
SUBSAMPLE_SIZE = 120_000
TOP_K_FEATURES = 300
NUM_BOOST_ROUND = 100
PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "max_depth": 5,
    "eta": 0.10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 2,
    "lambda": 1.0,
    "alpha": 0.0,
    "seed": SEED,
    "nthread": -1,
}
TRAIN_TARGET_PATH = "data/train_target.parquet"
TRAIN_FEATURES_PATH = "data/train_wide_features.parquet"
SELECTED_FEATURES_PATH = "data/selected_features"
os.makedirs(SELECTED_FEATURES_PATH, exist_ok=True)


def load_parquet_subsample(path: str, idx: np.ndarray) -> pl.DataFrame:
    parts = []
    offset = 0

    for batch in pq.ParquetFile(path).iter_batches(batch_size=LOAD_BATCH_SIZE):
        left = np.searchsorted(idx, offset)
        right = np.searchsorted(idx, offset + batch.num_rows)
        parts.append(pl.from_arrow(batch)[(idx[left:right] - offset).tolist()])
        offset += batch.num_rows

    return pl.concat(parts, how="vertical")


def subsample(target_size: int, y: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    all_idx = np.arange(y.size)
    pos_idx = np.flatnonzero(y == 1)

    if pos_idx.size < SUBSAMPLE_SIZE / 2:
        neg_idx = np.flatnonzero(y == 0)
        neg_take = rng.choice(neg_idx, size=target_size - pos_idx.size, replace=False)
        idx = np.concatenate((pos_idx, neg_take))
    else:
        idx = rng.choice(all_idx, size=target_size, replace=False)

    return np.sort(idx)


def select_topk_features(X: pl.DataFrame, y: np.ndarray) -> list[str]:
    feature_names = X.columns

    train_idx, valid_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
    )

    dtrain = xgb.DMatrix(X[train_idx.tolist(), :], label=y[train_idx], feature_names=feature_names)
    dvalid = xgb.DMatrix(X[valid_idx.tolist(), :], label=y[valid_idx], feature_names=feature_names)

    model = xgb.train(
        params=PARAMS,
        dtrain=dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        evals=[(dvalid, "valid")],
        early_stopping_rounds=20,
        verbose_eval=100,
    )

    score = model.get_score(importance_type="gain")
    return sorted(feature_names, key=lambda f: score.get(f, 0.0), reverse=True)[:TOP_K_FEATURES]


def save_selected_features(path: str, features: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(features))
        f.write("\n")


def main() -> None:
    targets = [
        c for c in pl.read_parquet(TRAIN_TARGET_PATH, n_rows=2).columns if c.startswith("target_")
    ]

    for target in targets:
        print(f"\n===== feature selection for {target} =====")
        target_features_path = f"{SELECTED_FEATURES_PATH}/{target}.txt"
        if os.path.exists(target_features_path):
            print(f"Skip: {target_features_path} already exists")
            continue

        y = pl.read_parquet(TRAIN_TARGET_PATH, columns=[target])[target].to_numpy()
        print(f"positives: {int(y.sum())}, total: {len(y)}")
        idx = subsample(SUBSAMPLE_SIZE, y)
        X = load_parquet_subsample(TRAIN_FEATURES_PATH, idx)
        selected_features = select_topk_features(X, y[idx])
        save_selected_features(target_features_path, selected_features)
        print(f"{target_features_path} created")


if __name__ == "__main__":
    main()
