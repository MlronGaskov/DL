from pygments.lexer import default
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import glob

from catboost import Pool, CatBoostClassifier
from sklearn.metrics import roc_auc_score
from catboost import Pool, EShapCalcType, EFeaturesSelectionAlgorithm
from catboost import cv
from sklearn.metrics import roc_auc_score
import optuna

DATA_DIR = "/home/andrey/learn/fusion/data"
NON_CAT_FEATURES = {"cat_feature_52", "cat_feature_34","cat_feature_39"}

T = "2_4"
VALIDATE = False
TARGET = f"target_{T}"
PREDICT = f"predict_{T}"
NEGATIVE_RATIO = 20
target = pl.read_parquet(f"{DATA_DIR}/train_target.parquet", columns=[TARGET]).to_pandas()
y = target[TARGET].to_numpy()
P = sum(y)
N = 750_000
w = (N - P) / P
w = min(w, 3000)
print(f"count: {P}, weight: {w}")

all_idx = np.arange(len(y))
if VALIDATE:
    train_idx, val_idx = train_test_split(
        all_idx,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
else:
    train_idx = all_idx
    val_idx = all_idx[0:0]

train_y = y[train_idx]

pos_idx = train_idx[train_y == 1]
neg_idx = train_idx[train_y == 0]

n_pos = len(pos_idx)
n_neg_take = min(len(neg_idx), NEGATIVE_RATIO * n_pos)

rng = np.random.default_rng(42)
neg_idx_sub = rng.choice(neg_idx, size=n_neg_take, replace=False)

train_idx_sub = np.concatenate([pos_idx, neg_idx_sub])
train_idx_sub.sort()

print("full train:", len(train_idx))
print("val:", len(val_idx))
print("train positives:", len(pos_idx))
print("train negatives taken:", len(neg_idx_sub))
print("subsampled train:", len(train_idx_sub))

def load_rows_from_parquet_by_index(
    parquet_path: str,
    row_indices: np.ndarray,
    batch_size: int = 50_000,
    columns: list[str] | None = None,
) -> pl.DataFrame:
    row_indices = np.asarray(row_indices, dtype=np.int64)
    row_indices.sort()

    pf = pq.ParquetFile(parquet_path)

    result_parts = []
    ptr = 0
    offset = 0
    total_needed = len(row_indices)

    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        if ptr >= total_needed:
            break

        batch_len = batch.num_rows
        batch_start = offset
        batch_end = offset + batch_len

        left = np.searchsorted(row_indices, batch_start, side="left")
        right = np.searchsorted(row_indices, batch_end, side="left")

        if right > left:
            local_idx = row_indices[left:right] - batch_start
            batch_pl = pl.from_arrow(batch)
            selected = batch_pl[local_idx.tolist()]
            result_parts.append(selected)
            ptr = right

        offset = batch_end

    if not result_parts:
        return pl.DataFrame()

    return pl.concat(result_parts, how="vertical")


features_path = f"{DATA_DIR}/train_wide_features.parquet"
ALL_FEATURES = pl.read_parquet(features_path, n_rows=2).to_pandas().columns[1:].tolist()

X_train_sub = load_rows_from_parquet_by_index(
    parquet_path=features_path,
    row_indices=train_idx_sub,
    batch_size=20_000,
    columns=ALL_FEATURES,
)
y_train_sub = y[train_idx_sub]
if VALIDATE:
    X_val = load_rows_from_parquet_by_index(features_path, val_idx, batch_size=20_000, columns=ALL_FEATURES)
    y_val = y[val_idx]
else:
    X_val = None
    y_val = None


TRAIN_FEATURES = ALL_FEATURES
TRAIN_CAT_FEATURES = [c for c in TRAIN_FEATURES if c.startswith("cat_feature") and c not in NON_CAT_FEATURES]
train_pool = Pool(X_train_sub.to_pandas(), y_train_sub, cat_features=TRAIN_CAT_FEATURES)
if VALIDATE:
    val_pool = Pool(X_val.to_pandas(), y_val, cat_features=TRAIN_CAT_FEATURES)
else:
    val_pool = None


params = None
cv_res = None

def objective(trial):
    global params, cv_res
    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 300,
        "task_type": "GPU",
        "devices": "0",
        "verbose": False,
        "depth": trial.suggest_int("depth", 2, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "scale_pos_weight": NEGATIVE_RATIO
    }

    cv_res = cv(train_pool, params, fold_count=4, shuffle=True, partition_random_seed=42)
    idx = cv_res["test-AUC-mean"].idxmax()
    print(f"----> {cv_res.loc[idx, "iterations"]}")

    return cv_res["test-AUC-mean"].max()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=150)

best_trial_params = study.best_trial.params
best_trial_params, study.best_value


params = {
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "iterations": 1500,
    "task_type": "GPU",
    "devices": "0",
    "verbose": False,
    "depth": best_trial_params["depth"],
    "learning_rate": best_trial_params["learning_rate"],
    "scale_pos_weight": NEGATIVE_RATIO
}
cv_res = cv(train_pool, params, fold_count=5, shuffle=True, partition_random_seed=42)
best_iterations = cv_res.loc[cv_res["test-AUC-mean"].idxmax(), "iterations"] + 1
best_auc = cv_res["test-AUC-mean"].max()
print(f"----> AUC {best_auc} on {best_iterations} iteration")


