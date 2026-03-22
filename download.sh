#!/usr/bin/env sh
set -eu

BASE_URL='https://storage.yandexcloud.net/data-fusion-2026/2%20CyberShelf'

for name in \
  train_target.parquet \
  sample_submit.parquet \
  train_main_features.parquet \
  train_extra_features.parquet \
  test_main_features.parquet \
  test_extra_features.parquet
do
  path="/data/$name"

  if [ -f "$path" ]; then
    echo "Skip: $name already exists"
  else
    echo "Download: $name"
    wget -O "$path" "$BASE_URL/$name"
  fi
done
