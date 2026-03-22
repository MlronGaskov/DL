import os

import polars as pl


def build_wide(main_path: str, extra_path: str, out_path: str) -> None:
    if os.path.exists(out_path):
        print(f"Skip: {out_path} already exists")
        return

    lf_main = pl.scan_parquet(main_path).drop("customer_id")
    lf_extra = pl.scan_parquet(extra_path).drop("customer_id")

    lf_wide = pl.concat([lf_main, lf_extra], how="horizontal").with_columns(
        pl.all().cast(pl.Float16)
    )

    lf_wide.sink_parquet(out_path)
    print(f"Saved: {out_path}")


def main() -> None:
    build_wide(
        "data/train_main_features.parquet",
        "data/train_extra_features.parquet",
        "data/train_wide_features.parquet",
    )
    build_wide(
        "data/test_main_features.parquet",
        "data/test_extra_features.parquet",
        "data/test_wide_features.parquet",
    )


if __name__ == "__main__":
    main()
