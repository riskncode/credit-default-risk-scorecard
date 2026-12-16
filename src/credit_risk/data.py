"""Loading the Home Credit tables with memory-friendly dtypes."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

TABLES = {
    "application_train": True,  # required
    "bureau": True,  # required
    "bureau_balance": True,  # required
    "application_test": False,  # optional: unlabelled population used for out-of-sample PSI
}

BUREAU_BALANCE_DTYPES = {"SK_ID_BUREAU": "int32", "MONTHS_BALANCE": "int16", "STATUS": "category"}


def _find(data_dir: Path, name: str) -> Path | None:
    for cand in (data_dir / f"{name}.csv", data_dir / f"{name}.csv.zip", data_dir / f"{name}.parquet"):
        if cand.exists():
            return cand
    return None


def extract_kaggle_zip(zip_path: Path, data_dir: Path) -> None:
    """Unpack the competition zip (home-credit-default-risk.zip) into data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if Path(member).stem in TABLES:
                zf.extract(member, data_dir)


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes("int64").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def load_tables(data_dir: str | Path, nrows: int | None = None) -> dict[str, pd.DataFrame]:
    """Read the tables. ``nrows`` limits the applications read; child tables are then filtered to them."""
    data_dir = Path(data_dir)
    zips = list(data_dir.glob("home-credit-default-risk*.zip"))
    if zips and _find(data_dir, "application_train") is None:
        extract_kaggle_zip(zips[0], data_dir)

    out: dict[str, pd.DataFrame] = {}
    for name, required in TABLES.items():
        path = _find(data_dir, name)
        if path is None:
            if required:
                raise FileNotFoundError(f"{name}.csv not found in {data_dir}")
            continue
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            kw = {"dtype": BUREAU_BALANCE_DTYPES} if name == "bureau_balance" else {}
            df = pd.read_csv(path, **kw)
        out[name] = _downcast(df) if name != "bureau_balance" else df

    if nrows is not None:
        app = out["application_train"].sample(n=min(nrows, len(out["application_train"])), random_state=0)
        out["application_train"] = app.reset_index(drop=True)
        keep = set(app["SK_ID_CURR"])
        if "application_test" in out:
            out["application_test"] = out["application_test"].head(nrows)
            keep |= set(out["application_test"]["SK_ID_CURR"])
        out["bureau"] = out["bureau"][out["bureau"]["SK_ID_CURR"].isin(keep)].reset_index(drop=True)
        out["bureau_balance"] = out["bureau_balance"][
            out["bureau_balance"]["SK_ID_BUREAU"].isin(set(out["bureau"]["SK_ID_BUREAU"]))
        ].reset_index(drop=True)
    return out
