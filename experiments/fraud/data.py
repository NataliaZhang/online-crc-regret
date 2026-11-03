"""The transaction stream of one seed: a random ordering of the dataset,
split into a pretraining prefix and the online segment, standardized with
statistics of the pretraining prefix only."""
from pathlib import Path

import numpy as np

from . import config as C

CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "creditcard.csv"
N_ROWS, N_FRAUDS = 284807, 492


def load_csv():
    import pandas as pd

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"{CSV_PATH} not found. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (see README.md).")
    df = pd.read_csv(CSV_PATH)
    if len(df) != N_ROWS or int(df["Class"].sum()) != N_FRAUDS:
        raise ValueError(f"{CSV_PATH} does not have {N_ROWS} rows and {N_FRAUDS} frauds")
    return df


def build_stream(df, seed):
    """Returns (z_pre, y_pre, z, y, lam_init): standardized features (29
    columns V1..V28, Amount) and labels of the pretraining prefix and of the
    online segment, and the initial decision lambda_1 ~ U[0, 1]^11, drawn
    right after the shuffle from the same random stream."""
    np.random.seed(seed)
    df = df.sample(frac=1)
    z_raw = np.array(df.iloc[:, 1:30])
    y = np.array(df["Class"]).astype(float)
    lam_init = np.random.rand(C.N_HIDDEN + 1)

    n_pre = int(round(C.PRETRAIN_FRAC * len(y)))
    z_fit = np.asarray(z_raw[:n_pre], dtype=np.float64)
    mean = z_fit.mean(axis=0)
    scale = z_fit.std(axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    z_pre = (z_fit - mean) / scale
    z_on = (z_raw[n_pre:] - mean) / scale
    return z_pre, y[:n_pre], z_on, y[n_pre:], lam_init
