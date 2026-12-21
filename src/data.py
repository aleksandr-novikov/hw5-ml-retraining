"""Repeat the credit-g split from HW4, reserving the last 200 IDs for A/B."""

import hashlib

import pandas as pd
from scipy.stats import ks_2samp
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from .config import ROOT, RUN, SEED, SHIFT, THRESHOLD, save

# Don't let changes to the upstream data silently invalidate comparisons.
CHECKSUM = "8df72b1cd8b1f9bd558a468908de58c222881297aaa0203a1da2b00b8f1da0fe"


def load_credit():
    ds = fetch_openml(data_id=31, as_frame=True, data_home=str(ROOT / "data/openml"))
    frame = ds.data.copy()
    frame["sex"] = frame.personal_status.astype(str).str.split().str[0]
    frame["target"] = (ds.target.astype(str) == "good").astype(int)
    digest = hashlib.sha256(frame.to_csv(index=True).encode()).hexdigest()
    if digest != CHECKSUM:
        raise ValueError(f"Unexpected credit-g snapshot: {digest}")
    return frame


def split(frame, shift):
    def partition(df, n):
        strata = df.target.astype(str) + "_" + df.sex
        return train_test_split(df, test_size=n, random_state=SEED, stratify=strata)

    old, remaining = partition(frame, 400)
    recent, test = partition(remaining, 200)
    for batch in (recent, test):
        batch["age"] = batch.age + shift
    update, valid = partition(recent, 50)
    return {
        k: v.drop(columns=["sex", "personal_status"])
        for k, v in dict(old=old, update=update, valid=valid, test=test).items()
    }


def prepare():
    data = split(load_credit(), SHIFT)
    RUN.mkdir(parents=True, exist_ok=True)
    for name, df in data.items():
        df.to_csv(RUN / f"{name}.csv", index_label="user_id")
    save(
        RUN / "dataset.json",
        dict(shift=SHIFT, seed=SEED, sha256=CHECKSUM, sizes={k: len(v) for k, v in data.items()}),
    )
    print("credit-g", {k: len(v) for k, v in data.items()})


def batch(name):
    return pd.read_csv(RUN / f"{name}.csv", index_col="user_id")


def drift(old, current, limit):
    result = ks_2samp(old, current)
    return dict(
        feature="age",
        ks=float(result.statistic),
        p=float(result.pvalue),
        limit=limit,
        retrain=bool(result.statistic > limit),
    )


def monitor():
    recent = pd.concat([batch("update"), batch("valid")])
    result = drift(batch("old").age, recent.age, THRESHOLD)
    save(RUN / "drift.json", result)
    print(result)
