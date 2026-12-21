import copy
import sqlite3

import numpy as np
import pandas as pd
import pytest

from app import assign, create_app, set_share
from src.analysis import apply_decision, compare, policy
from src.data import drift, split


def test_drift_threshold_is_strict():
    assert not drift([1, 2, 3], [1, 2, 3], 0)["retrain"]
    assert not drift([1, 2], [2, 3], 0.5)["retrain"]
    assert drift([1, 2], [3, 4], 0.2)["retrain"]


def test_data_split_and_label_integrity():
    frame = pd.DataFrame(
        dict(
            age=[30] * 1000,
            target=[0, 1, 1, 1] * 250,
            sex=["m", "f", "m", "f"] * 250,
            personal_status=["x"] * 1000,
        )
    )
    data = split(frame, 15)
    assert [len(x) for x in data.values()] == [600, 150, 50, 200]
    pooled = pd.concat(data.values()).sort_index()
    assert pooled.index.is_unique and list(pooled) == ["age", "target"]
    assert pooled.target.equals(frame.target)
    assert (data["old"].age == 30).all() and (data["test"].age == 45).all()


class Dummy:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, x):
        assert list(x.columns) == ["age", "status"]
        return np.array([[1 - self.p, self.p]])


@pytest.fixture()
def http(tmp_path):
    return create_app(
        {"A": Dummy(0.1), "B": Dummy(0.9)},
        {"A": 1, "B": 2},
        {"age": True, "status": False},
        tmp_path,
    ).test_client()


def test_sticky_share_and_log(http, tmp_path):
    config = tmp_path / "traffic.json"
    set_share(config, 0)
    payload = {"user_id": "1", "features": {"age": 42, "status": "ok"}}

    def send():
        rep = http.post("/predict", json=payload)
        assert rep.status_code == 200
        return rep.get_json()

    assert send()["arm"] == "A"
    set_share(config, 1)
    assert http.get("/status").get_json()["b_share"] == 1
    assert send()["arm"] == "A"
    payload["user_id"] = "2"
    assert send() == dict(arm="B", version=2, prediction=1, probability=0.9)
    with sqlite3.connect(tmp_path / "requests.sqlite") as db:
        rows = db.execute(
            "select arm,version,prediction,features from requests order by id"
        ).fetchall()
    assert [row[:3] for row in rows] == [("A", "1", 0), ("A", "1", 0), ("B", "2", 1)]
    assert '"age": 42' in rows[0][3]


@pytest.mark.parametrize("ratio", [0.3, 0.5])
def test_split(ratio):
    assert abs(sum(assign(i, ratio) == "B" for i in range(10000)) / 10000 - ratio) < 0.02


def test_invalid_share(tmp_path):
    with pytest.raises(ValueError):
        set_share(tmp_path / "traffic.json", 1.01)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"user_id": "x", "features": {"age": 10, "status": "y", "target": 1}},
        {"user_id": 1, "features": {"age": None, "status": "n"}},
        {"user_id": 1, "features": {"age": False, "status": "n"}},
    ],
)
def test_missing_or_leaking_features(http, body):
    assert http.post("/predict", json=body).status_code == 400


def test_gate_cases():
    a = dict(n=100, roc_auc=0.8, accuracy=0.77, recall=0.85, f1=0.83, utility_per_case=1)
    b = dict(a, accuracy=0.9)
    assert policy(a, b, 0.001)["promote"]
    assert not policy(a, b, 0.05)["promote"]
    assert not policy(a, b, None)["promote"]
    for change in (
        dict(recall=0.83),
        dict(f1=0.80),
        dict(n=5),
        dict(roc_auc=None),
        dict(utility_per_case=0),
        dict(accuracy=0.7),
    ):
        assert not policy(a, dict(b, **change), 0.001)["promote"]


def test_compare_and_registry(monkeypatch):
    y = [0, 1] * 100
    pred = copy.copy(y)
    pred[:40] = [1, 0] * 20
    df = pd.DataFrame(
        dict(arm=["A"] * 100 + ["B"] * 100, target=y, prediction=pred, probability=pred)
    )
    decision = compare(df)
    assert decision["promote"] and decision["A"]["confusion"] == [[30, 20], [20, 30]]
    from unittest.mock import Mock

    client = Mock()
    apply_decision(client, 2, decision)
    client.transition_model_version_stage.assert_called_once_with(
        "credit-g", "2", "Production", archive_existing_versions=True
    )
    client.reset_mock()
    apply_decision(client, 2, compare(df.assign(arm="A")))
    client.transition_model_version_stage.assert_not_called()


def test_degenerate_comparison():
    df = pd.DataFrame(
        dict(arm=["A", "B"] * 50, target=[0] * 100, prediction=[0] * 100, probability=[0] * 100)
    )
    result = compare(df)
    assert result["A"]["roc_auc"] is None
    assert result["p_accuracy"] is None and not result["promote"]
