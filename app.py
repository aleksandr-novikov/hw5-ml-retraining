"""Loopback A/B router. Only features, never the eventual outcome, enter /predict."""

import hashlib
import json
import math
import os
import sqlite3
from contextlib import closing

import pandas as pd
from flask import Flask, request

from src.config import B_SHARE, HOME, NAME, read, save


def assign(user_id, share):
    if not 0 <= share <= 1:
        raise ValueError("Invalid B share")
    value = hashlib.sha256(f"credit-g-v1:{user_id}".encode()).digest()[:8]
    return "B" if int.from_bytes(value, "big") < share * 2**64 else "A"


def set_share(path, share):
    if not 0 <= share <= 1:
        raise ValueError("B share must be in [0,1]")
    save(path, {"b_share": share})


def create_app(models, versions, schema, directory):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16384
    directory.mkdir(exist_ok=True, parents=True)
    split = directory / "traffic.json"
    if not split.exists():
        set_share(split, B_SHARE)
    db = directory / "requests.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS assignments(user_id TEXT PRIMARY KEY, arm TEXT);
        CREATE TABLE IF NOT EXISTS requests(
           id INTEGER PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
           user_id TEXT, arm TEXT, version TEXT, b_share REAL, features TEXT,
           probability REAL, prediction INTEGER);
        """)

    @app.get("/status")
    def status():
        return {"model": NAME, "versions": versions, **read(split)}

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or set(body) != {"user_id", "features"}:
            return {"error": "Expected user_id and features"}, 400
        uid, features = body["user_id"], body["features"]
        if type(uid) not in (str, int) or not str(uid).strip() or len(str(uid)) > 128:
            return {"error": "Invalid user_id"}, 400
        if not isinstance(features, dict) or set(features) != set(schema):
            return {"error": "Expected exactly the model features"}, 400
        for key, numeric in schema.items():
            val = features[key]
            if numeric:
                valid = type(val) in (float, int) and abs(val) < 1e12 and math.isfinite(val)
            else:
                valid = isinstance(val, str) and 0 < len(val.strip()) <= 200
            if not valid:
                return {"error": f"Invalid {key}"}, 400

        # A change in share applies to new users only, preserving the original assignment.
        uid = str(uid)
        share = read(split)["b_share"]
        with closing(sqlite3.connect(db, timeout=15)) as conn, conn:
            conn.execute(
                "INSERT OR IGNORE INTO assignments VALUES (?,?)", (uid, assign(uid, share))
            )
            arm = conn.execute("SELECT arm FROM assignments WHERE user_id=?", (uid,)).fetchone()[0]
            x = pd.DataFrame([features], columns=list(schema))
            probability = float(models[arm].predict_proba(x)[0, 1])
            prediction = int(probability >= 0.5)
            conn.execute(
                """INSERT INTO requests
                (user_id,arm,version,b_share,features,probability,prediction)
                VALUES (?,?,?,?,?,?,?)""",
                (
                    uid,
                    arm,
                    versions[arm],
                    share,
                    json.dumps(features, sort_keys=True),
                    probability,
                    prediction,
                ),
            )
        return dict(arm=arm, version=versions[arm], prediction=prediction, probability=probability)

    return app


def registry_app(directory, expected, dataset_dir):
    from src.registry import active, connect, load

    client = connect()
    prod, staged = active(client, "Production"), active(client, "Staging")
    if not prod or not staged:
        raise RuntimeError("Need both Production and Staging for an A/B test")
    versions = {"A": prod.version, "B": staged.version}
    if expected and any(expected[k] != v for k, v in versions.items()):
        raise RuntimeError("Registry versions do not match this run")
    models = {k: load(v) for k, v in versions.items()}
    features = pd.read_csv(dataset_dir / "old.csv", index_col="user_id").drop(columns="target")
    schema = {k: pd.api.types.is_numeric_dtype(features[k]) for k in features}
    return create_app(models, versions, schema, directory)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--share", type=float, help="Change B share for new users")
    args = parser.parse_args()
    settings = read(HOME / "latest.json")
    live = HOME / "interactive" / settings["key"]
    if args.share is not None:
        set_share(live / "traffic.json", args.share)
    else:
        registry_app(live, settings["versions"], HOME / "runs" / settings["key"]).run(
            host="127.0.0.1", port=int(os.getenv("PORT", "5055")), threaded=False
        )
