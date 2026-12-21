"""Show aggregate evidence from the local run, without publishing any applicant rows."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing

from .config import HOME, NAME, ROOT, read

latest = read(HOME / "latest.json")
run = HOME / "runs" / latest["key"]
report = read(run / "report.json")


def registry():
    from .registry import connect

    client = connect()
    print("MLflow Model Registry")
    for arm in "AB":
        version = client.get_model_version(NAME, report["versions"][arm])
        info = client.get_run(version.run_id)
        print(
            f"{arm}   {NAME} v{version.version}   {version.current_stage:12}  "
            f"F1 valid {info.data.metrics['valid_f1']:.4f}"
        )
    print()
    print(f"{'PyCaret / 5 folds':34}   F1       AUC      Params")
    from .config import EXPERIMENT

    exp = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs([exp.experiment_id], filter_string=f"tags.batch = '{latest['key']}'")
    models = sorted(
        [info for info in runs if "F1" in info.data.metrics],
        key=lambda info: info.data.metrics["F1"],
        reverse=True,
    )
    for info in models:
        m = info.data.metrics
        print(f"{info.info.run_name:34}   {m['F1']:.4f}   {m['AUC']:.4f}   {len(info.data.params)}")
    assert len(models) == 4 and (ROOT / "models" / latest["key"] / "best_model.pkl").is_file()


def requests():
    with closing(sqlite3.connect(ROOT / "logs" / latest["key"] / "requests.sqlite")) as db:
        rows = db.execute(
            "SELECT arm,version,user_id,features,probability,prediction FROM requests"
        ).fetchall()
    ids = set()
    pool = set()

    for part in ["old", "update", "valid", "test"]:
        with (run / f"{part}.csv").open() as f:
            members = {row["user_id"] for row in csv.DictReader(f)}
        assert members.isdisjoint(pool)
        pool.update(members)
        if part == "test":
            test_ids = members
    assert len(pool) == 1000
    for arm, version, uid, features, p, pred in rows:
        parsed = json.loads(features)
        assert uid not in ids and uid in test_ids
        assert int(version) == int(report["versions"][arm])
        assert (
            len(parsed) == 19
            and not {"target", "sex", "personal_status", "user_id"} & parsed.keys()
        )
        assert 0 <= p <= 1 and int(p >= 0.5) == pred
        ids.add(uid)
    assert len(ids) == len(test_ids) == 200
    print("POST /predict     user_id, 19 features")
    print("SQLite            version, arm, probability, prediction")
    print(f"Requests          {len(rows)}     unique IDs {len(ids)}")
    print(f"Target B share    {report['b_share']:.0%}")
    for arm in "AB":
        matches = [row for row in rows if row[0] == arm]
        print(
            f"{arm}   v{report['versions'][arm]}            {len(matches):>3}     {len(matches) / len(rows):.1%}"
        )
    print("Train / validation / A-B overlap: 0")


def results():
    ab = report["ab"]
    if "reason" in ab:
        print(ab["reason"], "No promotion")
        return
    print("Metric                 A          B")
    for label in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "approval_proxy",
        "utility_per_case",
    ]:

        def display(val):
            return "n/a" if val is None else f"{val:.4f}"

        print(f"{label:19}{display(ab['A'][label]):>10} {display(ab['B'][label]):>10}")
    for arm in "AB":
        print(arm, "  [[TN, FP], [FN, TP]]    ", ab[arm]["confusion"])


def decision():
    ab = report["ab"]
    print("B - A, accuracy       ", ab.get("delta_accuracy"))
    print("Chi-square p          ", ab.get("p_accuracy"))
    print("Welch p, utility      ", ab.get("welch_p_utility"))
    for name, value in ab.get("checks", {}).items():
        print(f"{name:25} {'PASS' if value else 'FAIL'}")
    print("Promote B             ", ab["promote"])
    print("MLflow                ", report["stages"])


if __name__ == "__main__":
    commands = {
        "registry": registry,
        "requests": requests,
        "results": results,
        "decision": decision,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=[*commands, "all"], default="all", nargs="?")
    part = parser.parse_args().part
    for name, func in commands.items():
        if part in ("all", name):
            func()
            print()
