"""One observation per user. Join actual labels only after both arms have scored."""

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import HOME, KEY, LOGS, MIN_N, NAME, RUN, RUN_ID, read, save
from .data import batch


def metrics(group):
    y, pred = group.target, group.prediction
    return dict(
        n=len(group),
        accuracy=float(accuracy_score(y, pred)),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y, group.probability)) if y.nunique() == 2 else None,
        confusion=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        positive_rate=float(y.mean()),
        approval_proxy=float(pred.mean()),
        utility_per_case=float(group.utility.mean()),
    )


def policy(a, b, p, min_n=MIN_N):
    checks = {
        "sample": min(a["n"], b["n"]) >= min_n,
        "both_classes": all(x["roc_auc"] is not None for x in (a, b)),
        "accuracy_up": b["accuracy"] > a["accuracy"],
        "accuracy_significant": p is not None and p < 0.05,
        "recall_safe": b["recall"] >= a["recall"],
        "f1_safe": b["f1"] >= a["f1"],
        "utility_safe": b["utility_per_case"] >= a["utility_per_case"],
    }
    return {"checks": checks, "promote": all(checks.values())}


def compare(df):
    # Simulated utility, not observed revenue: +1 for TP, -5 for FP, 0 otherwise.
    df = df.assign(utility=np.where(df.prediction == 1, np.where(df.target == 1, 1, -5), 0))
    groups = {k: df[df.arm == k] for k in ("A", "B")}
    if any(len(g) == 0 for g in groups.values()):
        return {"promote": False, "reason": "empty_arm", "counts": df.arm.value_counts().to_dict()}
    a, b = (metrics(g) for g in groups.values())
    counts = []
    for g in groups.values():
        hits = int((g.target == g.prediction).sum())
        counts.append([hits, len(g) - hits])
    p = chi2 = welch = None
    if np.min(np.sum(counts, axis=0)) > 0:
        stat, value, _, expected = chi2_contingency(counts, correction=False)
        if expected.min() >= 5:
            chi2, p = float(stat), float(value)
    if min(a["n"], b["n"]) >= 2 and any(g.utility.nunique() > 1 for g in groups.values()):
        welch = float(ttest_ind(groups["B"].utility, groups["A"].utility, equal_var=False).pvalue)
    return dict(
        A=a,
        B=b,
        delta_accuracy=b["accuracy"] - a["accuracy"],
        chi2_accuracy=chi2,
        p_accuracy=p,
        welch_p_utility=welch,
        min_arm_size=MIN_N,
        **policy(a, b, p),
    )


def observations(versions):
    with closing(sqlite3.connect(LOGS / "requests.sqlite")) as db:
        events = pd.read_sql_query("SELECT * FROM requests ORDER BY id", db)
    test = batch("test")
    events["user_id"] = events.user_id.astype(int)
    if events.user_id.duplicated().any() or set(events.user_id) != set(test.index):
        raise ValueError("Missing or repeated users")
    if (
        not events.arm.isin(["A", "B"]).all()
        or not (events.version == events.arm.map(versions).astype(str)).all()
    ):
        raise ValueError("Unexpected arm/version")
    if events.b_share.nunique() != 1:
        raise ValueError("Use a constant share for the evaluation period")
    return events.join(test.target, on="user_id", validate="one_to_one")


def apply_decision(client, candidate, result):
    from .registry import move

    if result["promote"]:
        move(client, candidate, "Production")


def decide():
    import mlflow

    from .registry import active, connect

    versions = read(RUN / "versions.json")
    df = observations(versions)
    result = compare(df)
    client = connect()
    prod, staged = active(client, "Production"), active(client, "Staging")
    if not prod or not staged or (prod.version, staged.version) != (versions["A"], versions["B"]):
        raise RuntimeError("Experiment is stale")
    summary = dict(
        batch=KEY,
        dataset=read(RUN / "dataset.json"),
        drift=read(RUN / "drift.json"),
        selection=read(RUN / "selection.json"),
        versions=versions,
        b_share=float(df.b_share.iloc[0]),
        requests=len(df),
        cv=pd.read_csv(RUN / "cv.csv").to_dict("records"),
        ab=result,
    )
    with mlflow.start_run(run_name="A/B", tags={"batch": KEY}):
        mlflow.log_params(versions)
        mlflow.log_param("b_share", summary["b_share"])
        for arm in ("A", "B"):
            for name, val in result.get(arm, {}).items():
                if isinstance(val, (int, float)):
                    mlflow.log_metric(f"{arm}_{name}", val)
        for key in ("p_accuracy", "welch_p_utility", "delta_accuracy"):
            if result.get(key) is not None:
                mlflow.log_metric(key, result[key])
        apply_decision(client, staged.version, result)
        summary["stages"] = {
            k: client.get_model_version(NAME, versions[k]).current_stage for k in ("A", "B")
        }
        save(RUN / "report.json", summary)
        mlflow.log_artifact(str(RUN / "report.json"))
    save(HOME / "latest.json", dict(key=KEY, run_id=RUN_ID, versions=versions))
    print("A/B", result["promote"], "p_accuracy", result.get("p_accuracy"))
    print(summary["stages"])
