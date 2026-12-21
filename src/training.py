import joblib
import mlflow
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, roc_auc_score

from .config import EXPERIMENT, KEY, MODELS, NAME, RUN, SEED, VALID_F1, read, save
from .data import batch
from .registry import active, connect, register

ALGORITHMS = ["lr", "rf", "et", "lightgbm"]


def xy(df):
    return df.drop(columns="target"), df.target


def validation(model):
    X, y = xy(batch("valid"))
    p = model.predict_proba(X)[:, 1]
    return {"valid_f1": float(f1_score(y, p >= 0.5)), "valid_auc": float(roc_auc_score(y, p))}


def bootstrap():
    client = connect()
    prod = active(client, "Production")
    if prod is None:
        X, y = xy(batch("old"))
        params = dict(
            iterations=200,
            depth=4,
            learning_rate=0.05,
            random_seed=SEED,
            verbose=False,
            thread_count=2,
            allow_writing_files=False,
        )
        model = CatBoostClassifier(**params)
        model.fit(X, y, cat_features=X.select_dtypes("object").columns.tolist())
        prod = register(client, model, "Production", "CatBoost HW4", params, validation(model))
    save(RUN / "baseline.json", {"version": prod.version, "run_id": prod.run_id})
    print(f"Production: {NAME} v{prod.version}")


def train():
    from pycaret.classification import ClassificationExperiment

    if not read(RUN / "drift.json")["retrain"]:
        raise RuntimeError("Training requires drift")
    connect()
    MODELS.mkdir(parents=True, exist_ok=True)
    data = pd.concat([batch("old"), batch("update")], ignore_index=True)
    experiment = ClassificationExperiment()
    try:
        experiment.setup(
            data=data,
            test_data=batch("valid").reset_index(drop=True),
            index=False,
            target="target",
            fold=5,
            fold_shuffle=True,
            session_id=SEED,
            n_jobs=1,
            log_experiment=True,
            experiment_name=EXPERIMENT,
            experiment_custom_tags={"batch": KEY},
            html=False,
            verbose=False,
            log_plots=False,
            memory=False,
            system_log=False,
        )
        best = experiment.compare_models(
            include=ALGORITHMS,
            sort="F1",
            fold=5,
            round=6,
            errors="raise",
            experiment_custom_tags={"batch": KEY},
            verbose=False,
        )
        scores = experiment.pull().loc[:, ["Model", "Accuracy", "AUC", "Recall", "Prec.", "F1"]]
        if set(scores.index) != set(ALGORITHMS):
            raise RuntimeError("Incomplete cross-validation")
        scores.to_csv(RUN / "cv.csv", index_label="algorithm")
        experiment.save_model(best, str(MODELS / "best_model"), verbose=False)
        print(scores.to_string())
    finally:
        while mlflow.active_run():
            mlflow.end_run()
    model = joblib.load(MODELS / "best_model.pkl")
    metrics = validation(model)
    result = dict(
        algorithm=scores.index[0],
        cv_f1=float(scores.F1.iloc[0]),
        **metrics,
        min_f1=VALID_F1,
        passed=metrics["valid_f1"] >= VALID_F1,
    )
    save(RUN / "selection.json", result)
    print(result)


def stage():
    result = read(RUN / "selection.json")
    if not result["passed"]:
        raise RuntimeError("Candidate failed validation")
    client = connect()
    prod = active(client, "Production")
    if prod.version != read(RUN / "baseline.json")["version"]:
        raise RuntimeError("Production version changed")
    model = joblib.load(MODELS / "best_model.pkl")
    metrics = {k: result[k] for k in ("valid_f1", "valid_auc", "cv_f1")}
    params = {
        "algorithm": result["algorithm"],
        "folds": 5,
        "baseline": prod.version,
        "min_f1": VALID_F1,
        **model.steps[-1][1].get_params(),
    }
    candidate = register(
        client, model, "Staging", "Selected pipeline", params, metrics, RUN / "cv.csv"
    )
    save(
        RUN / "versions.json",
        {"A": prod.version, "B": candidate.version, "candidate_run": candidate.run_id},
    )
    print(f"Production v{prod.version}, Staging v{candidate.version}")
