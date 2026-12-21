"""Export only aggregate metrics and model parameters. Never export request features."""

from .config import EXPERIMENT, HOME, ROOT, read, save


def number(x):
    return "н/д" if x is None else f"{x:.4f}".replace(".", ",")


def markdown(r):
    ab, dr, sel = r["ab"], r["drift"], r["selection"]
    model = r["cv"][0]["Model"]
    a, b = r["versions"]["A"], r["versions"]["B"]
    lines = [
        "# Проверка новой версии кредитной модели",
        "",
        f"Запуск Airflow `{r['dag']['run_id']}`. Набор credit-g, OpenML 31. "
        f"Возраст в новой и тестовой выборках увеличил на {r['dataset']['shift']} лет.",
        "",
        "## От мониторинга до Staging",
        "",
    ]
    if "control" in r:
        control = r["control"]["drift"]
        lines.append(
            f"В контрольном запуске KS составил {number(control['ks'])}. Airflow пропустил обучение."
        )
    lines += [
        f"В основном опыте KS составил {number(dr['ks'])} при пороге {number(dr['limit'])}. "
        "Сравнивал возраст в 600 обучающих и 200 новых записях.",
        "",
        "В обучение добавил 150 размеченных записей. Ещё 50 оставил для проверки кандидата. "
        "PyCaret выбрал модель по среднему F1 на пяти разбиениях.",
        "",
        "| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in r["cv"]:
        values = [number(item[k]) for k in ("Accuracy", "Prec.", "Recall", "F1", "AUC")]
        lines.append("| " + " | ".join([item["Model"], *values]) + " |")
    lines += [
        "",
        f"{model} получил F1 {number(sel['valid_f1'])} на 50 отложенных записях "
        f"при пороге {number(sel['min_f1'])}. Зарегистрировал модель v{b} в Staging.",
        "",
        "## Сравнение версий через Flask",
        "",
        f"Для B задал {r['b_share']:.0%} трафика. Каждую из {r['requests']} заявок обработала "
        "одна из двух моделей. Эти заявки я не использовал для обучения и выбора кандидата. "
        "Класс good считается положительным. Порог вероятности равен 0,5.",
    ]
    if "reason" in ab:
        return "\n".join(
            lines + ["", "Одна группа пуста. Сравнение невозможно, Production не меняется.", ""]
        )
    lines += ["", f"| Метрика | A, v{a} | B, v{b} |", "|---|---:|---:|"]
    for key, label in (
        ("n", "Заявки"),
        ("positive_rate", "Доля good по разметке"),
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("roc_auc", "ROC-AUC"),
        ("approval_proxy", "Доля прогнозов good"),
        ("utility_per_case", "Условные единицы на заявку"),
    ):
        values = [str(ab[k][key]) if key == "n" else number(ab[k][key]) for k in "AB"]
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines += [
        "",
        "### Матрицы ошибок",
        "",
        "| Версия | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in "AB":
        (tn, fp), (fn, tp) = ab[k]["confusion"]
        lines.append(f"| {k} | {tn} | {fp} | {fn} | {tp} |")
    lines += [
        "",
        "### Решение",
        "",
        f"Разница Accuracy (B минус A) составила {number(100 * ab['delta_accuracy'])} п. п. "
        f"По двустороннему критерию хи-квадрат для числа верных и ошибочных прогнозов "
        f"p = {number(ab['p_accuracy'])}. Порог значимости 0,05.",
        "",
        "Для примера оценил верный прогноз good в +1, ошибочный good в -5, остальные в 0. "
        f"Для разницы средних по тесту Уэлча p = {number(ab['welch_p_utility'])}. "
        "Доля прогнозов good показывает, как часто модель дала бы положительный ответ. "
        "В наборе нет данных о фактических выдачах, доходе и действиях пользователей.",
        "",
    ]
    if ab["promote"]:
        lines.append(
            f"Все условия выполнены. Версия v{b} переведена в Production, v{a} архивирована."
        )
    else:
        reasons = {
            "sample": "В одной из групп недостаточно заявок.",
            "both_classes": "В одной из групп нет примеров обоих классов.",
            "accuracy_up": "Доля верных прогнозов не выросла.",
            "accuracy_significant": "Разница в доле верных прогнозов статистически не подтверждена.",
            "recall_safe": "У кандидата ниже полнота.",
            "f1_safe": "У кандидата ниже F1.",
            "utility_safe": "У кандидата ниже средняя условная выгода.",
        }
        lines.append(f"Оставил v{a} в Production, v{b} в Staging.")
        lines.extend(reasons[k] for k, passed in ab["checks"].items() if not passed)
        lines.append(
            "Для следующей проверки нужны новые независимые заявки. Повторный запуск на тех же данных размер выборки не увеличит."
        )
    return "\n".join(lines) + "\n"


def export():
    from .registry import connect

    main = read(HOME / "drift.json")
    latest = read(HOME / "latest.json")
    if main["run_id"] != latest["run_id"] or main["tasks"]["decide"] != "success":
        raise RuntimeError("The latest drift run did not reach a decision")
    r = read(HOME / "runs" / latest["key"] / "report.json")
    r["dag"] = main
    if (HOME / "control.json").is_file():
        r["control"] = read(HOME / "control.json")
    client = connect()
    exp = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs([exp.experiment_id], filter_string=f"tags.batch = '{r['batch']}'")
    experiments = {
        run.info.run_name: {"params": run.data.params, "metrics": run.data.metrics}
        for run in runs
        if "F1" in run.data.metrics
    }
    assert len(experiments) == len(r["cv"]) and all(x["params"] for x in experiments.values())
    for item in r["cv"]:
        assert abs(item["F1"] - experiments[item["Model"]]["metrics"]["F1"]) < 1e-5
    folder = ROOT / "reports"
    save(folder / "experiments.json", experiments)
    save(folder / "report.json", r)
    (folder / "report.md").write_text(markdown(r))
    print("Exported", len(experiments), "PyCaret runs and A/B results to reports/")


if __name__ == "__main__":
    export()
