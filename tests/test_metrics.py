"""Метрики качества: известные TP/FP/FN, крайние случаи, сопоставление меток, независимость от скоринга."""
import io
from pathlib import Path
import pandas as pd
import pytest
from core import metrics_eval as me
from core.io import load_csv
from core.scoring import score_all
from core.synthetic import make_labeled_dataset

tx, accounts = score_all(load_csv("data/transactions.csv"))


def small(**extra):
    n = 6
    return pd.DataFrame({"transaction_id": [f"T{i}" for i in range(n)], "timestamp": pd.date_range("2027-01-01 10:00", periods=n, freq="h"),
                         "sender_account": [f"A{i}" for i in range(n)], "receiver_account": "B", "amount": 1000, "channel": "web", "city": "Актобе",
                         "risk_score": [90, 75, 70, 69, 10, 0], "rules": ["CHAIN, LOOP", "CHAIN", "SERIES", "SERIES", "GEO_JUMP", ""], "reasons": "причина", **extra})


LABELS = pd.DataFrame({"transaction_id": [f"T{i}" for i in range(6)], "label": [1, 1, 0, 1, 0, 0]})      # TP: 0, 1; FP: 2; FN: 3; TN: 4, 5


def test_known_confusion():
    a = me.align_labels(small(), LABELS)
    m = me.compute_overall_metrics(a.y_true, a.df.risk_score)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 2) and m["precision"] == m["recall"] == m["f1"] == pytest.approx(2 / 3)
    assert me.compute_overall_metrics(a.y_true, a.df.risk_score, 60)["fn"] == 0
    fp, fn = me.extract_error_samples(a.df, a.y_true)
    assert list(fp.transaction_id) == ["T2"] and list(fn.transaction_id) == ["T3"]
    assert "баллов мало: 69 при пороге 70" in fn.hypothesis[0] and fp.hypothesis[0] and list(fp.columns) == me.SAMPLE
    assert len(me.threshold_curve(a.y_true, a.df.risk_score)) == 20


def test_edges_without_division_by_zero():
    zero = me.compute_overall_metrics([0, 0], [90, 10])
    assert (zero["fp"], zero["tn"]) == (1, 1) and zero["precision"] == 0 and zero["recall"] is None and zero["f1"] == 0
    ones = me.compute_overall_metrics([1, 1], [90, 10])
    assert ones["precision"] == 1 and ones["recall"] == 0.5
    silent = me.compute_overall_metrics([0, 0], [0, 0])
    assert silent["precision"] is None and silent["recall"] is None and silent["f1"] is None
    assert me.compute_overall_metrics([], [])["tn"] == 0
    with pytest.raises(ValueError):
        me.compute_overall_metrics([1], [1, 2])


def test_rules():
    a = me.align_labels(small(), LABELS)
    r = me.compute_rule_metrics(a.df, a.y_true).set_index("rule")
    assert tuple(r.loc["CHAIN", ["fired", "tp", "fp", "fn", "alone"]]) == (2, 2, 0, 1, 1)
    assert r.precision["SERIES"] == 0.5 and r.alone["LOOP"] == 0 and r.fired["STRUCT"] == 0 and pd.isna(r.precision["STRUCT"])
    own = me.compute_rule_metrics(small(mine=[1, 0, 0, 0, 0, 0]), a.y_true, ["mine"])
    assert own.tp[0] == 1 and own.precision[0] == 1


def test_align_problems():
    messy = pd.DataFrame({"transaction_id": ["T0", "T0", "T1", "T1", "T2", "T3", "НЕТ"], "is_fraud": ["true", "1", "1", "0", "возможно", "Нет", "1"]})
    a = me.align_labels(small(), messy)
    assert dict(zip(a.df.transaction_id, a.y_true)) == {"T0": 1, "T3": 0}
    text = " ".join(a.warnings)
    for part in ("непонятным значением: 1", "противоречивыми метками: 1", "Повторов в разметке: 1", "нет в данных: 1", "без метки: 4"):
        assert part in text
    with pytest.raises(ValueError, match="Ни один"):
        me.align_labels(small(), LABELS.assign(transaction_id="другой"))
    with pytest.raises(ValueError, match="Разметки нет"):
        me.align_labels(small())
    assert list(me.align_labels(small(label=LABELS.label)).y_true) == list(LABELS.label)


def test_read_labels():
    assert me.read_labels("data/transactions.csv", required=False) is None
    with pytest.raises(ValueError):
        me.read_labels("data/transactions.csv")
    found = me.read_labels(io.BytesIO(b"transaction_id;Ground_Truth\nT1;1"))
    assert list(found.columns) == ["transaction_id", "label"]


def test_labels_do_not_change_scores():
    before = Path("results.csv").read_bytes()
    data = pd.read_csv("data/transactions.csv").assign(is_fraud=1)
    scored, _ = score_all(load_csv(io.BytesIO(data.to_csv(index=False).encode())))
    assert "is_fraud" not in scored and scored.risk_score.tolist() == tx.risk_score.tolist()
    me.evaluate_synthetic([1], 50)
    assert Path("results.csv").read_bytes() == before
    assert me.score_distribution(tx) == {"low": 901, "mid": 0, "high": 99}


def test_synthetic_set_is_independent_and_hard():
    data = make_labeled_dataset(1)
    assert data.equals(make_labeled_dataset(1)) and not data.equals(make_labeled_dataset(4))
    assert data.transaction_id.is_unique and not set(data.sender_account) & set(tx.sender_account)
    result = me.evaluate_synthetic(range(1, 6))
    assert (result.fp > 0).all() and (result.fn > 0).all()                    # набор не подогнан под правила: есть и ошибки, и пропуски
    assert result.precision.mean() > 0.7 and result.recall.mean() > 0.7
    scored, _ = score_all(data.drop(columns=["label", "scenario"]))
    a = me.align_labels(scored, data)
    _, missed = me.extract_error_samples(a.df, a.y_true, limit=None)
    assert missed.hypothesis.str.contains("правило ждёт не больше 60").any() and missed.hypothesis.str.contains("мелкие цепочки").any()
    kinds = me.scenario_metrics(a.df, a.y_true, a.df.transaction_id.map(data.set_index("transaction_id").scenario)).set_index("scenario")
    assert kinds.share["цепочка посредников"] == 1 and kinds.share["зарплата"] == 0
