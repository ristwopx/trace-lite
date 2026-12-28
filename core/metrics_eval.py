"""Метрики качества (бонус): сравнивает тревоги с разметкой, если она есть, и честно показывает ошибки.

Разметка нужна только для проверки: в расчёт риска она не попадает, results.csv от неё и от ползунка порога не зависит.
"""
from __future__ import annotations

from datetime import timedelta
from statistics import median
from typing import Any, NamedTuple, Sequence

import pandas as pd

from .ai_assistant import HINTS
from .config import BIG, CHAIN_GAP_MIN, HIGH, MID, MIN_RATIO
from .explain import money, plural, times
from .io import read_table
from .rules import index
from .scoring import score_all

LABELS = ["is_fraud", "label", "ground_truth", "fraud"]
TRUE = {"1", "1.0", "true", "yes", "да", "истина"}
FALSE = {"0", "0.0", "false", "no", "нет", "ложь"}
RULE_NAMES = {"CHAIN": "Транзит", "LOOP": "Кольцо (свой)", "SPLIT": "Расщепление и сбор (свой)", "CARD_TWO_CITIES": "Карта в двух городах (свой)",
              "STRUCT": "Дробление", "FANIN_DRAIN": "Сбор и вывод", "SERIES": "Серия переводов", "OUTLIER": "Крупная сумма",
              "NEW_ACC": "Новый счёт", "GEO_JUMP": "Смена города"}
SAMPLE = ["transaction_id", "timestamp", "sender_account", "receiver_account", "amount", "channel", "city", "risk_score", "reasons", "hypothesis"]


class Aligned(NamedTuple):
    df: pd.DataFrame                  # операции, для которых есть метка
    y_true: pd.Series                 # 0/1, тот же индекс
    warnings: list[str]


# ---------- разметка ----------

def label_column(df: pd.DataFrame) -> str | None:
    names = {str(c).strip().lower(): c for c in df.columns}
    return next((names[n] for n in LABELS if n in names), None)


def read_labels(source: Any, required: bool = True) -> pd.DataFrame | None:
    """Разметка из отдельного файла или из основного CSV. required=False: вместо ошибки None, если меток нет."""
    df = read_table(source)
    column = label_column(df)
    if column is None or "transaction_id" not in df:
        if required:
            raise ValueError("В файле разметки нужны колонки transaction_id и label (или is_fraud, ground_truth).")
        return None
    extra = ["scenario"] if "scenario" in df else []
    return df[["transaction_id", column, *extra]].rename(columns={column: "label"})


def align_labels(df_scored: pd.DataFrame, labels_df: pd.DataFrame | None = None) -> Aligned:
    """Сопоставляет метки по transaction_id. Операции без метки в метрики не входят, а не считаются обычными."""
    source = df_scored if labels_df is None else labels_df
    column = label_column(source)
    if column is None or "transaction_id" not in source:
        raise ValueError("Разметки нет: нужны колонки transaction_id и label.")
    text = source[column].astype(str).str.strip().str.lower()
    table = pd.DataFrame({"id": source["transaction_id"].astype(str).str.strip(), "y": text.map({**dict.fromkeys(TRUE, 1), **dict.fromkeys(FALSE, 0)})})
    warnings = []
    if bad := int(table.y.isna().sum()):
        warnings.append(f"Меток с непонятным значением: {bad}. Они пропущены, подходят 0/1, true/false, да/нет.")
    table = table.dropna()
    votes = table.groupby("id").y.nunique()
    if len(conflict := set(votes[votes > 1].index)):
        warnings.append(f"Операций с противоречивыми метками: {len(conflict)}. Они исключены.")
    if repeats := int(table[~table.id.isin(conflict)].id.duplicated().sum()):
        warnings.append(f"Повторов в разметке: {repeats}. Каждая операция учтена один раз.")
    y = table[~table.id.isin(conflict)].drop_duplicates("id").set_index("id").y
    ids = df_scored["transaction_id"].astype(str)
    if alien := int((~y.index.isin(ids)).sum()):
        warnings.append(f"Меток для операций, которых нет в данных: {alien}.")
    known = ids.isin(y.index)
    if not known.any():
        raise ValueError("Ни один transaction_id из разметки не найден в загруженных операциях.")
    if len(df_scored) > known.sum():
        warnings.append(f"Операций без метки: {len(df_scored) - int(known.sum())}. В метрики они не входят.")
    df = df_scored[known.to_numpy()]
    return Aligned(df, df["transaction_id"].astype(str).map(y).astype(int), warnings)


# ---------- метрики ----------

def _share(part: int, whole: int) -> float | None:
    """None, а не 0, когда делить не на что: «не определено» и «всё плохо» это разные вещи."""
    return part / whole if whole else None


def compute_overall_metrics(y_true: Sequence[int], risk_scores: Sequence[float], threshold: float = HIGH) -> dict[str, Any]:
    """Точность, полнота, F1 и матрица ошибок. Тревога: скор не ниже порога."""
    y = pd.Series(list(y_true), dtype=int)
    alert = pd.Series(list(risk_scores), dtype=float) >= threshold
    if len(y) != len(alert):
        raise ValueError("Число меток и оценок не совпадает.")
    tp, fp = int((alert & (y == 1)).sum()), int((alert & (y == 0)).sum())
    fn, tn = int((~alert & (y == 1)).sum()), int((~alert & (y == 0)).sum())
    return {"threshold": threshold, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": _share(tp, tp + fp),
            "recall": _share(tp, tp + fn), "f1": _share(2 * tp, 2 * tp + fp + fn)}


def threshold_curve(y_true: Sequence[int], risk_scores: Sequence[float], step: int = 5) -> pd.DataFrame:
    rows = [compute_overall_metrics(y_true, risk_scores, t) for t in range(step, 101, step)]
    return pd.DataFrame(rows)[["threshold", "precision", "recall", "f1"]].astype(float)


def compute_rule_metrics(df_scored: pd.DataFrame, y_true: pd.Series, rule_columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Каждое правило отдельно. alone: верные срабатывания, где не помогло ни одно другое правило.

    rule_columns: названия правил. Ищем их в колонке rules или как готовые колонки 0/1.
    """
    rules = list(RULE_NAMES) if rule_columns is None else list(rule_columns)
    fired_by_tx = df_scored["rules"].fillna("").str.split(", ").map(set) if "rules" in df_scored else None
    fired = pd.DataFrame({r: df_scored[r].astype(bool) if r in df_scored else fired_by_tx.map(lambda s, r=r: r in s)
                          for r in rules}, index=df_scored.index)
    real, many = (y_true == 1).to_numpy(), fired.sum(axis=1)
    rows = []
    for r in rules:
        tp, fp = int((fired[r] & real).sum()), int((fired[r] & ~real).sum())
        rows.append({"rule": r, "fired": tp + fp, "tp": tp, "fp": fp, "fn": int(real.sum()) - tp, "precision": _share(tp, tp + fp),
                     "recall": _share(tp, int(real.sum())), "alone": int((fired[r] & real & (many == 1)).sum())})
    return pd.DataFrame(rows).sort_values(["tp", "fired", "rule"], ascending=[False, False, True]).reset_index(drop=True)


def scenario_metrics(df_scored: pd.DataFrame, y_true: pd.Series, scenarios: pd.Series, threshold: float = HIGH) -> pd.DataFrame:
    """Сколько операций каждого вида попало в тревоги. Нужна колонка scenario в разметке."""
    table = pd.DataFrame({"scenario": scenarios.to_numpy(), "label": y_true.to_numpy(), "alert": (df_scored.risk_score >= threshold).to_numpy()})
    table = table.groupby(["label", "scenario"]).alert.agg(["size", "sum"]).reset_index().rename(columns={"size": "total", "sum": "alerts"})
    return table.assign(share=table.alerts / table.total).sort_values(["label", "share", "scenario"], ascending=[False, True, True]).reset_index(drop=True)


# ---------- разбор ошибок ----------

def _why_false_alarm(r: dict[str, Any]) -> str:
    causes = [HINTS[x][0] for x in r["rules"].split(", ") if x in HINTS]
    return " ".join(causes[:2]) or "Порог ниже обычного: в тревоги попали операции со слабыми признаками."


def _why_missed(r: dict[str, Any], out: dict[str, list[dict]], inc: dict[str, list[dict]], threshold: float) -> str:
    rules = [x for x in r["rules"].split(", ") if x]
    if "PAYOUT" in rules:
        return "Принято за массовые выплаты: система снизила риск на 30 баллов."
    if r["risk_score"] > 0:
        names = ", ".join(RULE_NAMES.get(x, x).lower() for x in rules)
        return f"Признак есть ({names}), но баллов мало: {r['risk_score']} при пороге {threshold:g}."
    day = timedelta(hours=24)
    after = [(f, r) for f in out.get(r["receiver_account"], []) if timedelta(0) < f["timestamp"] - r["timestamp"] <= day]
    before = [(r, e) for e in inc.get(r["sender_account"], []) if timedelta(0) < r["timestamp"] - e["timestamp"] <= day]
    links = [(f, e, f["amount"] / e["amount"], (f["timestamp"] - e["timestamp"]).total_seconds() / 60) for f, e in after + before]
    near = [x for x in links if 0.5 <= x[2] <= 1]
    if near:
        f, e, share, minutes = min(near, key=lambda x: (abs(1 - x[2]) > 0.1, x[3]))
        if min(f["amount"], e["amount"]) < BIG:
            return f"Похоже на транзит, но сумма меньше {money(BIG)}: мелкие цепочки правило не проверяет."
        if minutes > CHAIN_GAP_MIN:
            return f"Похоже на транзит, но между переводами {minutes:.0f} мин, а правило ждёт не больше {CHAIN_GAP_MIN}."
        if share < MIN_RATIO:
            return f"Переслали {share:.0%} суммы, а правило ищет от {MIN_RATIO:.0%}."
    same = [x for x in out.get(r["sender_account"], []) if x["receiver_account"] == r["receiver_account"] and abs(x["timestamp"] - r["timestamp"]) <= day
            and abs(x["amount"] - r["amount"]) <= 0.05 * r["amount"]]
    if len(same) >= 3:
        return f"{plural(len(same), 'похожий перевод', 'похожих перевода', 'похожих переводов')} одному счёту за сутки, но не у известного порога: дробление ищем под 50 000 и 100 000 ₸."
    others = [x["amount"] for x in out.get(r["sender_account"], []) if x["transaction_id"] != r["transaction_id"]]
    if others and r["amount"] >= 5 * median(others):
        return f"Сумма {times(r['amount'] / median(others))} выше обычной для счёта, но не входит в 2% самых крупных в файле."
    return "Ни одно правило не увидело отличий от обычной операции."


def extract_error_samples(df_scored: pd.DataFrame, y_true: pd.Series, threshold: float = HIGH, limit: int | None = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(ложные тревоги, пропуски) с причинами оценки и гипотезой, почему система ошиблась."""
    out, inc = index(df_scored.sort_values(["timestamp", "transaction_id"]).to_dict("records"))
    alert, real = df_scored.risk_score >= threshold, y_true == 1

    def sample(rows: pd.DataFrame, why: Any) -> pd.DataFrame:
        rows = rows.sort_values(["risk_score", "amount", "transaction_id"], ascending=[False, False, True])
        rows = rows if limit is None else rows.head(limit)
        return rows.assign(hypothesis=[why(r) for r in rows.to_dict("records")]).reindex(columns=SAMPLE).reset_index(drop=True)
    return (sample(df_scored[alert & ~real], _why_false_alarm),
            sample(df_scored[~alert & real], lambda r: _why_missed(r, out, inc, threshold)))


def score_distribution(df_scored: pd.DataFrame) -> dict[str, int]:
    """Доступно без разметки."""
    s = df_scored.risk_score
    return {"low": int((s < MID).sum()), "mid": int(((s >= MID) & (s < HIGH)).sum()), "high": int((s >= HIGH).sum())}


def evaluate_synthetic(seeds: Sequence[int], threshold: float = HIGH) -> pd.DataFrame:
    """Метрики на нескольких выдуманных наборах: одно число могло бы быть удачей."""
    from .synthetic import make_labeled_dataset
    rows = []
    for seed in seeds:
        data = make_labeled_dataset(seed)
        tx, _ = score_all(data.drop(columns=["label", "scenario"]))
        a = align_labels(tx, data)
        rows.append({"seed": seed, **compute_overall_metrics(a.y_true, a.df.risk_score, threshold)})
    return pd.DataFrame(rows)
