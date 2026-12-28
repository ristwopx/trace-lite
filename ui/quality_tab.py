"""Вкладка «Качество»: метрики по разметке, вклад правил и разбор ошибок."""
from html import escape
import streamlit as st
from core.config import HIGH
from core.explain import money, plural
from core.metrics_eval import (RULE_NAMES, align_labels, compute_overall_metrics, compute_rule_metrics, evaluate_synthetic,
                               extract_error_samples, read_labels, scenario_metrics, score_distribution, threshold_curve)
from core.scoring import score_all
from core.synthetic import make_labeled_dataset
from ui.accounts_tab import COLOR, CSS
from ui.csv_export import to_csv

SEEDS = 20
percent = lambda v: "—" if v is None or v != v else f"{v:.0%}"


@st.cache_data(show_spinner="Создаю набор и считаю риск")
def synthetic(seed):
    data = make_labeled_dataset(seed)
    tx, _ = score_all(data.drop(columns=["label", "scenario"]))
    return tx, data


@st.cache_data(show_spinner=f"Проверяю {SEEDS} наборов")
def many_sets(threshold):
    return evaluate_synthetic(range(1, SEEDS + 1), threshold)


def use_synthetic(on):
    st.session_state.quality_synthetic = on


def matrix(m):
    cell = lambda n, title, note, color: (f"<td style='border-left:6px solid {color}'><b style='font-size:1.6em'>{n}</b><br>{title}"
                                          f"<br><small>{note}</small></td>")
    return (f"{CSS}<table class='acc'><tr><th></th><th>Система подняла тревогу</th><th>Тревоги нет</th></tr>"
            f"<tr><td>На самом деле<br>подозрительная</td>{cell(m['tp'], 'Найдено верно', 'TP', '#2e8b57')}{cell(m['fn'], 'Пропущено', 'FN', COLOR['средний'])}</tr>"
            f"<tr><td>На самом деле<br>обычная</td>{cell(m['fp'], 'Ложная тревога', 'FP', COLOR['высокий'])}{cell(m['tn'], 'Верно не тронуто', 'TN', '#5f7285')}</tr></table>")


def rules_table(rows):
    body = "".join(f"<tr><td>{escape(RULE_NAMES.get(r.rule, r.rule))}</td><td>{r.fired}</td><td>{r.tp}</td><td>{r.fp}</td><td>{percent(r.precision)}</td>"
                   f"<td>{percent(r.recall)}</td><td>{r.alone}</td></tr>" for r in rows.itertuples())
    return (f"{CSS}<table class='acc'><tr><th>Правило</th><th>Сработало</th><th>Верно</th><th>Ложно</th><th>Точность</th>"
            f"<th>Доля найденных случаев</th><th>Нашло в одиночку</th></tr>{body}</table>")


def errors_table(rows, title):
    body = "".join(
        f"<tr><td>{escape(r.transaction_id)}<br><small>риск {r.risk_score}</small></td><td style='white-space:nowrap'>{money(r.amount)}<br><small>{r.timestamp:%d.%m.%Y %H:%M}</small></td>"
        f"<td>{escape(r.sender_account)} → {escape(r.receiver_account)}<br><small>{escape(r.city)}, {escape(r.channel)}</small></td>"
        f"<td><ul>{''.join(f'<li>{escape(w)}</li>' for w in r.reasons.split('; '))}</ul></td><td>{escape(r.hypothesis)}</td></tr>" for r in rows.itertuples())
    return (f"{CSS}<table class='acc'><tr><th>Операция</th><th>Сумма и время</th><th>Откуда и куда</th><th>Что увидела система</th>"
            f"<th>{title}</th></tr>{body}</table>")


def without_labels(tx):
    st.info("Разметка не загружена: доступны только объёмные метрики и распределение оценок.")
    d, alerts = score_distribution(tx), tx[tx.risk_score >= HIGH]
    c = st.columns(4)
    c[0].metric("Низкий риск, 0–39", d["low"])
    c[1].metric("Средний риск, 40–69", d["mid"])
    c[2].metric("Высокий риск, 70–100", d["high"])
    c[3].metric("Сумма в тревогах", money(alerts.amount.sum()))
    fired = tx.rules.str.split(", ").explode()
    counts = fired[fired.isin(RULE_NAMES)].map(RULE_NAMES).value_counts()
    if len(counts):
        st.markdown("**Сколько операций отметило каждое правило**")
        st.bar_chart(counts.rename("Операций"), horizontal=True) if "horizontal" in st.bar_chart.__doc__ else st.bar_chart(counts.rename("Операций"))


def errors(rows, everything, title, hint, empty):
    st.markdown(f"**{title}: {everything}**")
    st.caption(hint)
    if rows.empty:
        st.write(empty)
        return
    with st.container(height=min(480, 110 + 92 * len(rows))):
        st.html(errors_table(rows, "Почему так вышло"))
    if everything > len(rows):
        st.caption(f"Показаны {len(rows)} из {everything}. Все строки есть в CSV.")


def render(tx, main_file):
    st.caption("Бонусный модуль. Сравнивает тревоги с правильными ответами. Разметка в расчёт риска не попадает.")
    demo = st.session_state.get("quality_synthetic", False)
    file = st.file_uploader("Разметка: CSV с колонками transaction_id и label", type="csv", key="labels_file", disabled=demo,
                            help="Подходят и названия is_fraud, ground_truth. Метки можно положить прямо в основной CSV.")
    seed = None
    if demo:
        c = st.columns(3)
        c[0].button("Убрать синтетический тест", key="quality_off", on_click=use_synthetic, args=(False,))
        seed = int(c[1].number_input("Номер набора", 1, 999, 1, key="quality_seed", help="Каждый номер это другой набор операций."))
        tx, labels = synthetic(seed)
        c[2].download_button("Скачать этот набор (CSV)", labels.to_csv(index=False).encode("utf-8-sig"), f"synthetic_{seed}.csv", "text/csv", key="quality_data")
        st.caption(f"Выдуманный набор: {len(tx)} операций, из них подозрительных {int(labels.label.sum())}. Это не ваш файл. Среди них есть ловушки и схемы, "
                   "которые правила ловить не умеют. Состав выбрали мы сами, поэтому на разметке жюри цифры будут другими.")
    else:
        try:
            labels = read_labels(file) if file else read_labels(main_file, required=False) if main_file else None
        except ValueError as e:
            st.error(str(e))
            labels = None
        if labels is None:
            st.button("Тест на синтетической разметке", key="quality_on", type="primary", on_click=use_synthetic, args=(True,))
            without_labels(tx)
            return
    try:
        a = align_labels(tx, labels)
    except ValueError as e:
        st.error(str(e))
        without_labels(tx)
        return
    for w in a.warnings:
        st.warning(w)

    threshold = st.slider("Порог тревоги для проверки", 5, 100, HIGH, 5, key="quality_threshold")
    if threshold != HIGH:
        st.warning(f"Это эксперимент с порогом {threshold}. Файл results.csv и остальные вкладки всегда используют {HIGH}.")
    m = compute_overall_metrics(a.y_true, a.df.risk_score, threshold)
    c = st.columns(4)
    c[0].metric("Точность", percent(m["precision"]), help="Precision: какая доля тревог верна. «—»: тревог нет.")
    c[1].metric("Полнота", percent(m["recall"]), help="Recall: какую долю подозрительных операций нашли. «—»: таких операций в разметке нет.")
    c[2].metric("F1", percent(m["f1"]), help="Общая оценка: высокая, только когда высоки и точность, и полнота.")
    c[3].metric("Проверено операций", len(a.df))
    c = st.columns(2)
    with c[0]:
        st.markdown("**Матрица ошибок**")
        st.html(matrix(m))
    with c[1]:
        st.markdown("**Как порог меняет результат**")
        curve = threshold_curve(a.y_true, a.df.risk_score).rename(columns={"threshold": "Порог", "precision": "Точность", "recall": "Полнота"})
        st.line_chart(curve, x="Порог", y=["Точность", "Полнота"], height=260, color=["#1597b8", "#d1479b"])
    if demo:
        many = many_sets(threshold)
        st.markdown(f"**В среднем на {SEEDS} разных наборах:** точность {many.precision.mean():.0%} (от {many.precision.min():.0%} до {many.precision.max():.0%}), "
                    f"полнота {many.recall.mean():.0%} (от {many.recall.min():.0%} до {many.recall.max():.0%}).")

    st.markdown("**Правила по отдельности**")
    st.caption("Сработавшее правило ещё не тревога: слабый признак даёт мало баллов, а массовые выплаты снижают риск. Каждое правило ищет свой вид "
               "операций, поэтому низкая доля найденных случаев для него нормальна.")
    rules = compute_rule_metrics(a.df, a.y_true)
    st.html(rules_table(rules))
    if "scenario" in labels:
        kinds = labels.drop_duplicates("transaction_id").assign(transaction_id=lambda d: d.transaction_id.astype(str)).set_index("transaction_id").scenario
        table = scenario_metrics(a.df, a.y_true, a.df.transaction_id.map(kinds), threshold)
        body = "".join(f"<tr><td>{escape(str(r.scenario))}</td><td>{'подозрительная' if r.label else 'обычная'}</td><td>{r.alerts} из {r.total}</td></tr>" for r in table.itertuples())
        with st.expander("Какие виды операций попали в тревоги"):
            st.html(f"{CSS}<table class='acc'><tr><th>Вид</th><th>На самом деле</th><th>Подняли тревогу</th></tr>{body}</table>")

    all_fp, all_fn = extract_error_samples(a.df, a.y_true, threshold, limit=None)
    errors(all_fp.head(20), m["fp"], "Ложные тревоги", "Обычные операции, которые система сочла подозрительными.", "Ложных тревог нет.")
    errors(all_fn.head(20), m["fn"], "Пропущенные случаи", "Подозрительные операции, на которые система не подняла тревогу.", "Пропусков нет.")
    if m["fp"] or m["fn"]:
        rows = [(kind, r.transaction_id, f"{r.timestamp:%Y-%m-%d %H:%M:%S}", r.sender_account, r.receiver_account, r.amount, r.channel, r.city, r.risk_score,
                 r.reasons, r.hypothesis) for kind, part in (("ложная тревога", all_fp), ("пропуск", all_fn)) for r in part.itertuples()]
        st.download_button(f"Скачать разбор ошибок ({plural(len(rows), 'строка', 'строки', 'строк')}, CSV)", to_csv(
            ["Ошибка", "Операция", "Время", "Отправитель", "Получатель", "Сумма, ₸", "Канал", "Город", "Риск", "Что увидела система", "Почему так вышло"], rows),
            "errors.csv", "text/csv", key="quality_errors")
